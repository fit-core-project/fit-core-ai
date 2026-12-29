"""Let the model pick the tools for a coach question that this host never sees.

The backend sends fixed words only. Nothing else is accepted, and nothing else reaches the provider.
Version 1 picks at most one tool from the backend's candidates. Version 2 (coach_plan_v2) plans up to three dated calls.
Version 3 (coach_plan_v3) asks with a rebuilt sentence and earlier questions, and also picks an answer template.
Every failure answers "nothing chosen": there is no second call and no rule that guesses a tool.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.responses import JSONResponse

from engines import coach_composition, coach_plan_v2, coach_plan_v3
from engines.ai_budget import Reservation, _current, begin_call
from engines.llm_router import resolve_llm_provider

logger = logging.getLogger(__name__)
router = APIRouter()

VERSION = 1
CONCEPTS = frozenset("PT REMAINING SCHEDULE UNBOOKED WORKOUT INACTIVE ATTENDANCE BENCH TREND PLATEAU ENERGY DEFICIT "
                     "PROTEIN TARGET BODY GUIDE".split())
TOOLS = {
    "GUIDE": "How to use an app feature",
    "PT_BALANCE": "Remaining PT sessions of the selected member",
    "PT_UNSCHEDULED": "Members with no upcoming PT booking",
    "INACTIVE": "Members with no recent workout",
    "AGENDA": "PT schedule for a period",
    "ATTENDANCE": "PT attendance of the selected member",
    "WORKOUT_DATES": "Days on which the selected member worked out",
    "BENCH_TREND": "Bench press change over time",
    "PLATEAU": "Whether bench press or volume has stopped rising",
    "CALORIE_DEFICIT": "Energy intake against expenditure",
    "PROTEIN_GOAL": "Protein intake against the target",
    "BODY_TREND": "Body measurement change over time",
}
_INSTRUCTIONS = ("The message lists fixed topic words taken from a trainer's question. "
                 "Call the one function that fits them. If none fits, call no function.")

# Function tools with a reasoning effort may be refused by Chat Completions for this model family.
# The Responses API takes both, and a refusal would cost the whole reservation.
_URL = "https://api.openai.com/v1/responses"
_MAX_BODY, _MAX_BODY_V2 = 2048, 8192  # 80 words escaped as \uXXXX do not fit the first.
_MAX_OUTPUT, _LEAST_OUTPUT = 128, 16  # The provider refuses a cap below 16.
_SECONDS = 9  # The backend waits 10 for the whole answer, claim included.


class _Refused(ValueError):
    """The body breaks the contract. Its content is never repeated in an answer or a log."""


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _Refused
    return result


def _words(value, allowed, most: int) -> list[str]:
    if (type(value) is not list or not 1 <= len(value) <= most
            or not all(type(word) is str and word in allowed for word in value) or len(set(value)) != len(value)):
        raise _Refused
    return value


def _object(raw: bytes) -> dict:
    """The JSON object in the body. Anything else becomes an empty one, which no version accepts."""
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return {}
    return body if type(body) is dict else {}


def parse_request(body: dict) -> tuple[list[str], list[str]]:
    if (body.keys() != {"version", "concepts", "candidates"}
            or type(body["version"]) is not int or body["version"] != VERSION):
        raise _Refused
    return _words(body["concepts"], CONCEPTS, 16), _words(body["candidates"], TOOLS, 12)


def build_request(model: str, concepts: list[str], candidates: list[str], max_output: int) -> dict:
    return {
        "model": model, "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": max_output,
        "instructions": _INSTRUCTIONS, "input": [{"role": "user", "content": " ".join(concepts)}],
        # Not strict: strict mode may demand a "required" list, which the agreed schema does not have.
        # The arguments are checked here instead.
        "tools": [{"type": "function", "name": name, "description": TOOLS[name], "strict": False,
                   "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
                  for name in candidates],
        "tool_choice": "auto", "parallel_tool_calls": False,
    }


def is_closed_request(payload: dict) -> bool:
    """Whether this is exactly what build_request makes from permitted words, so no other text or option is in it."""
    try:
        model, content, max_output = payload["model"], payload["input"][0]["content"], payload["max_output_tokens"]
        if type(content) is coach_plan_v3.Message:  # Version 3 sends a sentence that knows its checked fields.
            rebuilt = coach_plan_v3.rebuild_request(model, content, max_output)
        elif content.startswith('{"style":'):
            rebuilt = coach_composition.build_request(model, coach_composition.parse_content(content), max_output)
        elif content.startswith("{"):  # Version 2 sends a JSON object, version 1 capital letters and spaces.
            rebuilt = coach_plan_v2.build_request(model, coach_plan_v2.parse_content(content), max_output)
        else:
            candidates = _words([tool["name"] for tool in payload["tools"]], TOOLS, 12)
            rebuilt = build_request(model, _words(content.split(" "), CONCEPTS, 16), candidates, max_output)
        return max_output <= _MAX_OUTPUT and payload == rebuilt
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _record(hold: Reservation, result: dict) -> None:
    """The receipt rules know the Chat Completions names of the same three counts."""
    usage = result["usage"]
    hold.record({"model": result["model"], "usage": {
        "prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"]}})


def _chosen(name: str, arguments, candidates: list[str]) -> list[dict]:
    """The one candidate that was called without arguments."""
    return [{"name": name, "arguments": {}}] if name in candidates and arguments == {} else []


def _accept(raw: bytes) -> tuple[dict, Callable[[str, int], dict], Callable[[str, object], dict]]:
    """The answer to a valid body when nothing is chosen, how to build its request and how to read the model's one call.

    The fields that are read replace those of that answer. None are read from a call that breaks the contract.
    """
    body = _object(raw)
    second, third = (body.get("version") == contract.VERSION for contract in (coach_plan_v2, coach_plan_v3))
    if len(raw) > _MAX_BODY and not (second or third):
        raise HTTPException(status_code=413, detail="Coach plan request too large")
    try:
        if body.get("version") == coach_composition.VERSION:
            composition = coach_composition.parse_request(body)
            return ({"version": coach_composition.VERSION, "blocks": [], "closing": ""},
                    lambda model, cap: coach_composition.build_request(model, composition, cap),
                    coach_composition.read_plan)
        if third:
            asked = coach_plan_v3.parse_request(body)
            return ({"version": coach_plan_v3.VERSION, **coach_plan_v3.NOTHING},
                    lambda model, cap: coach_plan_v3.build_request(model, asked, cap), coach_plan_v3.read_plan)
        if second:
            question = coach_plan_v2.parse_request(body)
            return ({"version": coach_plan_v2.VERSION, "toolCalls": []},
                    lambda model, cap: coach_plan_v2.build_request(model, question, cap),
                    lambda name, arguments: {"toolCalls": coach_plan_v2.read_plan(name, arguments)})
        concepts, candidates = parse_request(body)
        return ({"version": VERSION, "toolCalls": []},
                lambda model, cap: build_request(model, concepts, candidates, cap),
                lambda name, arguments: {"toolCalls": _chosen(name, arguments, candidates)})
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid coach plan request") from None


def _read_answer(result: dict, read: Callable[[str, object], dict]) -> dict:
    """The model's own single and complete function call. Text is ignored, and two calls are none."""
    calls = [item for item in result["output"] if item["type"] == "function_call"]
    if result["status"] == "completed" and len(calls) == 1 and calls[0].get("status", "completed") == "completed":
        return read(calls[0]["name"], json.loads(calls[0]["arguments"], object_pairs_hook=_unique))
    return {}


def _ask(hold: Reservation, build: Callable[[str, int], dict], read: Callable[[str, object], dict],
         deadline: float) -> dict:
    try:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        max_output = min(hold.max_output, _MAX_OUTPUT)
        if not key or max_output < _LEAST_OUTPUT or resolve_llm_provider().effective_provider != "openai":
            return {}
        body = build(hold.model, max_output)
        begin_call(body, "coach")
        remaining = deadline - time.monotonic()
        if remaining < 1:  # The claim took too long. The backend would not wait for this answer.
            return {}
        response = httpx.post(_URL, json=body, headers={"Authorization": f"Bearer {key}"},
                              timeout=httpx.Timeout(remaining, connect=min(2, remaining)))
        response.raise_for_status()
        result = response.json()
        _record(hold, result)
        return _read_answer(result, read) if hold.usage == "SETTLED" else {}
    except Exception as exc:
        # The name only: messages can quote the key or the model's text.
        logger.warning("[coach plan] nothing chosen: %s", type(exc).__name__)
        return {}


async def _read(request: Request) -> bytes:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="Unsupported media type")
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > _MAX_BODY_V2:
            raise HTTPException(status_code=413, detail="Coach plan request too large")
    return raw


@router.post("/api/ai/coach-plan")
async def coach_plan(request: Request) -> JSONResponse:
    deadline = time.monotonic() + _SECONDS
    hold = _current.get()
    # The middleware admits keyless local development without a token. Only a verified token leaves a hold.
    if hold is None:
        raise HTTPException(status_code=403, detail="Forbidden")
    nothing, build, read = _accept(await _read(request))
    chosen: dict = {}
    # Network timeouts apply to each phase, so the whole attempt has its own limit. An abandoned attempt
    # cannot settle or start a call afterwards, because the receipt closes the hold.
    with anyio.move_on_after(deadline - time.monotonic()):
        chosen = await anyio.to_thread.run_sync(_ask, hold, build, read, deadline, abandon_on_cancel=True)
    return JSONResponse({**nothing, **chosen})
