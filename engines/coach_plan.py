"""Let the model pick at most one tool name for a coach question that this host never sees.

The backend sends two lists of fixed words. Nothing else is accepted, and nothing else reaches the provider.
Every failure answers "nothing chosen": there is no second call and no rule that guesses a tool.
"""
from __future__ import annotations

import json
import logging
import os
import time

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.responses import JSONResponse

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
_MAX_BODY = 2048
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


def parse_request(raw: bytes) -> tuple[list[str], list[str]]:
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise _Refused from None
    if (type(body) is not dict or body.keys() != {"version", "concepts", "candidates"}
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
        concepts = _words(payload["input"][0]["content"].split(" "), CONCEPTS, 16)
        candidates = _words([tool["name"] for tool in payload["tools"]], TOOLS, 12)
        return (payload["max_output_tokens"] <= _MAX_OUTPUT
                and payload == build_request(payload["model"], concepts, candidates, payload["max_output_tokens"]))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False


def _record(hold: Reservation, result: dict) -> None:
    """The receipt rules know the Chat Completions names of the same three counts."""
    usage = result["usage"]
    hold.record({"model": result["model"], "usage": {
        "prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"]}})


def _chosen(result: dict, candidates: list[str]) -> list[str]:
    """The model's own single, complete and argument-free call. Text is ignored, and two calls are none."""
    calls = [item for item in result["output"] if item["type"] == "function_call"]
    if (result["status"] == "completed" and len(calls) == 1 and calls[0]["name"] in candidates
            and calls[0].get("status", "completed") == "completed" and json.loads(calls[0]["arguments"]) == {}):
        return [calls[0]["name"]]
    return []


def _ask(hold: Reservation, concepts: list[str], candidates: list[str], deadline: float) -> list[str]:
    try:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        max_output = min(hold.max_output, _MAX_OUTPUT)
        if not key or max_output < _LEAST_OUTPUT or resolve_llm_provider().effective_provider != "openai":
            return []
        body = build_request(hold.model, concepts, candidates, max_output)
        begin_call(body, "coach")
        remaining = deadline - time.monotonic()
        if remaining < 1:  # The claim took too long. The backend would not wait for this answer.
            return []
        response = httpx.post(_URL, json=body, headers={"Authorization": f"Bearer {key}"},
                              timeout=httpx.Timeout(remaining, connect=min(2, remaining)))
        response.raise_for_status()
        result = response.json()
        _record(hold, result)
        return _chosen(result, candidates) if hold.usage == "SETTLED" else []
    except Exception as exc:
        # The name only: messages can quote the key or the model's text.
        logger.warning("[coach plan] nothing chosen: %s", type(exc).__name__)
        return []


async def _read(request: Request) -> bytes:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="Unsupported media type")
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > _MAX_BODY:
            raise HTTPException(status_code=413, detail="Coach plan request too large")
    return raw


@router.post("/api/ai/coach-plan")
async def coach_plan(request: Request) -> JSONResponse:
    deadline = time.monotonic() + _SECONDS
    hold = _current.get()
    # The middleware admits keyless local development without a token. Only a verified token leaves a hold.
    if hold is None:
        raise HTTPException(status_code=403, detail="Forbidden")
    try:
        concepts, candidates = parse_request(await _read(request))
    except _Refused:
        raise HTTPException(status_code=422, detail="Invalid coach plan request") from None
    names: list[str] = []
    # Network timeouts apply to each phase, so the whole attempt has its own limit. An abandoned attempt
    # cannot settle or start a call afterwards, because the receipt closes the hold.
    with anyio.move_on_after(deadline - time.monotonic()):
        names = await anyio.to_thread.run_sync(_ask, hold, concepts, candidates, deadline, abandon_on_cancel=True)
    return JSONResponse({"version": VERSION, "toolCalls": [{"name": name, "arguments": {}} for name in names]})
