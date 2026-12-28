"""Single-attempt OpenAI Chat Completions adapter for Fit-Core's text-only chains."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from .log_redaction import redact_identifiers


class InvalidCompletion(ValueError):
    """Never retry a refusal, truncated answer or malformed response as free text."""


@dataclass(frozen=True)
class Settings:
    model: str
    max_tokens: int
    timeout: float
    input_chars: int


_DEFAULTS = {
    "routine": Settings("gpt-5.4-mini", 4096, 28, 32000),
    "nlp": Settings("gpt-5.4-nano", 1536, 12, 8000),
    "diet": Settings("gpt-5.4", 2048, 18, 12000),
    "supplement": Settings("gpt-5.4-mini", 1536, 18, 32000),
}


def settings_for(feature: str) -> Settings:
    defaults = _DEFAULTS[feature]
    prefix = f"OPENAI_{feature.upper()}_"

    def bounded(name, default, maximum):
        try:
            value = type(default)(os.environ.get(prefix + name, ""))
            return value if 0 < value <= maximum else default
        except ValueError:
            return default

    model = os.getenv(prefix + "MODEL", "").strip()
    if not re.fullmatch(r"gpt-5\.4(?:-mini|-nano)?(?:-\d{4}-\d{2}-\d{2})?", model):
        model = defaults.model
    return replace(defaults, model=model,
                   max_tokens=bounded("MAX_TOKENS", defaults.max_tokens, 8192),
                   timeout=bounded("TIMEOUT_SECONDS", defaults.timeout, 60))


def _strict_response_format(schema: type[BaseModel]) -> dict:
    # Retain nullable anyOf branches. Every nested object (including $defs) must be closed.
    def close(node):
        if isinstance(node, list):
            for item in node:
                close(item)
        elif isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for item in node.values():
                close(item)

    definition = schema.model_json_schema()
    close(definition)
    return {"type": "json_schema", "json_schema": {
        "name": schema.__name__, "strict": True, "schema": definition,
    }}


@dataclass(frozen=True)
class OpenAIChat(Runnable):
    settings: Settings
    feature: str
    schema: type[BaseModel] | None = None

    @property
    def model(self):
        return self.settings.model

    def with_structured_output(self, schema):
        return replace(self, schema=schema)

    def invoke(self, input, config=None, **kwargs):
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OpenAI unavailable")
        if isinstance(input, str):
            messages = [{"role": "user", "content": input}]
        else:
            roles = {"human": "user", "system": "system", "ai": "assistant"}
            messages = [{"role": roles[m.type], "content": m.content} for m in input.to_messages()]
        if not all(isinstance(m["content"], str) for m in messages):
            raise ValueError("OpenAI prompt must be plain text")  # len() of a part list is not its size.

        def check_size():
            if sum(len(m["content"]) for m in messages) > self.settings.input_chars:
                raise ValueError("OpenAI prompt limit exceeded")

        check_size()  # Bounds the redaction work.
        for message in messages:
            message["content"] = redact_identifiers(message["content"])
        check_size()  # Bounds what is sent: a marker can be longer than the text it replaces.
        body = dict(model=self.model, messages=messages, store=False, reasoning_effort="none",
                    max_completion_tokens=self.settings.max_tokens)
        if self.schema:
            body["response_format"] = _strict_response_format(self.schema)

        from engines.ai_budget import begin_call
        reservation = begin_call(body, self.feature)
        response = None
        try:
            response = httpx.post(
                "https://api.openai.com/v1/chat/completions", json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=httpx.Timeout(self.settings.timeout, connect=min(4, self.settings.timeout)),
            )
        except (httpx.LocalProtocolError, UnicodeEncodeError):
            pass  # These quote the whole Authorization value when the key is malformed.
        if response is None:  # Raised outside the handler so no __context__ carries the key.
            raise RuntimeError("OpenAI unavailable")
        response.raise_for_status()
        try:
            result = response.json()
            reservation.record(result)
            choice = result["choices"][0]
            message = choice["message"]
            content = message.get("content")
            if (choice["finish_reason"] != "stop" or message.get("refusal")
                    or not isinstance(content, str) or not content.strip()):
                raise InvalidCompletion()
            if self.schema:
                return self.schema.model_validate_json(content)
            return AIMessage(content=content)
        except (KeyError, AttributeError, IndexError, TypeError, ValueError):
            raise InvalidCompletion("Invalid or incomplete OpenAI response") from None
