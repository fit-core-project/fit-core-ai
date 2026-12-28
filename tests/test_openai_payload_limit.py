"""Outbound prompt size and shape. Every value is synthetic and nothing leaves the process."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompt_values import ChatPromptValue
from pydantic import BaseModel

from engines import openai_runtime
from engines.log_redaction import redact_identifiers
from engines.openai_runtime import OpenAIChat, Settings

SETTINGS = Settings("synthetic-model", max_tokens=321, timeout=7, input_chars=100)
TOO_LONG = "ValueError('OpenAI prompt limit exceeded')"
NOT_TEXT = "ValueError('OpenAI prompt must be plain text')"
EXPANDING = "pw=ab12 " * 6  # Each four-character value becomes a longer marker.


class Reply(BaseModel):
    answer: str
    note: str | None = None


@pytest.fixture
def calls(monkeypatch):
    """Budget and transport share one parent mock, so their order is recorded too."""
    from engines import ai_budget

    calls = Mock()
    calls.post.return_value = httpx.Response(
        200, request=httpx.Request("POST", "https://example.invalid"),
        json={"choices": [{"message": {"content": '{"answer": "결과", "note": null}'}, "finish_reason": "stop"}]})
    monkeypatch.setattr(ai_budget, "begin_call", calls.begin)
    monkeypatch.setattr(httpx, "post", calls.post)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    return calls


def _chat(limit=SETTINGS.input_chars):
    return OpenAIChat(replace(SETTINGS, input_chars=limit), "nlp")


def _chat_prompt(*messages):
    return ChatPromptValue(messages=list(messages))


def _assert_rejected(calls, chat, prompt, expected):
    with pytest.raises(ValueError) as caught:
        chat.invoke(prompt)
    # The whole message is fixed, so it cannot quote the prompt or the key.
    assert repr(caught.value) == expected
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert calls.mock_calls == []


@pytest.mark.parametrize("prompt", [
    EXPANDING,
    _chat_prompt(HumanMessage(EXPANDING)),
    _chat_prompt(SystemMessage(EXPANDING[:24]), HumanMessage(EXPANDING[24:])),
], ids=["string", "one-message", "sum-of-messages"])
def test_text_that_outgrows_the_limit_when_redacted_is_rejected(calls, prompt):
    redacted = len(redact_identifiers(EXPANDING))
    assert len(EXPANDING) < redacted - 1

    _assert_rejected(calls, _chat(redacted - 1), prompt, TOO_LONG)


def test_redacted_text_exactly_at_the_limit_is_sent(calls):
    redacted = redact_identifiers(EXPANDING)

    _chat(len(redacted)).invoke(EXPANDING)

    assert calls.post.call_args.kwargs["json"]["messages"] == [{"role": "user", "content": redacted}]


def test_oversized_input_is_rejected_before_the_redaction_work(calls, monkeypatch):
    redact = Mock(return_value="short")
    monkeypatch.setattr(openai_runtime, "redact_identifiers", redact)

    _assert_rejected(calls, _chat(), "가" * 101, TOO_LONG)
    redact.assert_not_called()


@pytest.mark.parametrize("content", [
    [{"type": "text", "text": "벤치 60kg " * 100}],
    ["벤치 60kg"],
    [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
    [],
], ids=["text-part", "string-part", "image", "empty-list"])
def test_structured_content_is_rejected(calls, content):
    _assert_rejected(calls, _chat(), _chat_prompt(SystemMessage("안내"), HumanMessage(content)), NOT_TEXT)


@pytest.mark.parametrize("content", [None, 5, b"synthetic", {"type": "text", "text": "synthetic"}])
def test_content_that_bypassed_message_validation_is_rejected(calls, content):
    prompt = SimpleNamespace(to_messages=lambda: [SimpleNamespace(type="human", content=content)])

    _assert_rejected(calls, _chat(), prompt, NOT_TEXT)


def test_unsupported_role_never_reaches_budget_or_transport(calls):
    with pytest.raises((KeyError, ValueError)):
        _chat().invoke(_chat_prompt(ToolMessage("synthetic", tool_call_id="synthetic")))
    assert calls.mock_calls == []


def test_plain_text_request_is_unchanged(calls):
    prompt = _chat_prompt(SystemMessage("가" * 60), AIMessage("나" * 20), HumanMessage("다" * 20))

    assert _chat().with_structured_output(Reply).invoke(prompt) == Reply(answer="결과")

    # The limit counts characters: 100 Korean characters are 300 UTF-8 bytes and still fit.
    assert [call[0] for call in calls.mock_calls][:2] == ["begin", "post"]
    assert calls.post.call_count == 1
    sent = calls.post.call_args.kwargs
    body = sent["json"]
    assert calls.begin.call_args.args[0] is body and calls.begin.call_args.args[1] == "nlp"
    schema = body.pop("response_format")
    assert body == {
        "model": "synthetic-model",
        "messages": [{"role": "system", "content": "가" * 60}, {"role": "assistant", "content": "나" * 20},
                     {"role": "user", "content": "다" * 20}],
        "store": False, "reasoning_effort": "none", "max_completion_tokens": 321,
    }
    assert schema["type"] == "json_schema"
    assert schema["json_schema"]["name"] == "Reply" and schema["json_schema"]["strict"] is True
    definition = schema["json_schema"]["schema"]
    assert definition["additionalProperties"] is False and definition["required"] == ["answer", "note"]
    assert definition["properties"]["note"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert "default" not in definition["properties"]["note"]
    assert sent["timeout"] == httpx.Timeout(7, connect=4)
    assert sent["headers"] == {"Authorization": "Bearer offline-token"}
