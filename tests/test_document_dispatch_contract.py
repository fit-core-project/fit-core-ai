"""Who answers, what it costs and what is shown, for a supplement asked about along with a medicine.

SUPPLEMENT_DOCUMENTS_ONLY=true never reaches the reservation, whatever its size. In the default mode a reply made of
document ids decides an order only: the same sentences and sources are shown for every order. The engine, prompt, OpenAI
adapter and reservation are real; the ledger's database and the HTTP transport are recorded instead of performed.
"""
from __future__ import annotations

import asyncio
import json
import re
import socket
from types import SimpleNamespace

import httpx
import pytest
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from engines import ai_budget
from tests import test_supplement_source_bound as bound
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_topicality import _text


FLAG = "SUPPLEMENT_DOCUMENTS_ONLY"
MODEL, MAX_OUTPUT = "gpt-5.4-mini", 1536
ROOMY = 200_000
MIXED = "당뇨약 먹는데 테아닌이랑 마그네슘은 언제 먹나요?"
QUESTIONS = [
    pytest.param(MIXED, id="medicine-without-a-rule"),
    pytest.param("협심증 약 먹는데 아르기닌이랑 마그네슘은 언제 먹나요?", id="medicine-spelled-with-a-space"),
    pytest.param("와파린 먹는데 루테인이랑 유산균은 언제 먹나요?", id="medicine-and-two-profiles"),
    pytest.param("와파린 먹는데 오메가3랑 테아닌이랑 마그네슘 먹어도 되나요?", id="rule-and-profiles"),
    pytest.param("혈압약 먹는데 아르기닌이랑 코엔자임Q10 먹어도 되나요?", id="two-rules"),
    pytest.param("항생제 먹는데 철분이랑 아연이랑 유산균 같이 먹어도 되나요?", id="three-rules"),
    pytest.param("수술 앞두고 있는데 오메가3랑 테아닌이랑 엽산 먹어도 되나요?", id="surgery"),
    pytest.param("감기약 먹는데 잠 잘 오는 영양제 추천해 주세요", id="medicine-and-a-goal"),
    pytest.param("잠 잘 오게 뭐 먹으면 좋아요?", id="goal-alone"),
]
# The only consultation sentence that says nothing about its document: one of them is enough.
GENERIC = re.compile(r"복용 중인 약이 있으면 (?:의사 또는 약사와|의료진과) 상담하세요\.")


@pytest.fixture
def wire(monkeypatch):
    """What was claimed and sent. `reply` is what the model answers."""
    seen = SimpleNamespace(events=[], bodies=[], reply="WEB_SEARCH_REQUIRED")
    real_connect = socket.socket.connect

    def claim(hold):
        seen.events.append("claimed")

    def post(url, **kwargs):
        seen.events.append("sent")
        seen.bodies.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": kwargs["json"]["model"],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"finish_reason": "stop", "message": {"content": seen.reply}}]})

    def connect(sock, address):
        if address[0] in {"127.0.0.1", "::1"}:  # an event loop on Windows wakes itself up through one
            return real_connect(sock, address)
        seen.events.append("socket opened")
        raise OSError("offline")

    monkeypatch.setattr(ai_budget, "claim_dispatch", claim)
    monkeypatch.setattr(ai_budget, "_may_report_unused", lambda _reservation_id: True)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    for name in (FLAG, "APP_ENV", "SUPPLEMENT_LLM_TIMEOUT_SEC", "OPENAI_SUPPLEMENT_MODEL", "OPENAI_SUPPLEMENT_MAX_TOKENS",
                 "OPENAI_SUPPLEMENT_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    return seen


def _hold(max_input: int = ROOMY) -> ai_budget.Reservation:
    return ai_budget.Reservation("offline", "supplement", MODEL, max_input, MAX_OUTPUT)


def _ask(engine, question: str, hold: ai_budget.Reservation | None = None) -> dict:
    token = ai_budget._current.set(hold or _hold())
    try:
        return engine.answer_question(question)
    finally:
        ai_budget._current.reset(token)


def _local(monkeypatch, question: str, hold: ai_budget.Reservation | None = None) -> dict:
    with monkeypatch.context() as patch:
        patch.setenv(FLAG, "true")
        return _ask(_curated(), question, hold)


def _shown(result) -> dict:
    return {**bound._visible(result), "answer": sorted(bound._sentences(result["answer"]))}


def _needed(body: dict) -> int:
    """The smallest reservation that admits this request."""
    return len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 2048


# ---------- what a document says about a medicine or a condition is shown ----------

@pytest.mark.parametrize("local", [True, False], ids=["documents-only", "default"])
@pytest.mark.parametrize("question, record_id, key, position", [
    pytest.param("협심증 약 먹는데 아르기닌은 언제 먹나요?", "ING_ARGININE", "spacing", 0, id="nitrates"),
    pytest.param("비아그라 먹는데 아르기닌 먹어도 되나요?", "ING_ARGININE", "spacing", 0, id="unparsed-medicine"),
    pytest.param(MIXED, "ING_THEANINE", "spacing", 0, id="blood-pressure"),
    pytest.param("와파린 먹는데 루테인이랑 유산균은 언제 먹나요?", "ING_LUTEIN", "cautions", 1, id="smoking"),
    pytest.param("잠 잘 오게 뭐 먹으면 좋아요?", "ING_THEANINE", "spacing", 0, id="goal"),
])
def test_a_specific_warning_is_not_taken_for_a_general_one(question, record_id, key, position, local, wire, monkeypatch):
    result = _local(monkeypatch, question) if local else _ask(_curated(), question)
    assert wire.events == ([] if local else ["claimed", "sent"])
    assert record_id in {source["id"] for source in result["sources"]}
    assert bound._record(record_id)[key][position] in _text(result)


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_cited_document_is_shown_in_full(question, wire, monkeypatch):
    result = _local(monkeypatch, question)
    assert wire.events == [] and result["mode"] == "full"
    shown = bound._key(_text(result))
    missing = set()
    for source in result["sources"]:
        record = bound._record(source["id"])
        texts = [*record["spacing"], *record["cautions"]] if source["type"] == "ingredient_profile" else [
            record[key] for key in ("mechanism", "risk", "recommendation", "spacing_guidance") if key in record]
        missing |= {text for text in texts if bound._key(text) not in shown and not GENERIC.fullmatch(text)}
    assert missing == set()
    assert len(GENERIC.findall(result["answer"])) <= 1


# ---------- an order of ids is an order, not a selection ----------

@pytest.mark.parametrize("question", QUESTIONS)
def test_every_order_of_the_ids_shows_the_same_sentences_and_sources(question, wire, monkeypatch):
    expected = _local(monkeypatch, question)
    ids = [source["id"] for source in expected["sources"]]
    replies = [ids[turn:] + ids[:turn] for turn in range(len(ids))]
    replies += [order[::-1] for order in replies] + [[doc_id] for doc_id in ids]
    engine = _curated()
    assert wire.events == []
    for reply in replies:
        wire.reply = "\n".join(reply)
        assert _shown(_ask(engine, question)) == _shown(expected), reply
    assert wire.events == ["claimed", "sent"] * len(replies)


def test_the_order_is_still_the_one_replied(wire):
    engine = _curated()
    theanine, magnesium = (bound._record(i)["timing"]["general"] for i in ("ING_THEANINE", "ING_MAGNESIUM"))
    wire.reply = "ING_THEANINE\nING_MAGNESIUM"
    first = _ask(engine, MIXED)["answer"]
    wire.reply = "ING_MAGNESIUM\nING_THEANINE"
    second = _ask(engine, MIXED)["answer"]
    assert first.index(theanine) < first.index(magnesium) and second.index(magnesium) < second.index(theanine)
    warning = bound._record("ING_THEANINE")["spacing"][0]
    for answer in (first, second):  # it does not name its ingredient, so it has to stay with it
        assert answer.index(theanine) < answer.index(warning)
        assert not answer.index(theanine) < answer.index(magnesium) < answer.index(warning)


# ---------- the reservation ----------

@pytest.mark.parametrize("short", [0, 1], ids=["exactly-enough", "one-byte-short"])
def test_the_default_mode_spends_only_a_sufficient_reservation(short, wire, monkeypatch):
    engine = _curated()
    wire.reply = "ING_THEANINE"
    _ask(engine, MIXED)
    limit = _needed(wire.bodies.pop()) - short
    wire.events.clear()
    hold = _hold(limit)
    result = _ask(engine, MIXED, hold)
    assert wire.events == ([] if short else ["claimed", "sent"])
    assert (hold.claimed, hold.usage, hold.counts) == ((False, "UNUSED", None) if short else (True, "SETTLED", (10, 5)))
    assert _shown(result) == _shown(_local(monkeypatch, MIXED))


@pytest.mark.parametrize("margin", [None, -1, 0, 1])
def test_documents_only_leaves_the_reservation_untouched_at_its_boundary(margin, wire, monkeypatch):
    _ask(_curated(), MIXED)
    limit = 1 if margin is None else _needed(wire.bodies.pop()) + margin
    wire.events.clear()
    hold = _hold(limit)
    result = _local(monkeypatch, MIXED, hold)
    assert wire.events == [] and result["mode"] == "full" and result["sources"]
    assert (hold.claimed, hold.usage, hold.counts, hold.closed) == (False, "UNUSED", None, False)


def test_documents_only_does_not_need_a_reservation(wire, monkeypatch):
    monkeypatch.setenv(FLAG, "true")
    assert ai_budget._current.get() is None
    result = _curated().answer_question(MIXED)
    assert wire.events == [] and result["mode"] == "full"


@pytest.mark.parametrize("local, usage, events", [
    pytest.param(True, "UNUSED", [], id="documents-only"),
    pytest.param(False, "SETTLED", ["claimed", "sent"], id="default"),
])
def test_the_receipt_of_a_request_says_whether_it_was_spent(local, usage, events, wire, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", "t" * 32)
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "true")
    monkeypatch.setenv(FLAG, "true" if local else "false")
    engine, results, messages = _curated(), [], []

    async def app(scope, receive, send):
        results.append(await run_in_threadpool(engine.answer_question, MIXED))
        await JSONResponse({})(scope, receive, send)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    headers = {"internal-token": "t" * 32, "reservation-id": "7b0c1f0e-3a52-4c1d-9d53-0f6f3a4f7c11", "model": MODEL,
               "max-input": str(ROOMY), "max-output": str(MAX_OUTPUT)}
    scope = {"type": "http", "method": "POST", "path": "/api/ai/supplement-chat", "root_path": "", "query_string": b"",
             "headers": [(f"x-fitcore-{name}".encode(), value.encode()) for name, value in headers.items()]}
    asyncio.run(ai_budget.InternalAiAccess(app)(scope, receive, send))

    receipt = dict(messages[0]["headers"])
    assert messages[0]["status"] == 200 and results[0]["mode"] == "full"
    assert receipt[b"x-fitcore-usage"] == usage.encode() and wire.events == events
    assert (b"x-fitcore-input-tokens" in receipt) is not local
