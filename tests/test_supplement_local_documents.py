"""SUPPLEMENT_DOCUMENTS_ONLY=true: the curated documents answer, and nothing starts a model or leaves the process.

The engine is built by its real constructor on the tracked KB. A (fake) key is configured, so only the flag holds the
model back, and whatever would reach a model, the budget, an index or the network is recorded instead of performed.
"""
from __future__ import annotations

import shutil
import socket
from unittest.mock import Mock

import httpx
import pytest

from engines import ai_budget
from engines.supplement import supplement_engine
from engines.supplement.supplement_engine import _CONSULT_ADVICE, _DEGRADED_ANSWER, _NO_EVIDENCE, SupplementRAGEngine
from tests import test_supplement_source_bound as bound
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_output_integrity import DOCUMENTS
from tests.test_supplement_topicality import _text


FLAG = "SUPPLEMENT_DOCUMENTS_ONLY"
PAIR = bound.PAIR
WARFARIN = bound.WARFARIN


@pytest.fixture
def outside(monkeypatch):
    """What the engine did beyond reading its documents. Recorded, not raised: the engine survives an exception."""
    events: list = []
    get_llm = supplement_engine.get_llm

    def construct(*args, **kwargs):
        events.append("model constructed")
        return get_llm(*args, **kwargs)

    def load_index(*_args):
        events.append("index loaded")
        raise RuntimeError("offline")

    def claim(*_args):
        events.append("budget claimed")
        return Mock()

    def post(url, **kwargs):
        events.append(("sent", kwargs["json"]["messages"][-1]["content"]))
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": "ING_CREATINE\nING_MAGNESIUM"}}]})

    def connect(*_args):
        events.append("socket opened")
        raise OSError("offline")

    monkeypatch.setattr(supplement_engine, "get_llm", construct)
    monkeypatch.setattr(SupplementRAGEngine, "_init_full_rag", load_index)
    monkeypatch.setattr(ai_budget, "begin_call", claim)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("APP_ENV", raising=False)
    return events


@pytest.fixture
def documents_only(outside, monkeypatch):
    monkeypatch.setenv(FLAG, "true")
    return outside


def _sources(result) -> set[str]:
    return {source["id"] for source in result["sources"]}


# ---------- nothing is started, claimed or sent ----------

@pytest.mark.parametrize("value", ["true", "TRUE", "True", " true "])
def test_the_flag_keeps_the_question_in_the_process(value, outside, monkeypatch):
    monkeypatch.setenv(FLAG, value)
    engine = _curated()
    result = engine.answer_question(PAIR)
    assert outside == []
    assert engine.ready and result["mode"] == "full"
    assert not hasattr(engine, "llm") and not hasattr(engine, "local_prompt")


@pytest.mark.parametrize("environment", [
    pytest.param({"OPENAI_API_KEY": None}, id="no-key"),
    pytest.param({"OPENAI_API_KEY": None, "LLM_PROVIDER": None}, id="nothing-configured"),
    pytest.param({"LLM_PROVIDER": "local"}, id="local-model"),
    pytest.param({"APP_ENV": "production"}, id="production"),
])
def test_no_configuration_of_a_model_matters(environment, documents_only, monkeypatch):
    for name, value in environment.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    result = _curated().answer_question(PAIR)
    assert documents_only == []
    assert bound._visible(result) == bound._without_a_model(PAIR)


def test_an_existing_index_is_not_loaded(documents_only, tmp_path):
    (tmp_path / "chroma_db" / "latest_index").mkdir(parents=True)
    shutil.copytree(DOCUMENTS, tmp_path / "documents")
    engine = SupplementRAGEngine(str(tmp_path / "chroma_db"))
    result = engine.answer_question(PAIR)
    assert documents_only == []
    assert engine.curated_only and bound._visible(result) == bound._without_a_model(PAIR)


def test_the_mode_is_settled_at_startup(documents_only, monkeypatch):
    engine = _curated()
    monkeypatch.setenv(FLAG, "false")
    assert engine.answer_question(PAIR)["mode"] == "full" and documents_only == []


# ---------- what is answered ----------

@pytest.mark.parametrize("question", bound.QUESTIONS)
def test_the_answer_is_the_one_given_when_a_model_does_not_reply(question, documents_only):
    result = _curated().answer_question(question)
    assert documents_only == []
    assert bound._visible(result) == bound._without_a_model(question)
    assert _CONSULT_ADVICE.search(_text(result))
    assert set(result) <= {"answer", "caution", "sources", "mode"}


@pytest.mark.parametrize("question, record_id, keys", [
    pytest.param(WARFARIN, "INT_OMEGA3_ANTICOAGULANTS", ("mechanism", "recommendation", "spacing_guidance"), id="warfarin"),
    pytest.param("혈압약 먹는데 아르기닌 먹어도 되나요?", "INT_ARGININE_BLOOD_PRESSURE_MEDICATION",
                 ("mechanism", "recommendation", "spacing_guidance"), id="blood-pressure"),
    pytest.param("신장질환이 있는데 마그네슘 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM", ("risk", "recommendation"), id="kidney"),
    pytest.param("임신 중인데 아쉬와간다 먹어도 되나요?", "SAFE_PREGNANCY_ASHWAGANDHA", ("risk", "recommendation"), id="pregnancy"),
    pytest.param("항암 치료 중인데 유산균 먹어도 되나요?", "SAFE_IMMUNOCOMPROMISED_PROBIOTIC", ("risk", "recommendation"), id="chemo"),
    pytest.param("수술 앞두고 있는데 오메가3 먹어도 되나요?", "SAFE_OMEGA3_SURGERY", ("risk", "recommendation"), id="surgery"),
    pytest.param("철분이랑 칼슘 같이 먹어도 되나요?", "INT_IRON_CALCIUM", ("mechanism", "recommendation"), id="minerals"),
    # no supplement in the question: answered by the rule in the default mode as well
    pytest.param("고혈압인데 커피 마셔도 되나요?", "SAFE_CAFFEINE_HYPERTENSION", ("risk",), id="food-and-condition"),
])
def test_the_matched_warning_is_shown_in_full(question, record_id, keys, documents_only):
    result = _curated().answer_question(question)
    assert documents_only == [] and result["mode"] == "full" and record_id in _sources(result)
    for key in keys:
        assert bound._key(bound._record(record_id)[key]) in bound._key(result["answer"])
    assert _CONSULT_ADVICE.search(_text(result))


def test_several_ordinary_ingredients_are_all_answered(documents_only):
    question = "마그네슘이랑 크레아틴이랑 비타민C 같이 먹어도 되나요?"
    result = _curated().answer_question(question)
    assert documents_only == [] and bound._visible(result) == bound._without_a_model(question)
    records = [bound._record(record_id) for record_id in ("ING_MAGNESIUM", "ING_CREATINE", "ING_VITAMIN_C")]
    assert {record["id"] for record in records} == _sources(result)
    missing = {caution for record in records for caution in record["cautions"]
               if bound._key(caution) not in bound._key(_text(result))}
    # In both modes the composer leaves a single general sentence about consulting in an answer (REVIEW.md).
    assert missing <= {"복용 중인 약이 있으면 의사 또는 약사와 상담하세요."}
    assert _CONSULT_ADVICE.search(_text(result))


def test_every_source_is_returned_with_its_type_and_file(documents_only):
    result = _curated().answer_question(WARFARIN)
    assert documents_only == []
    assert result["sources"] == [
        {"id": "INT_OMEGA3_ANTICOAGULANTS", "type": "interaction_rule", "file": "supplement_interaction_rules.json"},
        {"id": "ING_OMEGA3", "type": "ingredient_profile", "file": "supplement_ingredient_profiles.json"},
    ]


@pytest.mark.parametrize("question, record_id", [
    ("{} 먹는데 {} 먹어도 돼요?", "INT_OMEGA3_ANTICOAGULANTS"),
    ("{} 먹는데 {}는 언제 먹나요?", "ING_OMEGA3"),
])
def test_the_letter_case_of_a_name_changes_nothing(question, record_id, documents_only):
    engine = _curated()
    lower = engine.answer_question(question.format("warfarin", "omega3"))
    upper = engine.answer_question(question.format("WARFARIN", "OMEGA3"))
    assert documents_only == []
    assert record_id in _sources(lower) and bound._visible(upper) == bound._visible(lower)


# ---------- nothing to answer from ----------

@pytest.mark.parametrize("question", [
    pytest.param("홍삼 먹어도 되나요?", id="unsupported-ingredient"),
    pytest.param("비타민E는 언제 먹나요?", id="known-name-without-a-document"),
    pytest.param("홍삼이랑 마그네슘 같이 먹어도 되나요?", id="unsupported-partner"),
    pytest.param("제품명은 모르는데 이거 안전해?", id="unknown-product"),
    pytest.param("마그네슘 제조사 전화번호 알려줘", id="unsupported-request"),
    pytest.param("와파린 먹는데 뭘 조심해요?", id="medicine-alone"),
    pytest.param("내일 날씨 알려줘", id="off-topic"),
])
def test_a_question_without_a_document_is_withheld(question, documents_only):
    result = _curated().answer_question(question)
    assert documents_only == []
    assert result == {"answer": _NO_EVIDENCE, "sources": [], "mode": "degraded", "degraded_reason": "no_documents"}


@pytest.mark.parametrize("with_index", [False, True], ids=["empty", "index-only"])
def test_without_the_curated_files_the_engine_is_degraded(with_index, documents_only, tmp_path):
    if with_index:  # an index is no substitute for the reviewed files
        (tmp_path / "chroma_db" / "latest_index").mkdir(parents=True)
    engine = SupplementRAGEngine(str(tmp_path / "chroma_db"))
    result = engine.answer_question(PAIR)
    assert documents_only == [] and not engine.ready
    assert result == {"answer": _DEGRADED_ANSWER, "sources": [], "mode": "degraded", "degraded_reason": "rag_init_failed"}


# ---------- how it is reported ----------

@pytest.mark.parametrize("question, reason", [
    (PAIR, "documents_only"),
    ("고혈압인데 커피 마셔도 되나요?", "no_supplement_in_question"),
])
def test_the_debug_counts_say_that_no_model_was_used(question, reason, documents_only, monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    counts = _curated().answer_question(question)["debugCounts"]
    assert documents_only == []
    assert counts["llmAnswerEnabled"] is False and counts["llmAnswerFallbackReason"] == reason
    assert counts["answerRecoveredFromKbDocs"] is True and counts["webSearchUsed"] is False


# ---------- the default mode ----------

@pytest.mark.parametrize("value", [None, "", "false", "FALSE"])
def test_without_the_flag_a_model_orders_the_documents_in_one_call(value, outside, monkeypatch):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)
    monkeypatch.setenv("APP_ENV", "local")
    result = _curated().answer_question(PAIR)
    assert outside == ["model constructed", "budget claimed", ("sent", PAIR)]
    creatine, magnesium = (bound._record(i)["timing"]["general"] for i in ("ING_CREATINE", "ING_MAGNESIUM"))
    assert result["answer"].index(creatine) < result["answer"].index(magnesium)
    assert result["debugCounts"]["llmAnswerEnabled"] is True
    assert "llmAnswerFallbackReason" not in result["debugCounts"]


def test_the_two_modes_show_the_same_sentences_and_sources(outside, monkeypatch):
    monkeypatch.setenv(FLAG, "false")
    ordered = _curated().answer_question(PAIR)
    monkeypatch.setenv(FLAG, "true")
    local = _curated().answer_question(PAIR)
    assert sorted(bound._sentences(local["answer"])) == sorted(bound._sentences(ordered["answer"]))
    for key in ("caution", "sources", "mode"):
        assert local.get(key) == ordered.get(key)
