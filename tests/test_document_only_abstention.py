"""A matched document with nothing to say about the question is no reason to say something of our own.

The records are synthetic: every field is a neutral marker, so a sentence that is neither a marker nor one of the fixed
notices below was made up by the server. Every case goes through answer_question on the real constructor, on the
documents alone and in the default mode with a (fake) model; nothing leaves the process.
"""
from __future__ import annotations

import json
import re

import pytest

from engines.supplement.supplement_engine import _CONSULT_ADVICE, SupplementRAGEngine
from tests import test_document_multi_cue as multi
from tests import test_supplement_source_bound as bound
from tests.test_supplement_llm_first_policy import Doc
from tests.test_supplement_local_documents import FLAG, outside  # noqa: F401  (fixture)
from tests.test_supplement_screening import _ask as _ask_tracked
from tests.test_supplement_topicality import _text


MODES = [pytest.param("true", id="documents-only"), pytest.param("false", id="default")]
FILES = {"ingredient_profile": "supplement_ingredient_profiles.json",
         "interaction_rule": "supplement_interaction_rules.json",
         "safety_rule": "supplement_safety_rules.json"}
# Spelled out here on purpose: a notice may say what is missing and whom to ask, and nothing about an ingredient.
WITHHELD = "확보된 근거 문서에서 이 질문에 답할 내용을 확인할 수 없어 답변을 보류합니다."
SYMPTOM = "불편한 증상이 심하거나 계속되면 진료를 받으세요."
# what a question without any document gets: when nothing of the matched ones is left to show, there is none either
ENVELOPE = {
    "answer": "확인된 근거 문서가 부족해 이 질문에는 답변을 보류합니다. 제품명과 성분표, 함량을 알려 주세요. "
              "복용 여부는 의사 또는 약사와 상담하세요.",
    "sources": [], "mode": "degraded", "degraded_reason": "no_documents",
}
NOTICES = {
    WITHHELD, SYMPTOM, bound.LEAD,
    "복용 여부는 의사 또는 약사와 상담하세요.",
    "복용 전 의사 또는 약사와 상담하세요.",
    "개인 상태, 복용 중인 약, 용량에 따라 달라질 수 있으므로 의사 또는 약사와 상담하세요.",
    "개인 상태, 복용 중인 약, 용량에 따라 달라질 수 있으므로 복용 전 의사 또는 약사와 상담하세요.",
    # added whenever the question names no ingredient
    "확인되지 않은 제품이나 성분이 함께 있다면 안전하다고 단정하기 어렵습니다.",
    "제품명, 성분표, 함량, 복용량을 알려주면 확인 가능한 성분과 나눠서 볼 수 있습니다.",
}
NAMES = {"ING_MAGNESIUM": "마그네슘", "ING_CREATINE": "크레아틴", "ING_ZINC": "아연", "ING_PROTEIN": "프로틴",
         "ING_OMEGA3": "오메가3", "ING_BIOTIN": "비오틴"}


def _named(*ids: str) -> list[dict]:
    """Profiles that hold a name and nothing else."""
    return [{"id": record_id, "type": "ingredient_profile", "name": NAMES[record_id]} for record_id in ids]


def _timed(*ids: str) -> list[dict]:
    """Profiles that only know when: no spacing, no caution."""
    return [{**multi._profile(record_id, NAMES[record_id], mark), "spacing": [], "cautions": []}
            for record_id, mark in zip(ids, ("가람", "나루", "바다"))]


def _texts(value) -> list[str]:
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in _texts(item)] if isinstance(value, list) else [str(value)]


def _unsourced(result: dict, *records: dict) -> list[str]:
    """What is shown although no record says it and it is not a notice."""
    allowed = NOTICES | {sentence for text in _texts(list(records)) for sentence in bound._sentences(text)}
    label = re.compile(rf"^(?:{'|'.join(NAMES.values())}): ")
    return [s for s in bound._sentences(_text(result)) if s not in allowed and label.sub("", s) not in allowed]


def _visible(result: dict) -> dict:
    return {key: value for key, value in result.items() if key not in {"debugTimingMs", "debugCounts"}}


def _answered(monkeypatch, tmp_path, flag: str, question: str, *records: dict) -> dict:
    documents = tmp_path / "documents"
    documents.mkdir()
    for source, filename in FILES.items():
        (documents / filename).write_text(
            json.dumps([record for record in records if record["type"] == source], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(FLAG, flag)
    return SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(question)


def _ask(monkeypatch, tmp_path, flag: str, question: str, *records: dict) -> dict:
    """A question of which something documented is shown: every matched document is cited."""
    result = _answered(monkeypatch, tmp_path, flag, question, *records)
    assert result["mode"] == "full"
    assert {source["id"] for source in result["sources"]} == {record["id"] for record in records}
    return result


def _withheld(monkeypatch, tmp_path, flag: str, question: str, *records: dict, symptom: bool = False) -> dict:
    """A question of which nothing documented can be shown: the whole envelope, without a source, a caution or a claim."""
    result = _answered(monkeypatch, tmp_path, flag, question, *records)
    answer = f"{ENVELOPE['answer']} {SYMPTOM}" if symptom else ENVELOPE["answer"]
    assert _visible(result) == {**ENVELOPE, "answer": answer}
    assert _CONSULT_ADVICE.search(_text(result))
    return result


# ---------- nothing usable in the matched documents ----------

THREE = ("ING_MAGNESIUM", "ING_CREATINE", "ING_ZINC")
WITHOUT_AN_ANSWER = [
    pytest.param("당뇨약 먹는데 마그네슘이랑 크레아틴이랑 아연 먹어도 되나요?", _timed(*THREE), id="three-and-a-medicine"),
    pytest.param("당뇨약 먹는데 마그네슘이랑 크레아틴이랑 아연 먹어도 되나요?", _named(*THREE), id="three-names-and-a-medicine"),
    pytest.param("와파린 먹는데 오메가3 먹어도 되나요?", _timed("ING_OMEGA3"), id="one-and-a-medicine"),
    pytest.param("마그네슘이랑 크레아틴 같이 먹어도 되나요?", _named(*THREE[:2]), id="two-together"),
    pytest.param("마그네슘은 자기 전에 먹나요?",
                 [{**_timed("ING_MAGNESIUM")[0], "timing": {"with_food": "가람 식사 문구.", "exercise_related": "가람 활동 문구."}}],
                 id="another-timing"),
    pytest.param("마그네슘은 언제 먹나요?", _named("ING_MAGNESIUM"), id="no-timing"),
    pytest.param("근육에 좋은 거 추천해줘", _named("ING_PROTEIN", "ING_CREATINE"), id="goal"),
    pytest.param("마그네슘 수면에 도움 되나요?", _named("ING_MAGNESIUM"), id="efficacy"),
]


@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("question, records", WITHOUT_AN_ANSWER)
def test_nothing_usable_is_said_to_be_missing_and_not_made_up(question, records, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _withheld(monkeypatch, tmp_path, flag, question, *records)
    # a line about something else is not offered in place of an answer
    assert not any(mark in _text(result) for mark in ("가람", "나루", "바다"))
    # there is nothing to put in order: no reservation is claimed and the question stays here
    assert outside == ([] if flag == "true" else ["model constructed"])


@pytest.mark.parametrize("flag", MODES)
def test_a_symptom_without_a_document_still_gets_the_notice(flag, outside, monkeypatch, tmp_path):  # noqa: F811
    _withheld(monkeypatch, tmp_path, flag, "마그네슘 먹었는데 설사해요", *_named("ING_MAGNESIUM"), symptom=True)
    assert outside == ([] if flag == "true" else ["model constructed"])


@pytest.mark.parametrize("flag", MODES)
def test_a_rule_that_only_says_when_to_consult_is_not_filled_in(flag, outside, monkeypatch, tmp_path):  # noqa: F811
    # the id used to be enough for an answer about kidneys and protein that the record does not hold
    rule = {"id": "SAFE_KIDNEY_PROTEIN", "type": "safety_rule", "affected_entities": ["protein"],
            "trigger_conditions": ["신장질환"], "when_to_consult": "마루 상황 문구."}
    result = _ask(monkeypatch, tmp_path, flag, "신장질환이 있는데 프로틴 먹어도 되나요?", rule)
    assert _unsourced(result, rule) == []
    assert WITHHELD in result["answer"] and rule["when_to_consult"] in result["caution"]
    assert outside == ([] if flag == "true" else ["model constructed"])


@pytest.mark.parametrize("flag, reason", [("true", "documents_only"), ("false", "no_document_text")])
def test_the_debug_counts_say_why_no_model_was_asked(flag, reason, outside, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("APP_ENV", "local")
    counts = _withheld(monkeypatch, tmp_path, flag, "마그네슘은 언제 먹나요?", *_named("ING_MAGNESIUM"))["debugCounts"]
    assert counts["llmAnswerEnabled"] is False and counts["llmAnswerFallbackReason"] == reason
    assert counts["answerRecoveredFromKbDocs"] is False


# ---------- a documented sentence is not traded for one of our own ----------

@pytest.mark.parametrize("flag", MODES)
def test_a_lone_reassurance_next_to_a_medicine_is_neither_shown_nor_replaced(flag, outside, monkeypatch, tmp_path):  # noqa: F811
    record = {**_timed("ING_BIOTIN")[0], "cautions": ["가람 성분은 안전합니다."]}
    result = _withheld(monkeypatch, tmp_path, flag, "당뇨약 먹는데 비오틴 먹어도 되나요?", record)
    assert "가람" not in _text(result)
    assert outside == ([] if flag == "true" else ["model constructed"])


@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("field, text", [
    pytest.param("spacing", "가람 성분과 간격을 두면 안전합니다.", id="spacing"),
    pytest.param("cautions", "가람 출혈 상태가 아니면 문제 없습니다.", id="bleeding"),
])
def test_a_reassuring_document_brings_no_medicine_it_does_not_name(field, text, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    record = {**_timed("ING_BIOTIN")[0], field: [text]}
    result = _ask(monkeypatch, tmp_path, flag, "비오틴은 언제 먹나요?", record)
    assert _unsourced(result, record) == []
    assert record["timing"]["general"] in result["answer"] and _CONSULT_ADVICE.search(_text(result))


@pytest.mark.parametrize("wrapped", ["정보가 부족", "정보가\n부족", "정보가  부족"], ids=["plain", "line-break", "two-spaces"])
def test_a_wrapped_line_in_a_note_costs_no_warning(wrapped):
    # an indexed note keeps its line breaks; "정보가 부족" is then the document's wording, not a refusal
    question = bound.PAIR
    note = Doc("NOTE_SYNTHETIC", "reference", f"마그네슘(magnesium) 마루 안전성 {wrapped}하므로 약사와 상담하세요.")
    expected, _, _ = _ask_tracked(question)
    result, sources, _ = _ask_tracked(question, extra_docs=(note,))
    assert "NOTE_SYNTHETIC" in sources and "마루 안전성 정보가 부족하므로 약사와 상담하세요." in result["answer"]
    assert set(bound._sentences(expected["answer"])) <= set(bound._sentences(result["answer"]))


# ---------- what the documents do say is still shown ----------

@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("question, field", [
    pytest.param("당뇨약 먹는데 마그네슘이랑 크레아틴이랑 아연 먹어도 되나요?", "spacing", id="spacing"),
    pytest.param("당뇨약 먹는데 마그네슘이랑 크레아틴이랑 아연 먹어도 되나요?", "cautions", id="caution"),
    pytest.param("마그네슘이랑 크레아틴이랑 아연은 언제 먹나요?", None, id="timing"),
])
def test_one_usable_line_is_answered_and_ordered_as_before(question, field, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    records = _timed(*THREE)
    line = records[2]["timing"]["general"]
    if field:
        line = "마루 유의 문구."
        records[2][field] = [line]
    result = _ask(monkeypatch, tmp_path, flag, question, *records)
    assert WITHHELD not in result["answer"] and f"아연: {line}" in result["answer"]
    assert outside == ([] if flag == "true" else ["model constructed", "budget claimed", ("sent", question)])
