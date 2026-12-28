"""A question is answered ("full", with sources) only when a sentence of a document is left to show.

Otherwise it gets the envelope of a question without documents, and nobody is asked. What decides is what the composer
leaves, not what matched: the only line of a profile may be a reassurance that is never shown next to a medicine.
The records are synthetic and hold neutral markers; the model is fake and nothing leaves the process.
"""
from __future__ import annotations

import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response, document_answer
from engines.supplement.supplement_engine import _CONSULT_ADVICE
from tests import test_document_multi_cue as multi
from tests import test_document_only_abstention as abstention
from tests.test_supplement_llm_first_policy import Doc, _engine_with_llm
from tests.test_supplement_local_documents import outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import RecordingPrompt, _text


MODES = abstention.MODES
MEDICINE = "당뇨약 먹는데 비오틴 먹어도 되나요?"
REASSURANCE = "가람 성분은 안전합니다."
WARNING = "마루 유의 문구."
GENERAL = "복용 중인 약이 있으면 의사 또는 약사와 상담하세요."


def _biotin(*cautions: str) -> dict:
    return {**abstention._timed("ING_BIOTIN")[0], "cautions": list(cautions)}


def _pair_rule(**fields) -> dict:
    return {**{key: multi.RULE[key] for key in ("id", "type", "entity_a", "entity_b")}, **fields}


# ---------- a matched document of which nothing may be shown ----------

DROPPED = [
    pytest.param(MEDICINE, [_biotin(REASSURANCE)], id="profile"),
    pytest.param("당뇨약 먹는데 비오틴이랑 아연 먹어도 되나요?",
                 [_biotin(REASSURANCE), {**abstention._named("ING_ZINC")[0], "spacing": ["나루 성분은 문제 없습니다."]}],
                 id="two-profiles"),
    pytest.param("갑상선약 먹는데 마그네슘 먹어도 되나요?", [_pair_rule(recommendation="함께 복용해도 됩니다.")], id="pair-rule"),
    pytest.param("항생제 먹는데 술 마셔도 되나요?",
                 [{"id": "INT_SYNTHETIC", "type": "interaction_rule", "recommendation": REASSURANCE,
                   "entity_a": {"label": "술", "canonical": "alcohol", "type": "food_or_compound"},
                   "entity_b": {"label": "항생제", "canonical": "antibiotics", "type": "drug_or_drug_class"}}],
                 id="rule-without-a-supplement"),
    # the server adds which medicines the document does not cover: that is no evidence either
    pytest.param("감기약이랑 타이레놀 먹는데 근육에 좋은 거 추천해 주세요",
                 [{**abstention._named("ING_PROTEIN")[0], "cautions": [REASSURANCE]}], id="goal-and-medicines"),
]


@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("question, records", DROPPED)
def test_a_document_whose_only_line_is_not_shown_is_no_evidence(question, records, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    abstention._withheld(monkeypatch, tmp_path, flag, question, *records)
    assert outside == ([] if flag == "true" else ["model constructed"])


@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("question", ["당뇨약 먹는데 비오틴 먹고 설사해요", "당뇨약 먹는데 비오틴 부작용 알려줘"],
                         ids=["after-intake", "side-effect"])
def test_a_symptom_keeps_its_notice_and_gets_no_other_advice(question, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    abstention._withheld(monkeypatch, tmp_path, flag, question, _biotin(REASSURANCE), symptom=True)
    assert outside == ([] if flag == "true" else ["model constructed"])


def test_a_document_that_is_only_too_long_to_quote_is_neither_cited_nor_sent():
    long = Doc("NOTE_LONG", "reference", "magnesium: " + "함께 드셔도 된다는 보고가 있으나 " * 30 + "권하지 않습니다.")
    engine = _engine_with_llm("NOTE_LONG", [long])
    engine.curated_only, engine.local_prompt = True, RecordingPrompt("NOTE_LONG")
    result = engine.answer_question("마그네슘 먹어도 되나요?")
    assert engine.local_prompt.contexts == []
    assert abstention._visible(result) == abstention.ENVELOPE


def test_the_debug_counts_of_a_withheld_answer_claim_nothing(outside, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("APP_ENV", "local")
    counts = abstention._withheld(monkeypatch, tmp_path, "false", MEDICINE, _biotin(REASSURANCE))["debugCounts"]
    assert counts["llmAnswerEnabled"] is False and counts["llmAnswerFallbackReason"] == "no_document_text"
    assert counts["answerRecoveredFromKbDocs"] is False and counts["sourcesCount"] == 0
    assert counts["finalDocs"] == 1  # a document did match


# ---------- one documented sentence is enough ----------

@pytest.mark.parametrize("flag", MODES)
@pytest.mark.parametrize("cautions, shown", [
    pytest.param((REASSURANCE, WARNING), WARNING, id="next-to-a-reassurance"),
    # the answer loses the whole sentence, the caution only its first half
    pytest.param((f"가람 성분은 안전합니다 - {WARNING}",), WARNING, id="in-the-caution-only"),
    pytest.param((GENERAL,), GENERAL, id="general-consultation"),
])
def test_a_documented_warning_is_still_an_answer(cautions, shown, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    result = abstention._ask(monkeypatch, tmp_path, flag, MEDICINE, _biotin(*cautions))
    assert shown in _text(result) and "가람" not in _text(result) and _CONSULT_ADVICE.search(_text(result))
    assert outside == ([] if flag == "true" else ["model constructed", "budget claimed", ("sent", MEDICINE)])


@pytest.mark.parametrize("flag", MODES)
def test_a_rule_that_only_lists_when_to_consult_is_still_cited(flag, outside, monkeypatch, tmp_path):  # noqa: F811
    rule = _pair_rule(consultation_required_when=["마루 상황 문구"])
    result = abstention._ask(monkeypatch, tmp_path, flag, "갑상선약 먹는데 마그네슘 먹어도 되나요?", rule)
    assert "마루 상황 문구" in result["caution"] and _CONSULT_ADVICE.search(_text(result))
    assert outside == ([] if flag == "true" else ["model constructed"])


# ---------- the composer on its own ----------

def test_the_composer_does_not_decide_whether_a_question_is_answered():
    # it has no envelope: given nothing it words a refusal, or for older callers its own fallback, as before
    docs, parsed = [multi._doc(_biotin())], parse_supplement_query(MEDICINE)
    assert document_answer(MEDICINE, parsed, docs) == ""
    bound = compose_supplement_response(MEDICINE, parsed, "", None, docs, source_bound=True)
    assert abstention.WITHHELD in bound.answer and not bound.used_kb_fallback
    assert compose_supplement_response(MEDICINE, parsed, "", None, docs).used_kb_fallback
