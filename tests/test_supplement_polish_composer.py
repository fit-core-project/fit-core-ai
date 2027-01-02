"""Composer policy reliability (FCPolish-7485): honest gaps, consult and quoted evidence limits.

Everything here is synthetic: two made-up profiles stand in for the curated KB, so no test depends on what the real
documents say. The composer may only say what those documents lack or quote them word for word.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

import engines.supplement.response_composer as rc
from engines.supplement.query_understanding import parse_supplement_query


@dataclass
class Doc:
    page_content: str
    metadata: dict = field(default_factory=dict)


LIMIT = "크레아틴의 지구력 향상 효과는 근거가 확실하지 않습니다."
CREATINE_TEXT = "\n".join([
    "Name: 크레아틴",
    "Category: amino_acid",
    "Common uses:",
    "- 근력 운동 보조",
    "Cautions:",
    f"- {LIMIT}",
    "- 신장질환이 있으면 의료진과 상담하세요.",
])
MAGNESIUM_TEXT = "\n".join([
    "Name: 마그네슘",
    "Category: mineral",
    "Common uses:",
    "- 근육 기능 유지",
    "Cautions:",
    "- 설사가 생길 수 있습니다.",
])
CREATINE_META = {"id": "ING_CREATINE", "source": "ingredient_profile", "canonical": "creatine"}
MAGNESIUM_META = {"id": "ING_MAGNESIUM", "source": "ingredient_profile", "canonical": "magnesium"}


def _kb(creatine_text: str = CREATINE_TEXT, magnesium_text: str = MAGNESIUM_TEXT):
    return (
        (creatine_text, CREATINE_META, "ingredient_profile"),
        (magnesium_text, MAGNESIUM_META, "ingredient_profile"),
    )


def _docs(creatine_text: str = CREATINE_TEXT, magnesium_text: str = MAGNESIUM_TEXT) -> list[Doc]:
    return [Doc(creatine_text, dict(CREATINE_META)), Doc(magnesium_text, dict(MAGNESIUM_META))]


@pytest.fixture
def kb(monkeypatch):
    """The two synthetic profiles are the whole curated KB."""
    monkeypatch.setattr(rc, "_curated_kb", lambda: _kb())


def _use_kb(monkeypatch, **texts) -> None:
    records = _kb(**texts)
    monkeypatch.setattr(rc, "_curated_kb", lambda: records)


# ---------- efficacy cue ----------

@pytest.mark.parametrize("question", [
    "마그네슘이 수면에 도움이 되나요?",
    "마그네슘을 복용하는 것이 피로를 극복하는 데 도움이 됩니까?",
    "마그네슘이 수면에 도움은 될까요?",
    "마그네슘 수면에 도움 돼요?",
])
def test_helps_with_a_particle_is_an_efficacy_question(question):
    assert rc._is_efficacy_question(question)


@pytest.mark.parametrize("question", ["마그네슘은 언제 먹나요?", "마그네슘이랑 크레아틴 같이 먹어도 되나요?"])
def test_plain_timing_and_pairing_questions_are_not_efficacy_questions(question):
    assert not rc._is_efficacy_question(question)


def test_the_word_help_is_not_a_claimed_effect():
    assert rc._claim_words("마그네슘이 수면에 도움이 되나요?", {"마그네슘"}) == ["수면"]


# ---------- evidence limits are quoted, never written ----------

def test_stated_limit_needs_limit_wording_and_a_word_of_the_question():
    creatine = SimpleNamespace(canonical="creatine")
    docs = _docs()
    assert rc._stated_limits(creatine, docs, ["지구력"]) == [LIMIT]
    assert rc._stated_limits(creatine, docs, ["신장질환"]) == []  # a warning, not a limit on evidence
    assert rc._stated_limits(creatine, docs, ["복용", "효과", "근거"]) == []  # words every profile has
    assert rc._stated_limits(creatine, docs, ["수면"]) == []  # a limit on another effect answers nothing


def test_stated_limit_is_read_only_from_the_ingredients_own_selected_profile():
    magnesium = SimpleNamespace(canonical="magnesium")
    assert rc._stated_limits(magnesium, _docs(), ["지구력"]) == []
    assert rc._stated_limits(SimpleNamespace(canonical="creatine"), [], ["지구력"]) == []


def test_unconfirmed_effect_keeps_its_honest_lead_and_quotes_the_documented_limit(kb):
    question = "크레아틴 먹으면 지구력 좋아지나요?"
    parsed = parse_supplement_query(question)
    original = "크레아틴: 물과 함께 드세요."
    answer = rc._apply_efficacy_policy(original, question, parsed, _docs()[:1])

    assert "확인할 수 없습니다" in answer or "직접 확인한 근거" in answer
    assert LIMIT in answer
    assert answer.endswith(original)
    assert answer.index(LIMIT) < answer.index(original)
    assert "좋아집니다" not in answer and "효과가 있습니다" not in answer


def test_no_limit_is_invented_when_the_profile_states_none(monkeypatch):
    plain = CREATINE_TEXT.replace(f"- {LIMIT}\n", "")
    _use_kb(monkeypatch, creatine_text=plain)
    question = "크레아틴 먹으면 지구력 좋아지나요?"
    answer = rc._apply_efficacy_policy("크레아틴: 물과 함께 드세요.", question, parse_supplement_query(question),
                                       _docs(creatine_text=plain)[:1])

    assert "효과의 근거에 대해" not in answer
    assert "근거가 확실하지" not in answer


# ---------- comparison: the documents rank nothing ----------

@pytest.mark.parametrize("text", [
    "크레아틴 vs 마그네슘", "둘 중 뭐가 나아요", "크레아틴이랑 마그네슘 중에 뭐 먹을까요", "어느 쪽이 더 좋아요", "비교해 주세요",
])
def test_comparison_wording(text):
    assert rc._COMPARISON_RE.search(text)


@pytest.mark.parametrize("text", ["비교적 안전한가요", "식전이 나아요, 식후가 나아요?", "언제 먹나요"])
def test_not_comparison_wording(text):
    assert not rc._COMPARISON_RE.search(text)


def test_comparison_of_two_documented_ingredients_is_said_to_be_undocumented(kb):
    question = "크레아틴 vs 마그네슘 뭐가 더 나아요?"
    parsed = parse_supplement_query(question)
    note = rc._uncompared_note(question, rc._supplement_entities(parsed), parsed)

    assert note is not None
    assert "크레아틴" in note and "마그네슘" in note
    assert "비교에 대한 자료가 없어" in note
    assert "판단하지 않습니다" in note  # no ranking and no go-ahead


def test_no_comparison_note_when_a_document_names_both(monkeypatch):
    _use_kb(monkeypatch, creatine_text=CREATINE_TEXT + "\n- 마그네슘과는 따로 안내된 차이가 있습니다.")
    question = "크레아틴 vs 마그네슘 뭐가 더 나아요?"
    parsed = parse_supplement_query(question)

    assert rc._uncompared_note(question, rc._supplement_entities(parsed), parsed) is None


def test_no_comparison_note_without_comparison_wording_or_a_second_ingredient(kb):
    together = "크레아틴이랑 마그네슘은 언제 먹나요?"
    parsed = parse_supplement_query(together)
    assert rc._uncompared_note(together, rc._supplement_entities(parsed), parsed) is None

    alone = "크레아틴은 식전이랑 식후 중에 뭐가 나아요?"
    parsed = parse_supplement_query(alone)
    assert rc._uncompared_note(alone, rc._supplement_entities(parsed), parsed) is None


# ---------- a topic the documents do not speak of ----------

def test_doping_question_is_told_the_documents_hold_nothing_on_it(kb):
    question = "도핑 검사 받는 선수인데 크레아틴 먹어도 되나요?"
    notes = rc._coverage_notes(question, parse_supplement_query(question), _docs()[:1])

    assert any("크레아틴" in note and "도핑·금지약물 해당 여부에 대한 자료가 없어" in note for note in notes)
    assert not any("금지약물이 아닙" in note or "검사에 걸리지 않" in note for note in notes)


def test_no_doping_note_when_the_ingredients_document_speaks_of_it(monkeypatch):
    _use_kb(monkeypatch, creatine_text=CREATINE_TEXT + "\n- 도핑 관련 안내는 소속 단체에 확인하세요.")
    question = "도핑 검사 받는 선수인데 크레아틴 먹어도 되나요?"
    notes = rc._coverage_notes(question, parse_supplement_query(question), _docs()[:1])

    assert not any("도핑·금지약물" in note for note in notes)


# ---------- consult ----------

@pytest.mark.parametrize("texts, expected", [
    (("의사 또는 약사와 상담하세요.",), True),
    ((None, "주치의와 상의하세요."), True),
    (("구체적인 복용량과 횟수는 의사 또는 약사에게 확인하세요.",), True),
    (("전문가용 제품입니다. 근거 문서에서 확인할 수 없습니다.",), False),  # who and what in different sentences
    (("증상이 계속되면 진료를 받으세요.",), False),
    ((None, None), False),
])
def test_consult_sentence_names_whom_to_ask_and_what_to_do(texts, expected):
    assert rc._has_consult_sentence(*texts) is expected


def test_a_high_dose_question_owes_a_consult_even_without_a_risk_intent():
    question = "마그네슘 고용량으로 먹어도 되나요?"
    assert rc._owes_consult(question, parse_supplement_query(question), False)


def test_a_risk_query_owes_a_consult():
    question = "마그네슘은 언제 먹나요?"
    assert rc._owes_consult(question, parse_supplement_query(question), True)


def test_an_emergency_gets_no_extra_instruction():
    question = "마그네슘 고용량으로 먹고 숨쉬기 힘들어요"
    parsed = parse_supplement_query(question)
    assert rc.describes_urgent_symptom(question)
    assert not rc._owes_consult(question, parsed, True)


@pytest.mark.parametrize("question", [
    "크레아틴 장기 복용해도 되나요?",
    "크레아틴 고용량으로 먹어도 되나요?",
])
def test_source_bound_answer_to_a_way_of_taking_ends_up_with_one_consult(kb, question):
    parsed = parse_supplement_query(question)
    docs = _docs()[:1]
    composed = rc.compose_supplement_response(
        question=question, parsed_query=parsed, generated_answer=rc.document_answer(question, parsed, docs),
        generated_caution=None, selected_docs=docs, source_bound=True,
    )

    assert rc._has_consult_sentence(composed.answer, composed.caution)
    assert composed.answer.count(rc._CONSULT_TEXT) <= 1
    for phrase in rc._UNSAFE_PHRASES:
        assert phrase not in composed.answer


def test_cited_warning_survives_next_to_the_new_notes(kb):
    question = "크레아틴 vs 마그네슘 뭐가 더 나아요?"
    parsed = parse_supplement_query(question)
    docs = _docs()
    composed = rc.compose_supplement_response(
        question=question, parsed_query=parsed, generated_answer=rc.document_answer(question, parsed, docs),
        generated_caution=None, selected_docs=docs, source_bound=True,
    )
    shown = f"{composed.answer} {composed.caution or ''}"

    assert "설사가 생길 수 있습니다" in shown
    assert "신장질환이 있으면 의료진과 상담하세요" in shown


@pytest.mark.parametrize("question", [
    "비오틴으로 머리카락이 다시 자라나요?",
    "마그네슘은 피로가 풀리나요?",
    "아연 먹으면 테스토스테론 농도를 높여주나요?",
])
def test_specific_outcome_is_not_a_documented_use(question):
    assert rc._is_efficacy_question(question)


def test_ingredient_name_only_comes_from_the_selected_profile(kb):
    q = "크레아틴이랑 이 보충제 같은 원료예요?"
    parsed = parse_supplement_query(q)
    profile = CREATINE_TEXT.replace("근력 운동 보조", "근력 운동 보조(원료명: 합성표기)")
    notes = " ".join(rc._coverage_notes(q, parsed, _docs(profile)))
    assert "합성표기" in notes and "같은지 확인할 수 없" in notes
    assert "합성표기" not in " ".join(rc._coverage_notes(q, parsed, _docs()))
