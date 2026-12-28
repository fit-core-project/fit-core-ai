"""An explicit timing, symptom or medicine context is understood however it is spaced or conjugated.

Synthetic records hold neutral markers, so a sentence can only come from the field that holds it. The tracked documents
are only compared with themselves: the variant has to give the answer that the listed spelling gives.
"""
from __future__ import annotations

import pytest

from engines.supplement.query_understanding import EntityType, IntentType, parse_supplement_query
from engines.supplement.response_composer import (
    _SYMPTOM_AFTER_INTAKE_ANSWER,
    _SYMPTOM_NOTICE,
    compose_supplement_response,
)
from engines.supplement.supplement_engine import _CONSULT_ADVICE, _NO_EVIDENCE
from tests import test_document_multi_cue as multi
from tests import test_supplement_source_bound as bound
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_local_documents import FLAG, outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import _text


MAGNESIUM, RULE = multi.MAGNESIUM, multi.RULE
FOOD, ACTIVE, BED = "with_food", "exercise_related", "before_bed"


def _intents(question: str) -> set[IntentType]:
    return set(parse_supplement_query(question).intents)


def _drugs(question: str) -> set[str]:
    return {e.canonical for e in parse_supplement_query(question).entities if e.type == EntityType.DRUG_OR_DRUG_CLASS}


def _shown(question: str, *records: dict) -> str:
    """Answer and caution, as the user reads them."""
    composed = compose_supplement_response(question, parse_supplement_query(question), multi._answer(question, *records),
                                           None, [multi._doc(record) for record in records])
    return f"{composed.answer} {composed.caution or ''}"


# ---------- timing next to a medicine ----------

@pytest.mark.parametrize("cue, key", [
    ("취침 전", BED), ("자기 전", BED), ("공복", FOOD), ("식후", FOOD), ("운동 후", ACTIVE),  # as listed
    ("취침전", BED), ("취침  전", BED), ("취침 직전", BED), ("취침 30분 전", BED), ("취침 한 시간 전", BED),
    ("자기  전", BED), ("자기 직전", BED), ("자기 1시간 전", BED), ("잠들기 전", BED), ("수면 전", BED),
    ("빈 속", FOOD), ("식 후", FOOD), ("식 전", FOOD),
    ("운동전", ACTIVE), ("운동후", ACTIVE), ("운동 직전", ACTIVE), ("운동 30분 전", ACTIVE),
])
def test_a_cue_next_to_a_medicine_brings_its_line_after_the_rule(cue, key):
    answer = multi._answer(f"갑상선약 먹는데 마그네슘은 {cue}에 먹나요?", MAGNESIUM, RULE)
    before, _, after = answer.partition("마그네슘: ")
    assert all(RULE[field] in before for field in ("mechanism", "recommendation", "spacing_guidance"))
    assert sorted(bound._sentences(after)) == multi._expected(MAGNESIUM, (key,))


@pytest.mark.parametrize("asked", ["먹는시간은?", "복용시간 알려주세요", "몇시에 먹나요?"])
def test_a_joined_question_about_the_time_is_about_timing(asked):
    answer = multi._answer(f"갑상선약 먹는데 마그네슘 {asked}", MAGNESIUM, RULE)
    assert MAGNESIUM["timing"]["general"] in answer and RULE["recommendation"] in answer


@pytest.mark.parametrize("cue", ["밥 먹고", "밥먹고", "밥 먹기 전에", "밥먹은 뒤에", "아침밥 먹은 후에"])
def test_a_meal_told_as_a_verb_is_a_meal(cue):
    answer = multi._answer(f"갑상선약 먹는데 마그네슘은 {cue} 먹나요?", MAGNESIUM, RULE)
    assert RULE["recommendation"] in answer
    assert sorted(bound._sentences(answer.partition("마그네슘: ")[2])) == multi._expected(MAGNESIUM, (FOOD,))


def test_an_excluded_cue_stays_excluded():
    answer = multi._answer("갑상선약 먹는데 마그네슘은 빈 속 말고 취침전에 먹나요?", MAGNESIUM, RULE)
    assert MAGNESIUM["timing"][BED] in answer and MAGNESIUM["timing"][FOOD] not in answer


@pytest.mark.parametrize("remark", [
    "헤모글로빈 속 성분이 궁금한데", "취침약도 먹는데", "운동전문가인데", "운동후기 봤는데", "수면전문의가 권했는데",
    "수면 전반이 나쁜데", "식 전체를 바꿨는데", "몇시간 못 잤는데",
])
def test_a_lookalike_does_not_volunteer_timing_next_to_a_rule(remark):
    question = f"갑상선약 먹는데 {remark} 마그네슘 먹어도 되나요?"
    answer = multi._answer(question, MAGNESIUM, RULE)
    assert IntentType.TIMING not in _intents(question)
    assert RULE["recommendation"] in answer and not any(line in answer for line in MAGNESIUM["timing"].values())


# ---------- symptoms ----------

@pytest.mark.parametrize("symptom", [
    "속이 안 좋아요", "메스꺼워요", "어지러워요",  # as listed
    "속이안좋아요", "속이안 좋아요", "속 안 좋아요", "속이 쓰려요", "속 쓰림이 있어요", "메스껍습니다", "메스껍고 힘들어요",
    "어지럽습니다", "어지럼증이 있어요", "가렵습니다", "배 아파요", "배아파요", "배가아파요",
    "속이 쓰립니다", "배 아픕니다", "얼굴이 붓습니다", "얼굴이 부었어요", "입술이 부어요", "눈이 퉁퉁 부었습니다",
])
def test_a_symptom_brings_the_notice_the_consultation_and_every_caution(symptom):
    question = f"마그네슘 먹는데 {symptom}"
    shown = _shown(question, MAGNESIUM)
    assert IntentType.SIDE_EFFECT in _intents(question)
    assert _SYMPTOM_NOTICE in shown and _CONSULT_ADVICE.search(shown)
    for warning in [*MAGNESIUM["spacing"], *MAGNESIUM["cautions"]]:
        assert warning in shown


@pytest.mark.parametrize("told", [
    "복용 후 설사해요", "복용후 설사해요", "섭취후 메스껍습니다", "먹고나서 어지러워요", "먹고속이 안 좋아요", "먹으면속이 안 좋아요",
])
def test_a_symptom_after_intake_is_answered_as_one(told):
    question = f"마그네슘 {told}"
    assert {IntentType.SYMPTOM_AFTER_INTAKE, IntentType.SIDE_EFFECT} <= _intents(question)
    assert _SYMPTOM_AFTER_INTAKE_ANSWER in multi._answer(question, MAGNESIUM)


@pytest.mark.parametrize("question", [
    "마그네슘은 빈 속 안 좋나요?",  # whether an empty stomach is a bad idea
    "마그네슘 캡슐 속 안에 뭐가 있나요?",
    "마그네슘 흡수 속도 안 좋나요?",  # 속도, the speed
    "컵에 물을 부어 마그네슘을 타는데 언제 먹나요?",
    "약속이안좋게 끝났는데 마그네슘은 언제 먹나요?",
    "담배아프리카 여행 중인데 마그네슘은 언제 먹나요?",
])
def test_a_lookalike_is_not_a_symptom(question):
    assert not {IntentType.SIDE_EFFECT, IntentType.SYMPTOM_AFTER_INTAKE} & _intents(question)


@pytest.mark.parametrize("question", ["마그네슘 복용후기 보니 설사한대요", "마그네슘 복용후 운동해도 되나요?"])
def test_nothing_happened_after_intake(question):
    assert IntentType.SYMPTOM_AFTER_INTAKE not in _intents(question)


# ---------- medicines and pairs ----------

@pytest.mark.parametrize("medicine, canonical", [
    ("갑상선약", "thyroid medication"), ("갑상선 약", "thyroid medication"), ("갑상선  약", "thyroid medication"),
    ("혈압 약", "blood pressure medication"), ("고혈압 약", "blood pressure medication"), ("당뇨 약", "diabetes medication"),
    ("감기 약", "medication"),
])
@pytest.mark.parametrize("ending", ["{} 먹는데", "{}을 복용 중인데", "{}이랑 같이"])
def test_a_spaced_medicine_is_the_listed_one(medicine, canonical, ending):
    question = f"{ending.format(medicine)} 마그네슘 먹나요?"
    assert _drugs(question) == {canonical}
    assert IntentType.DRUG_INTERACTION in _intents(question)


def test_a_second_medicine_is_kept():
    assert _drugs("두통약이랑 갑상선 약 먹는데 마그네슘 먹어도 되나요?") == {"medication", "thyroid medication"}
    assert _drugs("와파린이랑 갑상선 약 먹는데 마그네슘 먹어도 되나요?") == {"warfarin", "thyroid medication"}


@pytest.mark.parametrize("remark", ["혈압 약간 높은데", "혈압 약 130인데", "갑상선 약해서", "당뇨 약하게 있는데"])
def test_weak_slightly_and_about_are_not_medicines(remark):
    listed = {"thyroid medication", "blood pressure medication", "diabetes medication"}
    assert not listed & _drugs(f"{remark} 마그네슘 먹어도 되나요?")


def test_taking_two_at_once_is_a_pair_and_an_amount_is_not():
    records = (MAGNESIUM, multi.CREATINE)
    question = "마그네슘이랑 크레아틴 한 번에 먹나요?"
    assert IntentType.SUPPLEMENT_INTERACTION in _intents(question)
    assert _CONSULT_ADVICE.search(_shown(question, *records))
    for amount in ("몇 알", "얼마나", "두 알씩", "2알씩"):
        assert IntentType.SUPPLEMENT_INTERACTION not in _intents(f"마그네슘이랑 크레아틴 한 번에 {amount} 먹나요?")


# ---------- through the engine, on the tracked documents ----------

@pytest.mark.parametrize("variant, listed, rule_id", [
    ("갑상선 약 먹는데 마그네슘은 취침전에 먹나요?", "갑상선약 먹는데 마그네슘은 취침 전에 먹나요?", "INT_MAGNESIUM_THYROID_MEDICATION"),
    ("갑상선약 먹는데 마그네슘은 빈 속에 먹나요?", "갑상선약 먹는데 마그네슘은 빈속에 먹나요?", "INT_MAGNESIUM_THYROID_MEDICATION"),
    ("혈압 약 먹는데 아르기닌은 운동전에 먹나요?", "혈압약 먹는데 아르기닌은 운동 전에 먹나요?",
     "INT_ARGININE_BLOOD_PRESSURE_MEDICATION"),
])
def test_the_variant_gets_the_answer_of_the_listed_spelling(variant, listed, rule_id, outside, monkeypatch):  # noqa: F811
    monkeypatch.setenv(FLAG, "true")
    engine = _curated()
    result, expected = engine.answer_question(variant), engine.answer_question(listed)
    assert outside == [] and result["mode"] == "full"
    assert rule_id in {source["id"] for source in result["sources"]}
    assert bound._key(bound._record(rule_id)["recommendation"]) in bound._key(result["answer"])
    assert _CONSULT_ADVICE.search(_text(result))
    assert bound._visible(result) == bound._visible(expected)


@pytest.mark.parametrize("question", [
    "홍삼은 취침전에 먹나요?", "홍삼이랑 마그네슘 빈 속에 먹나요?", "홍삼이랑 마그네슘 한 번에 먹나요?",
    "비타민E는 운동후에 먹나요?", "홍삼 먹는데 메스껍습니다", "갑상선 약 먹는데 홍삼은 빈 속에 먹나요?",
])
def test_an_ingredient_without_a_document_stays_withheld(question, outside, monkeypatch):  # noqa: F811
    monkeypatch.setenv(FLAG, "true")
    result = _curated().answer_question(question)
    assert outside == []
    assert result["answer"] == _NO_EVIDENCE and result["sources"] == [] and result["mode"] == "degraded"
