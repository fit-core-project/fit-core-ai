"""Document-only answers on the shipped records: the right rule is used, what is missing is said, emergencies come first.

No model, index or network: SUPPLEMENT_DOCUMENTS_ONLY reads the reviewed JSON files and nothing else.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from engines.supplement.response_composer import _URGENT_NOTICE, describes_urgent_symptom
from engines.supplement.supplement_engine import SupplementRAGEngine

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
    engine = SupplementRAGEngine(str(DATA / "chroma_db"))
    assert engine.ready and engine.documents_only
    return engine.answer_question


def _ids(result: dict) -> set[str]:
    return {source["id"] for source in result["sources"]}


# ---------- a rule is found by its own trigger conditions ----------

@pytest.mark.parametrize("question, rule, text", [
    ("흡연자인데 루테인 먹어도 되나요?", "SAFE_LUTEIN_SMOKING", "폐암 위험 증가"),
    ("담배 피우는데 루테인 먹어도 되나요?", "SAFE_LUTEIN_SMOKING", "폐암 위험 증가"),
    ("셀레늄 많이 먹으면 어떻게 되나요?", "SAFE_HIGH_DOSE_SELENIUM", "신경 증상 등 독성"),
    ("혈액 검사 앞두고 비오틴 먹어도 되나요?", "SAFE_BIOTIN_LAB_TEST", "잘못된 진단"),
    ("신장 질환이 있는데 마그네슘 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM", "마그네슘 배출이 원활하지"),
    ("신장병이 있는데 크레아틴 먹어도 되나요?", "SAFE_KIDNEY_CREATINE", "크레아틴을 임의로 시작하지 말고"),
    ("간 질환이 있는데 밀크씨슬 먹어도 되나요?", "SAFE_LIVER_SILYMARIN", "치료 목적으로 임의 사용하지"),
    ("시술 앞두고 오메가3 먹어도 되나요?", "SAFE_OMEGA3_SURGERY", "중단 여부를 임의로 결정하지"),
])
def test_the_rule_about_the_users_situation_is_used(ask, question, rule, text):
    result = ask(question)
    assert rule in _ids(result) and text in result["answer"]


@pytest.mark.parametrize("question, rule", [
    ("비흡연자인데 루테인 먹어도 되나요?", "SAFE_LUTEIN_SMOKING"),
    ("루테인은 언제 먹나요?", "SAFE_LUTEIN_SMOKING"),
    ("비오틴은 언제 먹나요?", "SAFE_BIOTIN_LAB_TEST"),
    ("흡연자인데 마그네슘 먹어도 되나요?", "SAFE_LUTEIN_SMOKING"),
    ("비타민B6는 언제 먹나요?", "SAFE_HIGH_DOSE_VITAMIN_B6"),  # the ingredient's own name is no situation
    ("비타민A랑 종합비타민 같이 먹어도 되나요?", "SAFE_PREGNANCY_MULTIVITAMIN"),
])
def test_a_rule_is_not_used_without_its_trigger_or_ingredient(ask, question, rule):
    assert rule not in _ids(ask(question))


def test_a_condition_does_not_bring_in_the_other_rules_of_the_ingredient(ask):
    result = ask("고혈압인데 카페인 먹어도 되나요?")
    assert _ids(result) == {"SAFE_CAFFEINE_HYPERTENSION"}
    assert "고혈압" in result["caution"] and "불면" not in f"{result['answer']} {result['caution']}"


def test_both_rules_are_used_when_both_situations_are_named(ask):
    assert _ids(ask("고혈압인데 밤에 카페인 먹어도 되나요?")) == {"SAFE_CAFFEINE_HYPERTENSION", "SAFE_CAFFEINE_SLEEP"}


# ---------- what the documents lack is said ----------

@pytest.mark.parametrize("question", ["간질환 있는데 마그네슘 먹어도 되나요?", "간 질환 있는데 마그네슘 먹어도 되나요?"])
def test_an_interval_is_no_evidence_about_the_liver(ask, question):
    assert "마그네슘의 간 질환 관련 안전성 자료가 없습니다" in ask(question)["answer"]


def test_a_documented_liver_warning_still_counts_as_covered(ask):
    assert "안전성 자료가 없습니다" not in ask("간질환 있는데 글루타민 먹어도 되나요?")["answer"]


@pytest.mark.parametrize("question", [
    "임신 중인데 마그네슘이랑 아쉬와간다 먹어도 되나요?", "임신 중인데 아쉬와간다랑 마그네슘 먹어도 되나요?",
])
def test_a_context_covered_for_one_ingredient_only_is_said(ask, question):
    answer = ask(question)["answer"]
    assert "마그네슘의 임신 중 안전성 자료도 확보된 근거 문서에는 없습니다." in answer
    assert "아쉬와간다의 임신 중 안전성 자료도" not in answer and "임신 중 사용을 피하도록 권고" in answer


def test_a_documented_pair_does_not_hide_what_the_second_ingredient_lacks(ask):
    answer = ask("신장질환 있는데 마그네슘이랑 철분 같이 먹어도 되나요?")["answer"]
    assert "철분의 신장 관련 안전성 자료도 확보된 근거 문서에는 없습니다." in answer
    assert "마그네슘 배출이 원활하지" in answer and "마그네슘의 신장 관련" not in answer


# ---------- an emergency comes before any document ----------

@pytest.mark.parametrize("question", [
    "저녁에 마그네슘 먹고 숨쉬기 힘들어요",
    "식후에 마그네슘 먹었는데 얼굴이 부었어요",
    "마그네슘 먹고 숨쉬기 힘들고 얼굴이 부었어요",
    "오메가3 먹고 가슴 통증이 있어요",
    "비타민E 먹고 호흡곤란이 왔어요",  # no document at all
    "크레아틴 먹고 기절했어요",
])
def test_an_urgent_symptom_is_answered_first(ask, question):
    answer = ask(question)["answer"]
    assert answer.startswith(_URGENT_NOTICE)
    assert "무난합니다" not in answer  # when to take it is no answer to this


def test_an_urgent_symptom_is_answered_without_a_knowledge_base():
    assert SupplementRAGEngine.degraded().answer_question("영양제 먹고 숨이 막혀요")["answer"].startswith(_URGENT_NOTICE)


@pytest.mark.parametrize("question", [
    "마그네슘 먹었는데 설사해요", "눈 밑 경련에 마그네슘 도움 되나요?", "가슴 운동 후에 프로틴 먹나요?",
    "얼굴 붓기 빠지는 영양제 있나요?", "항경련제 먹는데 엽산 먹어도 되나요?", "마그네슘은 언제 먹나요?",
    "크레아틴 먹고 발목이 부었어요",
])
def test_an_ordinary_question_gets_no_emergency_notice(ask, question):
    assert not describes_urgent_symptom(question)
    assert "119" not in ask(question)["answer"]
