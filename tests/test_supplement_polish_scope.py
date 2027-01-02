"""Independent variations: background cannot certify a product or suppress a scoped warning."""
import pytest

from engines.supplement.query_understanding import parse_supplement_query
from tests.test_supplement_screening import _ask


@pytest.mark.parametrize("question, intent", [
    ("When should we take vitamin C?", "timing"),
    ("야간 근무 후 첫 끼에 칼슘을 먹나요?", "timing"),
    ("자전거 타는 중에 BCAA 마셔도 돼요?", "timing"),
    ("철분하고 우유를 마셔도 되나요?", "food_compound_interaction"),
    ("비타민C를 오래 머거도 되나여", "long_term_use"),
    ("아연 먹었더니 토할 뻔했어요", "side_effect"),
    ("비타민B군 복용 중인데 발끝이 찌릿해요", "symptom_after_intake"),
    ("My sister has CKD. Can she use protein powder?", "condition_safety"),
    ("항우울제를 먹는데 밀크시슬을 복용해도 되나요?", "drug_interaction"),
])
def test_conversational_phrases(question, intent):
    assert intent in {value.value for value in parse_supplement_query(question).intents}


@pytest.mark.parametrize("question, doc", [
    ("비건 식단인데 철분을 공복에 먹는 게 좋나요?", "ING_IRON"),
    ("채식 4년 차인데 철분과 칼슘을 같이 먹어도 되나요?", "INT_IRON_CALCIUM"),
    ("도핑 검사를 받는 육상 선수인데 마그네슘은 언제 먹어요?", "ING_MAGNESIUM"),
    ("Vegetarian here. When should I take iron?", "ING_IRON"),
])
def test_premise_does_not_block_supported_subquestion(question, doc):
    out, ids, _ = _ask(question)
    assert doc in ids
    assert "확인할 수 없" in out["answer"]


@pytest.mark.parametrize("question", [
    "도핑 검사에서 크레아틴 걸리나요?",
    "도핑 검사를 받는 선수인데 이 크레아틴이 금지 약물인가요?",
    "비건 식단인데 마그네슘이 동물성 원료인가요?",
    "비건 인증을 받은 마그네슘인가요?",
    "채식주의자라 비타민D 캡슐에 젤라틴이 들어 있는지 알고 싶어요.",
])
def test_unverified_product_claim_still_refused(question):
    out, ids, calls = _ask(question)
    assert not ids and not calls and out["mode"] == "degraded"
