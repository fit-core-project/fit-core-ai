"""What the tracked documents say on meals, absorption and the form of an ingredient is shown for every ordinary wording,
next to the other parts of the question. A condition the user rules out gets no note on missing data, and keeps its warning.
None of this changes what a model is sent.

Tracked KB, no network. Each wording here was written for this file.
"""
from __future__ import annotations

import socket

import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import _apply_efficacy_policy, _asked_contexts
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_llm_first_policy import FakePrompt, _engine_with_llm
from tests.test_supplement_screening import _curated_docs

MULTIVITAMIN_FOOD = "속 불편을 줄이기 위해 식후 복용을 고려할 수 있습니다."
ZINC_FOOD = "공복 복용 시 메스꺼움이나 위장 불편이 있으면 식후 복용을 고려하세요."
MAGNESIUM_FOOD = "속이 불편하면 공복보다 식후 복용을 고려할 수 있습니다."
OMEGA3_FOOD = "지방이 있는 식사와 함께 복용하면 비린 트림이나 위장 불편을 줄이는 데 도움이 될 수 있습니다."
VITAMIN_C_FOOD = "공복에 속쓰림이나 위장 불편이 있으면 식후 복용을 고려하세요."
VITAMIN_D_FAT = "비타민D는 지용성이라 지방이 포함된 식사 후 복용하면 흡수에 유리할 수 있습니다."
LUTEIN_FAT = "루테인은 지용성 성분이라 지방이 포함된 식사와 함께 또는 식후에 복용하면 흡수에 유리할 수 있습니다."
COQ10_FAT = "코엔자임Q10은 지용성 성분이라 제품 지침에 따라 식사와 함께 또는 식후에 복용하면 흡수에 유리할 수 있습니다."
IRON_FOOD = "철분은 공복에 흡수가 유리할 수 있지만 속 불편이 있으면 소량의 음식과 함께 복용할 수 있습니다."
CALCIUM_FORMS = "탄산칼슘 제품은 식사와 함께 복용하는 것이 흡수에 유리하고, 구연산칼슘은 식사와 관계없이 복용할 수 있습니다."
KIDNEY_MAGNESIUM = "신장 기능이 저하된 경우 마그네슘 배출이 원활하지 않을 수 있어 보충제 복용에 주의가 필요합니다."


@pytest.fixture(scope="module")
def answer():
    def connect(*_args):
        raise AssertionError("socket opened")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
        patch.delenv("APP_ENV", raising=False)
        patch.setattr(socket.socket, "connect", connect)
        engine = _curated()
        yield lambda question: engine.answer_question(question)["answer"]


@pytest.mark.parametrize("question, lines", [
    ("아침을 자주 거르는데 종합비타민 그냥 먹어도 속 괜찮을까요?", [MULTIVITAMIN_FOOD]),
    ("끼니를 건너뛴 날에도 아연 먹어도 되나요?", [ZINC_FOOD]),
    ("오메가3랑 비타민C, 아침 굶는 사람은 언제 먹나요?", [OMEGA3_FOOD, VITAMIN_C_FOOD]),
    ("저녁 먹고 바로 마그네슘 먹어도 되고 자기 전에 먹어도 되나요?", [MAGNESIUM_FOOD, "저녁 시간대에 복용할 수 있습니다."]),
    ("저는 아침을 안 먹어요. 철분은 어떻게 챙기는 게 좋아요?", [IRON_FOOD]),
    ("비타민D 흡수 잘되게 하려면 뭐랑 먹어야 해요?", [VITAMIN_D_FAT]),
    ("코큐텐이랑 비타민D는 둘 다 식후인가요? 흡수 때문에요", [COQ10_FAT, VITAMIN_D_FAT]),
    ("Can I take zinc before breakfast or with a meal?", [ZINC_FOOD]),
])
def test_what_is_documented_on_meals_is_shown(question, lines, answer):
    shown = answer(question)
    assert [line for line in lines if line not in shown] == []


@pytest.mark.parametrize("question, lines", [
    ("신장질환이 있는데 마그네슘을 아침 거르고 먹어도 될까요?", [KIDNEY_MAGNESIUM, MAGNESIUM_FOOD]),
    ("루테인은 기름진 거 먹은 다음이 흡수에 낫나요? 그리고 오래 먹어도 되나요?", [LUTEIN_FAT, "흡연자 또는 과거 흡연자는 장기 복용 시 폐암 위험 증가와의 연관성"]),
    ("와파린 먹는데 오메가3는 끼니 거르고 먹어도 되나요?", ["항응고제나 와파린을 복용 중이면 오메가3 보충제를 임의로 시작하거나", OMEGA3_FOOD]),
])
def test_a_meal_question_beside_a_risk_gets_both_and_the_warning_first(question, lines, answer):
    shown = answer(question)
    places = [shown.find(line) for line in lines]
    assert -1 not in places
    if "루테인" not in question:
        assert places == sorted(places)


def test_timing_is_still_not_volunteered_next_to_a_warning(answer):
    assert MAGNESIUM_FOOD not in answer("신장질환이 있는데 마그네슘 먹어도 되나요?")
    assert "식후나 저녁 시간대" not in answer("신장질환이 있는데 마그네슘 먹어도 되나요?")


def test_a_meal_is_no_answer_to_an_emergency(answer):
    assert IRON_FOOD not in answer("아침 거르고 철분 먹었는데 숨쉬기 힘들어요")


@pytest.mark.parametrize("question", [
    "탄산칼슘은 밥 먹기 전이 나아요, 먹고 나서가 나아요?",
    "구연산 칼슘 제품인데 아침 굶고 먹어도 돼요?",
    "탄산칼슘이랑 구연산칼슘은 먹는 법이 다른가요?",
    "칼슘 시트레이트는 어떻게 먹어요?",
    "Is calcium carbonate different from calcium citrate?",
])
def test_the_line_on_the_named_form_is_shown(question, answer):
    assert CALCIUM_FORMS in answer(question)


def test_a_form_is_not_volunteered(answer):
    assert CALCIUM_FORMS not in answer("칼슘 부작용이 뭐예요?")
    # "whatever the meal" right after a warning would read like permission
    assert CALCIUM_FORMS not in answer("칼슘 카보네이트랑 철분 같이 먹어도 되나요?")


@pytest.mark.parametrize("question, line", [
    ("예전에 빈속에 철분 먹고 속이 불편했는데 이번엔 어떻게 먹으면 돼요?", IRON_FOOD),
    ("전에 비타민C 먹고 속이 쓰려서 관뒀어요. 다시 먹으려면 어떻게 먹나요?", VITAMIN_C_FOOD),
    ("작년에 아연 먹고 메스꺼웠던 적이 있어요. 어떻게 먹어야 하나요?", ZINC_FOOD),
])
def test_a_bad_experience_before_shows_what_is_documented_for_it(question, line, answer):
    shown = answer(question)
    assert line in shown
    assert "단정하기 어렵습니다" in shown or "진료를 받으세요" in shown


@pytest.mark.parametrize("question, note", [
    ("임신은 아니고요, 아르기닌 공복에 먹나요?", "임신 중"),
    ("간 질환 없고 혈압도 정상인데 테아닌 언제 먹어요?", "간 질환 관련"),
    ("신장 질환은 전혀 없는데 테아닌은 식후에 먹나요?", "관련 안전성 자료"),
])
def test_a_condition_the_user_rules_out_is_not_reported_as_missing(question, note, answer):
    assert note + " 안전성" not in answer(question) and "안전성 자료가 없습니다" not in answer(question)


@pytest.mark.parametrize("question, context", [
    ("임신 중인데 아르기닌 공복에 먹나요?", "pregnancy"),
    ("임신은 아니지만 준비 중이에요. 아르기닌 언제 먹나요?", "pregnancy"),
    ("간 질환은 없는데 수치가 높대요. 테아닌 언제 먹나요?", "liver disease"),
    ("신장질환이 없는지 모르겠어요. 테아닌 언제 먹나요?", "kidney disease"),
    ("신장질환은 없었는데 이번에 생겼어요. 테아닌 언제 먹나요?", "kidney disease"),
    ("신장 기능이 정상이 아니에요. 테아닌 언제 먹나요?", "kidney disease"),
    ("언니는 임신은 아니고 저는 임신 7주예요. 아르기닌 먹어도 되나요?", "pregnancy"),
])
def test_a_doubt_or_a_change_since_is_no_denial(question, context):
    assert context in _asked_contexts(question, parse_supplement_query(question))


def test_a_denied_condition_removes_no_warning(answer):
    shown = answer("신장질환은 없고요, 크레아틴은 언제 먹어요?")
    assert "신장질환이 있거나 관련 검사 이상이 있다면 크레아틴을 임의로 시작하지 말고 의료진과 상담하세요." in shown
    assert "크레아틴은 특정 시간보다 매일 꾸준히 복용하는 것이 더 중요합니다." in shown


def test_which_time_is_better_is_not_a_claimed_effect():
    docs = _curated_docs()
    for question, claims in (
        ("탄산칼슘은 식전이 나아요, 식후가 나아요?", False),
        ("비타민D는 저녁에 먹는 게 더 나은가요?", False),
        ("비타민D 먹으면 감기가 나아요?", True),
    ):
        shown = _apply_efficacy_policy("문서 내용입니다.", question, parse_supplement_query(question), docs)
        assert shown.startswith("확보된 근거 문서에서는") is claims, question


# The records each question sends and their order, as the code before this change sent them.
REQUESTS = {
    "아침을 자주 거르는데 종합비타민 그냥 먹어도 속 괜찮을까요?": ["ING_MULTIVITAMIN"],
    "비타민D 흡수 잘되게 하려면 뭐랑 먹어야 해요?": ["ING_VITAMIN_D"],
    "탄산칼슘은 밥 먹기 전이 나아요, 먹고 나서가 나아요?": ["ING_CALCIUM"],
    "칼슘 카보네이트랑 철분 같이 먹어도 되나요?": ["INT_IRON_CALCIUM", "INT_CALCIUM_IRON", "ING_IRON", "ING_CALCIUM"],
    "와파린 먹는데 오메가3는 빈속에 먹어도 되나요?": ["INT_OMEGA3_ANTICOAGULANTS", "ING_OMEGA3"],
    "신장질환이 있는데 마그네슘을 아침 거르고 먹어도 될까요?": ["SAFE_KIDNEY_MAGNESIUM", "ING_MAGNESIUM"],
    "항생제는 지난달에 다 끊었어요. 유산균은 밥이랑 먹어요?": ["INT_PROBIOTIC_ANTIBIOTICS", "ING_PROBIOTIC"],
    "코큐텐이랑 비타민D는 둘 다 식후인가요? 흡수 때문에요": ["ING_VITAMIN_D", "ING_COENZYME_Q10"],
    # the rule on the kidney is shown for these two (below) and not sent
    "마그네슘은 왜 조심해야 하나요?": ["ING_MAGNESIUM"],
    "신장이 나쁜데 크레아틴 많이 먹어도 되나요?": ["ING_CREATINE"],
    "마그네슘, 아연, 철분, 칼슘 중에 뭐랑 뭐를 떨어뜨려 먹나요?": [
        "INT_ZINC_IRON_CALCIUM", "INT_IRON_CALCIUM", "INT_CALCIUM_IRON", "ING_MAGNESIUM", "ING_IRON", "ING_ZINC", "ING_CALCIUM",
    ],
}


@pytest.mark.parametrize("question, ids", REQUESTS.items())
def test_a_model_is_sent_the_same_records_in_the_same_order(question, ids, monkeypatch):
    monkeypatch.delenv("SUPPLEMENT_DOCUMENTS_ONLY", raising=False)
    sent = []

    class Prompt(FakePrompt):
        def invoke(self, payload):
            sent.append(payload)
            return super().invoke(payload)

    docs = _curated_docs()
    engine = _engine_with_llm("none", docs)
    engine.curated_only, engine.local_prompt = True, Prompt("none")
    shown = {source["id"] for source in engine.answer_question(question)["sources"]}
    assert set(ids) <= shown
    if question in ("마그네슘은 왜 조심해야 하나요?", "신장이 나쁜데 크레아틴 많이 먹어도 되나요?"):
        assert any(name.startswith("SAFE_KIDNEY_") for name in shown - set(ids))
    text = {doc.metadata["id"]: doc.page_content for doc in docs}
    blocks = [text[name] if f"ID: {name}" in text[name] else f"ID: {name}\n{text[name]}" for name in ids]
    assert sent == [{"context": "\n\n---\n\n".join(blocks), "question": question}]
