"""Before or after eating something, asked without the word 식사 ("뭐 먹기 전에", "간식 먹고 나서", "뭘 좀 먹어 놓고").

The documented line on meals is shown next to the warning the same question calls for, and never in its place. Before or
after the supplement itself, or which supplement to take, is no question about food.

Tracked KB, no network. Each wording here was written for this file.
"""
from __future__ import annotations

import re
import socket

import pytest

from engines.supplement import response_composer
from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import _apply_efficacy_policy, _split_answer_sentences, asks_about_meals
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_llm_first_policy import FakePrompt, _engine_with_llm
from tests.test_supplement_screening import _curated_docs

BIOTIN_MEAL = "비오틴은 제품 지침에 따라 복용하며 식사 여부와 관계없이 복용할 수 있습니다."
BIOTIN_LAB = "혈액검사, 특히 갑상선 검사나 심장 관련 검사를 앞두고 있다면"
FOLATE_MEAL = "엽산은 제품 지침에 따라 하루 중 일정한 시간에 복용하며 식사 여부와 관계없이 복용할 수 있습니다."
FOLATE_PREGNANCY = "임신을 계획 중이라면 임신 전부터 엽산 섭취를 시작하는 것이 일반적으로 권장되므로"
MULTIVITAMIN_MEAL = "속 불편을 줄이기 위해 식후 복용을 고려할 수 있습니다."
MULTIVITAMIN_PREGNANCY = "임신 중 종합비타민은 임산부용 제품인지"
VITAMIN_D_MEAL = "비타민D는 지용성이라 지방이 포함된 식사 후 복용하면 흡수에 유리할 수 있습니다."
VITAMIN_D_PREGNANCY = "임신 또는 수유 중이거나 고용량 복용을 고려한다면"
MAGNESIUM_MEAL = "속이 불편하면 공복보다 식후 복용을 고려할 수 있습니다."
MAGNESIUM_KIDNEY = "마그네슘 보충제를 임의로 시작하지 말고 의료진과 상담하세요."
CREATINE_MEAL = "운동 전이나 운동 후 중 편한 시간에 식사와 함께 복용할 수 있습니다."
CREATINE_KIDNEY = "크레아틴을 임의로 시작하지 말고 의료진과 상담하세요."
OMEGA3_MEAL = "지방이 있는 식사와 함께 복용하면 비린 트림이나 위장 불편을 줄이는 데 도움이 될 수 있습니다."
OMEGA3_ANTICOAGULANT = "항응고제나 와파린을 복용 중이면 오메가3 보충제를 임의로 시작하거나"
LUTEIN_MEAL = "루테인은 지용성 성분이라 지방이 포함된 식사와 함께 또는 식후에 복용하면 흡수에 유리할 수 있습니다."
LUTEIN_SMOKING = "흡연자 또는 과거 흡연자는 루테인 보충제 복용 전 의사 또는 약사와 상담하세요."


@pytest.fixture(scope="module")
def ask():
    def connect(*_args):
        raise AssertionError("socket opened")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
        patch.delenv("APP_ENV", raising=False)
        patch.setattr(socket.socket, "connect", connect)
        yield _curated().answer_question


# (question, the documented warning, the documented line on meals)
BESIDE_A_RISK = [
    ("비오틴은 뭐 먹기 전에 먹어요, 먹은 후에 먹어요? 다음 주에 피검사가 있는데 계속 먹어도 되나요?", BIOTIN_LAB, BIOTIN_MEAL),
    ("모레 갑상선 검사를 받아요. 비오틴은 뭘 좀 먹어 놓고 먹어야 하나요?", BIOTIN_LAB, BIOTIN_MEAL),
    ("혈액검사 앞두고 비오틴 챙기는데요. 뭔가 먹어야 하는 건가요?", BIOTIN_LAB, BIOTIN_MEAL),
    ("임신 12주예요. 엽산은 뭔가 먹은 후에 챙기나요? 용량도 걱정돼요.", FOLATE_PREGNANCY, FOLATE_MEAL),
    ("임신 준비 중이에요. 엽산 먹기 전에 뭘 먹어야 하나요?", FOLATE_PREGNANCY, FOLATE_MEAL),
    ("임신 중이에요. 종합비타민은 간식이라도 먹어 두고 먹나요? 비타민A도 걱정돼요.", MULTIVITAMIN_PREGNANCY, MULTIVITAMIN_MEAL),
    ("임신 중에 비타민D는 음식 먹은 뒤가 맞나요, 음식 먹기 30분 전이 맞나요? 양이 많아도 되는지도 알려 주세요.",
     VITAMIN_D_PREGNANCY, VITAMIN_D_MEAL),
    ("신장질환이 있어요. 마그네슘은 음식을 먼저 먹고 나서 챙기나요? 계속 먹어도 괜찮은지도 궁금해요.", MAGNESIUM_KIDNEY, MAGNESIUM_MEAL),
    ("투석 중인데 마그네슘 챙기려면 밥을 꼭 먹어야 해요?", MAGNESIUM_KIDNEY, MAGNESIUM_MEAL),
    ("신장질환이 있는데 크레아틴은 뭐라도 먹어 둬야 하나요?", CREATINE_KIDNEY, CREATINE_MEAL),
    ("와파린 먹어요. 오메가3는 무엇을 먹은 다음에 챙기나요? 같이 먹어도 되는지도요.", OMEGA3_ANTICOAGULANT, OMEGA3_MEAL),
    ("어머니가 와파린을 드세요. 오메가3는 뭐 드시고 나서 드셔야 하나요?", OMEGA3_ANTICOAGULANT, OMEGA3_MEAL),
    ("담배를 피워요. 루테인은 뭐 먹고 먹는 거예요?", LUTEIN_SMOKING, LUTEIN_MEAL),
]


@pytest.mark.parametrize("question, warning, meal", BESIDE_A_RISK)
def test_the_line_on_meals_is_shown_after_the_warning(question, warning, meal, ask):
    shown = ask(question)["answer"]
    assert warning in shown and meal in shown
    assert shown.index(warning) < shown.index(meal)


@pytest.mark.parametrize("question, _warning, meal", BESIDE_A_RISK)
def test_only_documented_timing_is_added(question, _warning, meal, ask, monkeypatch):
    """The same question with the cue unread is the answer as it was: nothing of it is lost, its caution and sources stay."""
    def sentences(result):
        # the name opens the first line of a profile, whichever that is
        return [re.sub(r"^[^:.]{1,20}: ", "", sentence) for sentence in _split_answer_sentences(result["answer"])]

    after = ask(question)
    monkeypatch.setattr(response_composer, "asks_about_meals", lambda _question: False)
    before = ask(question)
    assert meal not in before["answer"]
    assert [s for s in sentences(after) if s in sentences(before)] == sentences(before)
    timing = " ".join(line for doc in _curated_docs() for line in response_composer._list_items(doc.page_content, "Timing"))
    assert [s for s in sentences(after) if s not in sentences(before) and s not in timing] == []
    assert after.get("caution") == before.get("caution") and after["sources"] == before["sources"]
    assert re.search(r"(?:의사|약사|의료진)[^.]*상담", f"{after['answer']} {after.get('caution')}")


@pytest.mark.parametrize("order", [
    "먹기 전에", "먹은 후에", "먹은 뒤에", "먹은 다음에", "먹고 나서", "먹고나서", "먹고 난 뒤에",
    "먹어 놓고", "먹어놓고", "먹어 두고", "먹어 둔 다음에",
])
@pytest.mark.parametrize("food", ["뭐", "뭘", "뭔가", "무엇을", "음식을", "간식", "밥을"])
def test_before_or_after_something_to_eat_is_about_meals(food, order):
    assert asks_about_meals(f"아연은 {food} {order} 챙기나요?")


@pytest.mark.parametrize("question", [
    "아연은 뭔가 먹어야 하나요?", "아연은 뭐 좀 먹어야 돼요?", "아연은 뭘 좀 먹어 놔야 하나요?", "아연은 음식을 먹어 두는 게 좋아요?",
    "아연은 간식이라도 먹어야 할까요?", "아연은 밥 먹어야 되나요?", "아연 먹기 전에 뭐 먹어 둬야 하나요?", "간식 먹어 뒀는데 아연 챙겨도 돼요?",
    "아연은 뭐 하나 먹고서 먹나요?", "아연은 뭐든 먹은 이후에 챙기나요?", "아연은 음식 먹기 바로 전에 챙기나요?", "아연은 뭐 먹고 30분 뒤에 챙기나요?",
])
def test_other_ways_to_say_so_are_about_meals(question):
    assert asks_about_meals(question)


@pytest.mark.parametrize("question, meal", [
    # before or after the supplement or a medicine
    ("비오틴 먹기 전에 피검사를 받나요, 먹은 후에 받나요?", BIOTIN_MEAL),
    ("비오틴을 먹고 나서 혈액검사 받아도 되나요?", BIOTIN_MEAL),
    ("혈액검사 때문에 그러는데 비오틴 먹어 놓고 말 안 해도 되나요?", BIOTIN_MEAL),
    ("임신 중인데 엽산 먹어 두면 되나요, 계속 먹어야 하나요?", FOLATE_MEAL),
    ("신장질환이 있는데 감기약 먹은 후에 마그네슘 먹어도 되나요?", MAGNESIUM_MEAL),
    # which supplement to take, or which one first
    ("혈액검사 전에 뭘 먹어야 하나요? 비오틴 챙기고 있어요.", BIOTIN_MEAL),
    ("임신 전에 뭘 먹어 둬야 하나요? 엽산이요.", FOLATE_MEAL),
    ("임신 중이라 뭔가 먹어야 할 영양제로 엽산을 들었는데 맞나요?", FOLATE_MEAL),
    ("신장질환이 있는데 마그네슘이랑 아연 중에 뭘 먼저 먹고 나서 뭘 먹나요?", MAGNESIUM_MEAL),
    ("신장질환이 있는데 뭐 먹고 있는지 말해야 하나요? 마그네슘 먹어요.", MAGNESIUM_MEAL),
    # food as a source, not as an order
    ("임신 중인데 엽산은 음식으로 먹어야 하나요?", FOLATE_MEAL),
    ("신장질환이 있는데 크레아틴은 간식으로 먹어야 하나요?", CREATINE_MEAL),
])
def test_the_supplement_itself_is_not_food(question, meal, ask):
    assert not asks_about_meals(question)
    assert meal not in ask(question)["answer"]


@pytest.mark.parametrize("question", [
    "영양제 먹은 후 바로 커피 마셔도 되나요?", "비오틴 먹고 나서 뭐가 달라지나요?", "비오틴 말고 뭐 먹어야 하나요?",
    "비오틴은 뭘 먹어야 하나요?",  # which product
    "비오틴이랑 엽산 중에 뭘 먹고 뭘 먹나요?", "운동하기 전에 뭐 먹어야 하나요? 비오틴 있어요.", "비오틴 많은 음식 먹어야 하나요?",
    "뭘 잘못 먹은 후 두드러기가 났는데 비오틴 때문인가요?", "음식 알레르기가 있는데 비오틴 먹기 전에 확인하나요?",
    "비오틴 먹기 전에 뭘 조심해야 하나요, 먹은 후에는요?",
])
def test_a_food_word_elsewhere_or_a_choice_is_no_question_about_meals(question):
    assert not asks_about_meals(question)


def test_food_is_no_answer_to_an_emergency(ask):
    shown = ask("뭐 먹기 전에 비오틴 먹었는데 숨쉬기 힘들어요")["answer"]
    assert "119" in shown and BIOTIN_MEAL not in shown


@pytest.mark.parametrize("question", [
    "아연은 간식 먹기 전이 나아요, 먹은 후가 나아요?",
    "아연은 뭔가 먹어 놓고 먹는 게 나아요?",
    "아연은 뭐 좀 먹어 두는 게 나아요?",
])
def test_which_order_is_better_is_not_a_claimed_effect(question):
    assert _apply_efficacy_policy("문서 내용입니다.", question, parse_supplement_query(question), _curated_docs()) == "문서 내용입니다."


# The records each question sends and their order, as the code before this change sent them.
@pytest.mark.parametrize("question, ids", [
    (BESIDE_A_RISK[0][0], ["SAFE_BIOTIN_LAB_TEST", "ING_BIOTIN"]),
    (BESIDE_A_RISK[3][0], ["SAFE_PREGNANCY_FOLATE", "ING_FOLATE"]),
    (BESIDE_A_RISK[7][0], ["SAFE_KIDNEY_MAGNESIUM", "ING_MAGNESIUM"]),
    (BESIDE_A_RISK[10][0], ["INT_OMEGA3_ANTICOAGULANTS", "ING_OMEGA3"]),
    ("아연은 뭔가 먹어 놓고 먹나요?", ["ING_ZINC"]),
])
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
    engine.answer_question(question)
    text = {doc.metadata["id"]: doc.page_content for doc in docs}
    blocks = [text[name] if f"ID: {name}" in text[name] else f"ID: {name}\n{text[name]}" for name in ids]
    assert sent == [{"context": "\n\n---\n\n".join(blocks), "question": question}]
