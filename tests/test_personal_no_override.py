"""A part of a shared order that the model already logged for the eater (public `parse_diet_log`, synthetic logs only).

The text rules read "나는 3조각". Looser wording ("내 접시에 7개", "친구가 6개 먹었어" of 10) they leave alone, and then the
model's right number was put back to the order and divided by the people at the table. The LLM is a stub and every food
search is off. What the whole table had is still divided.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import DietParseItem, LLMDietItem, LLMDietLog
from engines.quicklog.diet_personal import confirms_part

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
PAN = (80.0, 240.0, 80.0)
ONE = {  # macros of one unit
    ("교자", "개"): (2.5, 8.0, 3.0),
    ("약과", "개"): (1.2, 26.0, 7.0),
    ("초밥", "개"): (2.0, 6.5, 0.5),
    ("김밥", "줄"): (8.0, 60.0, 9.0),
    ("피자", "판"): PAN,
    ("피자", "조각"): tuple(value * 120.0 / 950.0 for value in PAN),  # food_units weights
    ("떡볶이", "인분"): (10.0, 90.0, 9.0),
}


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *items, typed=True):
        answer = LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **i}) for i in items]) if typed else {"items": list(items)}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _item(name, amount, unit, **extra):
    macros = (round(value * amount, 1) for value in ONE[name, unit])
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros)), **extra}


def _logged(foods, model):
    """What `model` logs of (name, order, part) foods: the order, the part, the part next to the order, or the part twice."""
    items = [_item(name, *(order if model in ("order", "reported") else part)) for name, order, part in foods]
    if model in ("reported", "part-twice"):
        items = [{**item, "consumed_amount": part[0], "consumed_unit": part[1]} for item, (_name, _order, part) in zip(items, foods)]
    return items


def _assert_eaten(out, *expected):
    assert [(i["food_name"], pytest.approx(i["amount"], abs=0.001), i["unit"]) for i in out] == list(expected)
    for item, (name, amount, unit) in zip(out, expected):
        for key, value in zip(MACRO_KEYS, ONE[name, unit]):
            assert item[key] == pytest.approx(value * amount, abs=0.2), (name, key)


def _cases(cases):
    return pytest.mark.parametrize("text, foods", [(text, foods) for text, *foods in cases.values()], ids=list(cases))


KNOWS_THE_PART = pytest.mark.parametrize("model, typed", [("part", True), ("part", False), ("part-twice", True), ("reported", True)],
                                         ids=["part", "part-legacy", "part-twice", "reported"])
ANY_MODEL = pytest.mark.parametrize("model, typed", [("order", True), ("order", False), ("part", True), ("part", False),
                                                     ("part-twice", True), ("reported", True)],
                                    ids=["order", "order-legacy", "part", "part-legacy", "part-twice", "reported"])

LOOSELY_MINE = {
    "on-my-plate": ("둘이서 초밥 18개 시켜서 내 접시에 7개 담아 먹었어", ("초밥", (18, "개"), (7, "개"))),
    "in-front-of-me": ("넷이서 약과 20개를 나눠서 내 앞에 놓인 7개를 먹었어", ("약과", (20, "개"), (7, "개"))),
    "came-to-me": ("친구랑 교자 12개 나눠 먹었는데 나한테 온 건 5개였어", ("교자", (12, "개"), (5, "개"))),
    "slices-of-pans": ("친구 셋이랑 피자 2판 시켰는데 내 접시엔 3조각 올라왔어", ("피자", (2, "판"), (3, "조각"))),
    "nobody-counted": ("교자 15개 시켰는데 내 앞에 온 건 4개였어", ("교자", (15, "개"), (4, "개"))),
    "only": ("셋이서 교자 20개 주문했는데 실제로 내가 집어먹은 건 5개뿐이야", ("교자", (20, "개"), (5, "개"))),
    "what-was-left-for-me": ("둘이서 교자 12개 시켰는데 내가 늦어서 남은 4개만 먹었어", ("교자", (12, "개"), (4, "개"))),
    "ate-most": ("셋이서 약과 12개 나눠 먹었는데 내가 제일 많이 먹어서 6개 먹었어", ("약과", (12, "개"), (6, "개"))),
    "a-bit-more": ("친구랑 교자 12개 나눠 먹었는데 내가 좀 더 먹어서 7개 먹었어", ("교자", (12, "개"), (7, "개"))),
    "more-than-somebody": ("형이랑 피자 1판 나눠 먹었는데 내가 형보다 많이 먹어서 5조각 먹었어", ("피자", (1, "판"), (5, "조각"))),
    "about-half": ("셋이서 약과 12개 나눠 먹었는데 내가 절반 가까이 먹었어", ("약과", (12, "개"), (6, "개"))),
    "a-third-was-mine": ("오빠랑 교자 15개 나눠 먹었는데 3분의 1은 내가 먹었어", ("교자", (15, "개"), (5, "개"))),
    "a-half-each-said-in-turn": ("둘이서 피자 1판 시켜서 반은 내가, 반은 친구가 먹었어", ("피자", (1, "판"), (0.5, "판"))),
    "a-serving-and-a-half": ("셋이서 떡볶이 3인분 나눠 먹었는데 내 그릇에 1.5인분은 담은 것 같아", ("떡볶이", (3, "인분"), (1.5, "인분"))),
    "next-to-a-shared-dish": ("셋이서 교자 12개랑 떡볶이 3인분 나눠 먹었는데 교자는 내 접시에 5개 왔어",
                              ("교자", (12, "개"), (5, "개")), ("떡볶이", (3, "인분"), (1, "인분"))),
    "after-a-shared-dish": ("둘이서 떡볶이 2인분이랑 초밥 14개 나눠 먹었는데 초밥은 내 앞에 9개 놓고 먹었어",
                            ("떡볶이", (2, "인분"), (1, "인분")), ("초밥", (14, "개"), (9, "개"))),
    "two-dishes": ("셋이서 교자 15개랑 초밥 15개 시켰는데 내 접시에 교자 6개 초밥 7개 담았어",
                   ("교자", (15, "개"), (6, "개")), ("초밥", (15, "개"), (7, "개"))),
}
LEFT_BY_THE_OTHERS = {
    "friend-had-the-rest": ("둘이서 교자 10개 먹었는데 친구가 6개 먹었어", ("교자", (10, "개"), (4, "개"))),
    "polite-verb": ("엄마랑 약과 10개 나눠 먹었는데 엄마는 3개만 드셨어", ("약과", (10, "개"), (7, "개"))),
    "eater-named-with-the-order": ("나는 동생이랑 교자 14개 나눠 먹었는데 동생이 9개 먹었어", ("교자", (14, "개"), (5, "개"))),
    "two-others": ("셋이서 교자 14개 시켜서 동생이 6개, 언니가 5개 먹었어", ("교자", (14, "개"), (3, "개"))),
    "and-a-leftover": ("둘이서 약과 12개 시켜서 동생이 5개 먹고 2개 남겼어", ("약과", (12, "개"), (5, "개"))),
    "given-away-first": ("둘이서 교자 15개 시켜서 9개는 친구 주고 6개만 먹었어", ("교자", (15, "개"), (6, "개"))),
    "given-to-two": ("셋이서 약과 16개 샀는데 3개는 언니 주고 7개는 동생 주고 6개 먹었어", ("약과", (16, "개"), (6, "개"))),
    "given-away-the-rest": ("교자 10개 사서 6개는 엄마한테 드리고 나머지 먹었어", ("교자", (10, "개"), (4, "개"))),
    "rolls": ("둘이서 김밥 4줄 포장해서 친구가 3줄 먹었어", ("김밥", (4, "줄"), (1, "줄"))),
}
MY_SHARE = {
    "my-side": ("언니랑 약과 10개 나눠 먹었는데 내 쪽은 6개였어", ("약과", (10, "개"), (6, "개"))),
    "my-share-polite": ("둘이서 약과 11개 사서 나눠 먹었는데 제 몫이 6개였어요", ("약과", (11, "개"), (6, "개"))),
    "fell-to-me": ("둘이서 피자 1판 시켜서 친구는 5조각 먹었고 3조각이 내 차지였어", ("피자", (1, "판"), (3, "조각"))),
    "a-quarter": ("셋이서 피자 1판 나눠 먹었는데 내 몫은 1/4이었어", ("피자", (1, "판"), (0.25, "판"))),
    "a-half": ("셋이서 피자 1판 나눠 먹었는데 내 몫은 절반이었어", ("피자", (1, "판"), (0.5, "판"))),
    "close-to": ("둘이서 교자 12개 시켜서 나는 7개 가까이 먹었어", ("교자", (12, "개"), (7, "개"))),  # 가까이 is nobody's name
}


@KNOWS_THE_PART
@_cases({**LOOSELY_MINE, **LEFT_BY_THE_OTHERS})
def test_a_part_the_text_confirms_is_neither_put_back_nor_divided(parse, text, foods, model, typed):
    _assert_eaten(parse(text, *_logged(foods, model), typed=typed), *((name, *part) for name, _order, part in foods))


@ANY_MODEL
@_cases(MY_SHARE)
def test_a_count_called_my_share_is_the_eaters_for_every_model(parse, text, foods, model, typed):
    _assert_eaten(parse(text, *_logged(foods, model), typed=typed), *((name, *part) for name, _order, part in foods))


def test_a_part_without_a_counted_order_is_not_halved(parse):
    _assert_eaten(parse("둘이서 피자 먹었는데 내 접시에 3조각 왔어", _item("피자", 3, "조각")), ("피자", 3, "조각"))


# ---------- the count of the table, or of something else than eating, confirms nothing ----------

@pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])
@pytest.mark.parametrize("text, logged, equal_share", [
    ("셋이서 교자 20개 나눠서 15개 먹고 5개 남겼어", 15, 20 / 3),
    ("내가 사 온 교자 20개 중에 셋이서 15개 먹었어", 15, 20 / 3),
    ("교자 20개 시켰는데 내 생일이라 셋이서 같이 15개 먹었어", 15, 20 / 3),
    ("교자 20개를 내가 구웠는데 15개 먹었어 셋이서", 15, 20 / 3),
    ("셋이서 교자 20개 나눠 15개 먹었는데 내가 계산했어", 15, 20 / 3),
    ("셋이서 교자 20개 시켰는데 내 생각엔 15개 먹은 듯", 15, 20 / 3),
    ("셋이서 교자 20개 시켰는데 나는 지호랑 15개 먹었어", 15, 20 / 3),
    ("둘이서 교자 먹었는데 내가 만든 10개였어", 10, 5),
    ("셋이서 교자 15개 시켰는데 동생이 6개 먹었어", 9, 5),  # what is left is for two
    ("둘이서 교자 12개 먹었는데 친구가 4개 남겼어", 8, 6),  # what somebody left, they did not eat
    ("셋이서 교자 12개 먹었는데 내 앞에 있던 5개는 동생이 먹었어", 5, 4),
    ("셋이서 교자 15개 나눠 먹었는데 내가 계산했어", 15, 5),
], ids=["left", "bought", "birthday", "grilled", "paid", "guess", "with-a-friend", "made", "for-two", "somebody-left",
        "taken-by-somebody", "order"])
def test_a_count_that_is_not_said_to_be_the_eaters_is_still_shared(parse, text, logged, equal_share, typed):
    out = parse(text, _item("교자", logged, "개"), typed=typed)
    assert len(out) == 1 and out[0]["amount"] <= equal_share + 0.001


@pytest.mark.parametrize("text, order", [
    ("둘이서 떡볶이 나눠 먹고 나는 김말이 1인분 먹었어", 1), ("둘이서 떡볶이 2인분 나눠 먹고 나는 김말이 2인분 먹었어", 2),
], ids=["no-count", "same-count"])
def test_the_eaters_count_of_an_unlogged_food_does_not_keep_a_shared_dish_whole(parse, text, order):
    out = parse(text, _item("떡볶이", order, "인분"))
    assert out[0]["amount"] == pytest.approx(order / 2)


@KNOWS_THE_PART
def test_the_same_food_at_another_meal_is_no_part_of_the_first_order(parse, model, typed):
    foods = [("교자", (8, "개"), (4, "개")), ("교자", (4, "개"), (4, "개"))]
    out = parse("점심에 둘이서 교자 8개 먹고 저녁에 내가 만든 교자 4개 먹었어", *_logged(foods, model), typed=typed)
    _assert_eaten(out, ("교자", 4, "개"), ("교자", 4, "개"))


def test_checking_a_long_log_stays_quick():
    text = "친구랑 교자 12개 나눠 먹었는데 내가 제일 많이 먹어서 7개 먹었어. " * 60
    view = diet_parser._TextView([DietParseItem(food_name="교자", amount=5, unit="개")], text)
    confirms_part(view, [], 0, 5, "개")  # the patterns are built once
    began = time.perf_counter()
    assert not confirms_part(view, [], 0, 5, "개")
    assert time.perf_counter() - began < 1.0
