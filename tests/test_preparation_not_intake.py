"""A count the user cooked or served is not the count they ate (public `parse_diet_log`, synthetic logs only).

"둘이서 교자 10개 먹었는데 내가 6개 구웠어" tells who stood at the stove. "내가 6개 구워 먹었어" does tell what was eaten, and
"내가 6개 구워서 4개 먹었어" tells both. The LLM is a stub and every food search is off.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {  # macros of one unit
    ("교자", "개"): (2.5, 8.0, 3.0),
    ("초밥", "개"): (2.0, 6.5, 0.5),
    ("김밥", "줄"): (8.0, 60.0, 9.0),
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


def _gyoza(model, order, part):
    """What `model` logs: the order, the part, the part twice, or the part next to the order."""
    logged = order if model in ("order", "reported") else part
    said = {"consumed_amount": part, "consumed_unit": "개"} if model in ("part-twice", "reported") else {}
    return _item("교자", logged, "개", **said)


def _assert_eaten(out, *expected):
    assert [(i["food_name"], pytest.approx(i["amount"], abs=0.001), i["unit"]) for i in out] == list(expected)
    for item, (name, amount, unit) in zip(out, expected):
        for key, value in zip(MACRO_KEYS, ONE[name, unit]):
            assert item[key] == pytest.approx(value * amount, abs=0.2), (name, key)


ANY_MODEL = pytest.mark.parametrize(
    "model, typed", [("order", True), ("order", False), ("part", True), ("part", False), ("part-twice", True), ("reported", True)],
    ids=["order", "order-legacy", "part", "part-legacy", "part-twice", "reported"])
BOTH_SCHEMAS = pytest.mark.parametrize("typed", [True, False], ids=["typed", "legacy"])


# ---------- cooked or served, and nothing more ----------

@ANY_MODEL
@pytest.mark.parametrize("cooked", [
    "6개 구웠어", "6개를 구웠어요", "6개 구웠음", "6개 구움", "6개 직접 구웠어", "6개 다 구웠어", "6개 노릇하게 구웠어", "6개 프라이팬에 구웠어",
    "6개 구워줬어", "6개 구워 놨어", "6개 굽기만 했어", "6개 튀겼어", "6개 쪘어", "6개 삶았어", "6개 볶았어", "6개 끓였어", "6개 데웠어", "6개 부쳤어",
    "6개 만들었어", "6개 빚었어", "6개 요리했어", "6개 준비했어", "6개 차렸어", "6개 썰었어", "6개 에어프라이어에 돌렸어",
    "교자 6개 구웠어", "교자 6개를 만들었어",
])
def test_a_cooked_count_is_not_the_eaters_share(parse, cooked, model, typed):
    out = parse(f"둘이서 교자 10개 먹었는데 내가 {cooked}", _gyoza(model, 10, 6), typed=typed)
    _assert_eaten(out, ("교자", 5, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text", [
    "내가 교자 6개 굽고 둘이서 교자 10개 먹었어",
    "둘이서 교자 10개 먹었는데 6개는 내가 구웠어",
    "둘이서 교자 10개 먹었는데 내가 구운 건 6개야",
    "둘이서 교자 10개 먹었는데 내가 구운 거 6개야",
    "둘이서 교자 10개 먹었는데 내가 6개 구운 거야",
    "둘이서 교자 10개 먹었는데 내가 6개 구워서 같이 먹었어",
    "둘이서 교자 10개 먹었는데 내가 6개 구워서 친구가 먹었어",
    "둘이서 교자 10개 먹었는데 내가 6개 구워서 지호가 먹었어",
    "둘이서 저녁 먹었어 내가 교자 10개 구웠어",
    "교자 10개 혼자 구워서 둘이서 먹었어",
    "내가 교자 10개 구워서 둘이서 먹었어",
    "둘이서 내가 구운 교자 10개 먹었어",
], ids=["cooked-first", "count-as-topic", "what-i-grilled", "the-six-i-grilled", "six-that-i-grilled", "ate-together",
        "friend-ate-them", "jiho-ate-them", "only-in-the-cooking-clause",
        "cooked-alone", "cooked-by-me", "the-ones-i-grilled"])
def test_the_cook_shares_the_dish_like_everybody_else(parse, text, typed):
    _assert_eaten(parse(text, _item("교자", 10, "개"), typed=typed), ("교자", 5, "개"))


@BOTH_SCHEMAS
def test_a_list_of_cooked_dishes_is_no_list_of_eaten_ones(parse, typed):
    out = parse("둘이서 교자 10개랑 초밥 8개 먹었는데 내가 교자 6개랑 초밥 5개 만들었어",
                _item("교자", 10, "개"), _item("초밥", 8, "개"), typed=typed)
    _assert_eaten(out, ("교자", 5, "개"), ("초밥", 4, "개"))


@BOTH_SCHEMAS
def test_a_cooked_count_the_model_lists_as_a_second_portion_is_dropped(parse, typed):
    text = "둘이서 교자 10개 먹었는데 내가 교자 6개 구웠어"
    _assert_eaten(parse(text, _item("교자", 10, "개"), _item("교자", 6, "개"), typed=typed), ("교자", 5, "개"))


# ---------- cooked, and eaten ----------

@ANY_MODEL
@pytest.mark.parametrize("eaten", [
    "구워 먹었어", "구워먹었어", "구워서 먹었어", "구워서 다 먹었어", "구워서 맛있게 먹었어", "구워서 혼자 먹었어", "직접 구워서 먹었어", "구웠는데 다 먹었어",
    "구워서 남김없이 먹었어", "구워서 깨끗이 먹었어", "구운 거 먹었어", "튀겨 먹었어", "삶아 먹었어", "데워서 먹었어", "만들어 먹었어", "에어프라이어에 돌려서 먹었어", "먹었어", "먹고 설거지했어",
])
def test_a_count_cooked_and_eaten_is_still_the_eaters(parse, eaten, model, typed):
    out = parse(f"둘이서 교자 10개 시켜서 내가 6개 {eaten}", _gyoza(model, 10, 6), typed=typed)
    _assert_eaten(out, ("교자", 6, "개"))


@ANY_MODEL
@pytest.mark.parametrize("said", [
    "내가 6개 구워서 4개 먹었어", "내가 6개 구웠고 4개 먹었어", "내가 6개 굽고 4개 먹었어", "내가 6개 구웠는데 4개만 먹었어", "내가 6개 구워 놓고 4개 먹었어",
    "내가 6개 구웠어 나는 4개 먹었어", "내가 6개 구웠어. 나는 4개 먹었어", "내가 6개 구웠어. 4개 먹었어", "내가 6개는 굽고 4개는 먹었어",
    "6개는 내가 굽고 4개 먹었어", "나는 4개 먹고 6개 구웠어", "내가 6개 차려서 나는 4개 먹었어", "내가 교자 6개 구워서 교자 4개 먹었어",
    "내가 교자 6개 구워서 4개 먹었어", "내가 6개 굽기만 하고 4개 먹었어", "내가 6개 구운 다음 4개 먹었어",
])
def test_the_eaten_count_wins_over_the_cooked_one(parse, said, model, typed):
    _assert_eaten(parse(f"둘이서 교자 10개 먹었는데 {said}", _gyoza(model, 10, 4), typed=typed), ("교자", 4, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text, logged, eaten", [
    ("교자 6개 구워서 4개 먹었어", 6, 4),
    ("교자 6개 구웠어. 4개 먹었어", 6, 4),
    ("교자 6개 구웠고 4개만 먹었어", 6, 4),
    ("내가 교자 6개 구웠어 나는 4개 먹었어", 6, 4),
    ("내가 교자 6개 구웠어 나는 교자 4개 먹었어", 6, 4),
    ("교자 6개 구워 먹었어", 6, 6),
    ("교자 6개 구웠어", 6, 6),                       # nothing else is said: the log stays
    ("교자 6개 구워서 먹고 4개 더 먹었어", 10, 10),
], ids=["grilled-and-had", "two-sentences", "and-only", "then-i", "then-i-named-again", "grilled-to-eat", "only-grilled", "and-more"])
def test_nobody_else_at_the_table(parse, text, logged, eaten, typed):
    _assert_eaten(parse(text, _item("교자", logged, "개"), typed=typed), ("교자", eaten, "개"))


# ---------- corrections, other people, other meals ----------

@BOTH_SCHEMAS
@pytest.mark.parametrize("text, eaten", [
    ("둘이서 교자 10개 먹었는데 내가 6개 먹었어 아니 4개", 4),                # the eaten count is corrected
    ("둘이서 교자 10개 먹었는데 내가 6개 구웠어 아니 7개 구웠어", 5),          # the cooked count is corrected
    ("둘이서 교자 10개 먹었는데 내가 6개 구웠어 아니 나는 4개 먹었어", 4),
], ids=["eaten", "cooked", "cooked-to-eaten"])
def test_a_correction_is_read_for_what_it_corrects(parse, text, eaten, typed):
    _assert_eaten(parse(text, _item("교자", 10, "개"), typed=typed), ("교자", eaten, "개"))


@BOTH_SCHEMAS
@pytest.mark.parametrize("text, eaten", [
    ("둘이서 교자 10개 시켜서 친구가 6개 굽고 나는 4개 먹었어", 4),
    ("둘이서 교자 10개 시켜서 나는 친구가 구워준 6개 먹었어", 6),
    ("셋이서 교자 5개씩 구워 먹었어", 5),
], ids=["friend-grilled", "grilled-for-me", "each"])
def test_who_cooked_does_not_change_who_ate(parse, text, eaten, typed):
    _assert_eaten(parse(text, _item("교자", 10 if "10개" in text else 15, "개"), typed=typed), ("교자", eaten, "개"))


@BOTH_SCHEMAS
def test_a_dish_cooked_at_another_meal_is_not_shared_with_lunch(parse, typed):
    out = parse("점심에 둘이서 교자 8개 먹고 저녁에 내가 김밥 2줄 만들었어",
                _item("교자", 8, "개"), _item("김밥", 2, "줄"), typed=typed)
    _assert_eaten(out, ("교자", 4, "개"), ("김밥", 2, "줄"))


def test_without_a_model_the_cooked_count_is_no_share_either(parse, monkeypatch):
    def down(*_args, **_kwargs):
        raise RuntimeError("no model")

    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", lambda _exc: "")
    monkeypatch.setattr(diet_parser, "get_llm", down)
    for text, eaten in (("둘이서 교자 10개 먹었는데 내가 6개 구웠어", 5), ("둘이서 교자 10개 먹었는데 내가 교자 6개 구웠어", 5),
                        ("둘이서 교자 10개 먹었는데 내가 6개 구워서 4개 먹었어", 4)):
        items = json.loads(diet_parser.parse_diet_log(text))["items"]
        assert [(item["food_name"], item["amount"]) for item in items] == [("교자", eaten)], text  # and no food called "구웠어"


@pytest.mark.parametrize("text, foods", [
    ("닭가슴살 1kg 구워서 운동하고 먹었어", [("닭가슴살", 1, "kg")]),  # the verb keeps the weight from being a lifted one
    ("계란 2개 삶아서 김밥 1줄이랑 먹었어", [("계란", 2, "개"), ("김밥", 1, "줄")]),
    ("구워먹는치즈 2개 먹었어", [("구워먹는치즈", 2, "개")]),
], ids=["weight-and-workout", "two-foods", "verb-in-a-name"])
def test_the_regex_parse_reads_no_cooking_verb_as_a_food(text, foods):
    items = diet_parser._deterministic_diet_parse(text).items
    assert [(item.food_name, item.amount, item.unit) for item in items] == foods


def test_a_long_log_stays_quick(parse):
    text = "둘이서 교자 10개 먹었는데 내가 교자 6개 구워서 4개 먹었어. " * 40
    parse("둘이서 교자 10개 먹었어", _item("교자", 10, "개"))  # the patterns are built once
    began = time.perf_counter()
    parse(text, _item("교자", 10, "개"))
    assert time.perf_counter() - began < 5.0
