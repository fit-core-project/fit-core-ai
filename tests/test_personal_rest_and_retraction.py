"""The eater's part when a log tells it in another order: what somebody else took first, an amount called a mistake, a drink
after the sharing is over, and a leftover next to another food (public `parse_diet_log` only).

The LLM is a stub and every food search is off, so each amount comes from the rules behind it. The sentences are made up.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser, diet_personal

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")


@pytest.fixture
def parse(monkeypatch):
    def reraise(exc):
        raise exc  # an error must not look like the fallback's answer

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *foods):
        items = [{"food_name": name, "amount": amount, "unit": unit, "meal_type": None, "time_of_day": None,
                  "protein_g": 20.0, "carbs_g": 40.0, "fat_g": 10.0} for name, amount, unit in foods]

        class Stub:
            def with_structured_output(self, *_args, **_kwargs):
                return self

            def invoke(self, *_args, **_kwargs):
                return {"items": items}

        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: Stub())
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


@pytest.fixture
def parse_without_llm(parse, monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", str)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _portions(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


def _share(parse, item, food):
    """The part of `food`, as it is logged alone, whose nutrition `item` has."""
    alone, = parse(f"{food[0]} {food[1]}{food[2]} 먹었어", food)
    key = max(MACRO_KEYS, key=lambda name: alone[name])
    return item[key] / alone[key]


# ---------- somebody else took a measured part first, the rest is the eater's ----------

TOOK_FIRST = [
    "동생이 불고기 600g 중에 200g 먹고 나머지는 내가 다 먹었어",
    "동생은 불고기 600g 중 200g을 먹었고 나머지는 내가 전부 먹었어",
    "동생이 불고기 600g 중에 200g 먼저 먹고 나머지는 내가 다 먹었어",
    "동생이 불고기 600g 중에 200g을 먼저 먹었고 나머지는 전부 내가 먹었어",
    "동생은 불고기 600g 중 200g 먼저 덜어갔고 나머지는 내가 다 먹었어",
    "동생이 불고기 600g에서 200g 가져가고 남은 건 내가 다 먹었어",
    "동생이 먼저 불고기 600g 중에서 200g을 덜어 먹고 나머지는 내가 싹 다 먹었어",
    "엄마가 불고기 600g 중에 200g 드시고 나머지는 제가 다 먹었어요",
    "룸메가 불고기 600g 중에 200g 먼저 먹고 나머지는 내가 다 먹었어",
    "동생이 불고기 600g 중에 200g 먼저 먹었어. 나머지는 내가 다 먹었어",
    "동생이 불고기 600g 중에 200g을 먼저 먹어서 내가 나머지를 다 먹었어",
    "동생이 불고기 600g 중에 200g 먹고 남은 불고기는 내가 다 먹었어",
    "동생이 불고기 600g 중에 200g 먹고 나머지는 내가 다 해치웠어",
    "동생이 불고기 600g 중에 200g 먹고 나머지는 나 혼자 다 먹었어",
    # the order is only said with the rest
    "동생이 200g 먼저 먹고 불고기 600g 중 나머지는 내가 다 먹었어",
    "동생이 200g 먼저 덜어갔어. 불고기 600g에서 남은 건 내가 다 먹었어",
    "동생이 200g을 먼저 먹었고 나는 불고기 600g 중 나머지를 다 먹었어",
    "동생이 150g 먼저 먹고 언니가 50g 먹고 불고기 600g 중 나머지는 내가 다 먹었어",
    # the order first
    "불고기 600g 중에 동생이 먼저 200g 먹고 나머지는 내가 다 먹었어",
    "불고기 600g 구웠는데 동생이 먼저 200g 덜어 갔고 나머지는 내가 전부 먹었어",
    "불고기 600g 중에 200g은 동생이 먼저 가져갔고 나머지 전부 내가 먹었어",
    "불고기 600g 시켰어. 동생이 200g 먼저 먹고 불고기 600g 중 나머지는 내가 다 먹었어",
]


@pytest.mark.parametrize("text", TOOK_FIRST)
def test_all_that_another_person_did_not_take_is_the_eaters(parse, text):
    for logged in (600, 200, 400):  # the LLM may have read the order, their part or the eater's
        assert _portions(parse(text, ("불고기", logged, "g"))) == [("불고기", 400, "g")], logged


@pytest.mark.parametrize("text, left", [
    ("동생이 만두 12개 중에 5개 먹고 나머지는 내가 다 먹었어", 7),
    ("동생이 만두 열두 개 중에 다섯 개 먼저 먹고 나머지는 내가 다 먹었어", 7),
    ("언니가 5개 먼저 먹고 만두 12개 중 나머지는 내가 다 먹었어", 7),
])
def test_the_rest_of_a_count_is_the_eaters_too(parse, text, left):
    assert _portions(parse(text, ("만두", 12, "개"))) == [("만두", left, "개")]


def test_the_rest_leaves_the_next_food_alone(parse):
    out = parse("동생이 불고기 600g 중에 200g 먼저 먹고 나머지는 내가 다 먹었어. 냉면 1그릇도 먹었어", ("불고기", 600, "g"), ("냉면", 1, "그릇"))
    assert _portions(out) == [("불고기", 400, "g"), ("냉면", 1, "그릇")]


@pytest.mark.parametrize("text", [
    "불고기 600g 구워서 동생이 200g 먹고 언니랑 내가 나머지를 다 먹었어",       # the rest was shared
    "불고기 600g 구워서 동생이 200g 먹고 나머지는 내가 다 먹었나?",              # a question
    "동생이 700g 먼저 먹고 불고기 600g 중 나머지는 내가 다 먹었어",              # does not add up
    "동생이 2접시 먼저 먹고 불고기 600g 중 나머지는 내가 다 먹었어",             # not the unit of the order
    "동생이 200g 먼저 먹고 저녁에 불고기 600g 중 나머지는 내가 다 먹었어",       # another meal
    "불고기 600g 구워서 동생이 200g 먹고 나머지는 언니가 다 먹었어",             # not the eater's
    "동생이 200g 먹고 나머지 불고기 600g은 냉장고에 넣었어",
])
def test_a_rest_that_is_not_clearly_the_eaters_stays_as_written(text):
    assert diet_personal._give_me_the_rest(text) == text


# ---------- an amount called a mistake ----------

TANGERINE = ("귤", 2, "개")


@pytest.mark.parametrize("text", [
    "연어 200g 먹었어. 200g은 실수였고 실제로는 150g 먹었어. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 실수야. 150g 먹었어. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 실수고 실제론 150g이야. 그리고 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 실수고 연어 150g 먹었어. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g이라고 한 건 실수야. 실제로는 150g 먹었고 귤 2개도 먹었어",
    "연어 200g이라고 한 건 실수고 실제로는 150g 먹었어. 귤 2개도 먹었어",
    "연어 200g이라고 적은 건 실수였어. 실제 먹은 양은 150g이고 귤 2개도 먹었어",
    "연어 200g 먹었다고 한 건 실수야, 150g 먹었어. 귤 2개도 먹었어",
    "아까 연어 200g이라고 말한 건 잘못이야. 실제로는 150g이고 귤 2개도 먹었어",
    "연어 200g 먹었어. 아까 말한 200g은 실수고 진짜는 150g이야. 귤 2개 추가로 먹었어",
    "연어 200g은 실수로 적은 거고 실제로는 150g 먹었어. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 잘못 적은 거야. 실제로 먹은 건 150g이야. 귤 2개도 먹었어",
    "연어 200g 먹었어. 귤 2개도 먹었어. 연어 200g은 실수고 실제로는 150g 먹었어",
    "연어 200g 먹었어. 실수야, 150g 먹었어. 귤 2개도 먹었어",
])
def test_the_amount_called_a_mistake_is_replaced_and_the_extra_food_stays(parse, text):
    for logged in (200, 150):
        assert _portions(parse(text, ("연어", logged, "g"), TANGERINE)) == [("연어", 150, "g"), TANGERINE], logged


def test_a_count_called_a_mistake_is_replaced(parse):
    out = parse("만두 다섯 개 먹었어. 다섯 개는 실수고 실제로는 세 개 먹었어. 콜라 1캔도 마셨어", ("만두", 5, "개"), ("콜라", 1, "캔"))
    assert _portions(out) == [("만두", 3, "개"), ("콜라", 1, "캔")]


@pytest.mark.parametrize("text", [
    "만두 5개 먹은 건 실수였어. 3개 먹었어야 했는데",        # the eating was the mistake
    "만두 5개 먹었어. 실수였어. 3개만 먹었어야 했는데",
    "만두 5개는 실수로 먹었어. 3개 먹었으면",
    "커피 2잔은 실수였어. 1잔 더 마셨어",
    "연어 200g은 실수고 귤 2개 먹었어",                      # another food, another unit
    "연어 200g은 실수고 두부 150g 먹었어",
    "연어 200g은 실수고 150g 먹었나?",
    "실수로 만두 5개 먹었어. 귤 3개 먹었어",
])
def test_a_mistake_that_is_no_wrong_amount_changes_nothing(text):
    assert diet_personal._take_back_the_mistake(text) == text


# ---------- the sharing ends with its sentence ----------

@pytest.mark.parametrize("text, size, people", [
    ("친구랑 둘이서 피자 1판 나눠 먹었어. 사이다 1캔 마셨어", (1, "캔"), 2),
    ("친구랑 피자 1판 나눠 먹었어. 사이다 1캔은 내가 마셨어", (1, "캔"), 2),
    ("피자 1판을 셋이서 나눠 먹었어. 사이다 1캔은 나 혼자 마셨어", (1, "캔"), 3),
    ("피자 1판 셋이서 먹었어. 내 사이다 1캔도 마셨어", (1, "캔"), 3),
    ("피자 1판은 둘이서 나눠 먹었어. 사이다 1캔은 내 거였어", (1, "캔"), 2),
    ("피자 1판은 친구랑 반씩 나눠 먹었어. 사이다는 1캔 마셨어", (1, "캔"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 개인적으로 사이다 1캔 마셨어", (1, "캔"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 사이다 2캔은 내가 다 마셨어", (2, "캔"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 사이다 500ml 마셨어", (500, "ml"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 나는 사이다 500ml 마셨어", (500, "ml"), 2),
    ("친구랑 피자 1판 나눠 먹었어. 그리고 사이다 500ml를 마셨어", (500, "ml"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 사이다 1병 마셨어", (1, "병"), 2),
    ("셋이서 피자 1판 나눠 먹었어. 그다음에 사이다 1병을 마셨어", (1, "병"), 3),
    ("둘이서 피자 1판 나눠 먹었어. 사이다 1병은 내가 혼자 다 마셨어", (1, "병"), 2),
])
def test_a_soft_drink_after_the_sharing_is_the_eaters(parse, text, size, people):
    pizza, soda = ("피자", 1, "판"), ("사이다", *size)
    out = parse(text, pizza, soda)
    assert _portions(out)[1] == soda
    assert _share(parse, out[0], pizza) == pytest.approx(1 / people, rel=0.03)
    assert _share(parse, out[1], soda) == pytest.approx(1.0)


@pytest.mark.parametrize("text", [
    "둘이서 피자 1판이랑 사이다 1병 나눠 먹었어",
    "둘이서 피자 1판 나눠 먹었어. 사이다 1병도 나눠 마셨어",
    "둘이서 피자 1판 나눠 먹었어. 사이다 1병 마셨어. 그것도 같이 마셨어",
    "둘이서 저녁 먹었어. 피자 1판 먹었어. 사이다 1병 마셨어",   # 둘이서 is about all of it
    "둘이서 피자 1판 나눠 먹었어. 사이다 1500ml 마셨어",         # the table's bottle
    "둘이서 피자 1판 나눠 먹었어. 소주 1병 마셨어",
    "피자 1판 먹었어. 사이다 1병 마셨어. 둘이서",
])
def test_a_drink_that_may_be_the_tables_stays_shared(text):
    foods = diet_personal._any_food(diet_parser, ["피자", "사이다", "소주"])
    assert diet_personal._own_drink_after_sharing(text, foods) == text


# ---------- a leftover belongs to the food it was left of ----------

@pytest.mark.parametrize("text, eaten", [
    ("만두 10개 중에 3개 남겼어. 귤 5개 먹었어", 0.7),
    ("만두 10개 중에 3개가 남았고 귤 5개 먹었어", 0.7),
    ("만두 10개 중 3개 남았어. 귤 5개 먹었어", 0.7),
    ("만두 10개 시켜서 남긴 건 3개야. 귤 5개도 먹었어", 0.7),
    ("만두 10개 시켰는데 남긴 건 3개고 귤 5개는 다 먹었어", 0.7),
    ("만두 10개에서 3개 남기고 귤은 5개 먹었어", 0.7),
    ("만두 10개는 3개 남기고 먹었고 귤 5개도 먹었어", 0.7),
    ("만두 10개를 먹다가 3개를 남겼어. 이어서 귤 5개 먹었어", 0.7),
    ("만두 10개는 반 남겼고 귤 5개 먹었어", 0.5),
    ("만두는 10개 중 절반을 남겼어. 그리고 귤 5개 먹었어", 0.5),
    ("만두 10개 3분의 1 남기고 귤 5개 먹었어", 2 / 3),
    ("귤 5개 먹었고 만두 10개는 3개 남겼어", 0.7),
    ("귤 5개는 다 먹고 만두 10개는 반 남겼어", 0.5),
    ("만두 10개랑 귤 5개 먹었어. 만두는 반 남겼어", 0.5),
    ("만두 10개랑 귤 5개 시켰는데 만두는 3개 남겼어", 0.7),
    # how much is not said
    ("만두 10개 조금 남기고 귤 5개 먹었어", None),
    ("만두 10개는 남겼고 귤 5개는 먹었어", None),
    ("만두 10개랑 귤 5개 시켰는데 남긴 건 3개야", None),
])
def test_a_leftover_is_never_taken_from_the_other_food(parse, text, eaten):
    dumplings, tangerines = ("만두", 10, "개"), ("귤", 5, "개")
    out = {item["food_name"]: item for item in parse(text, *sorted((dumplings, tangerines), key=lambda food: text.index(food[0])))}
    assert (out["귤"]["amount"], out["귤"]["unit"]) == (5, "개")
    assert _share(parse, out["귤"], tangerines) == pytest.approx(1.0)
    if eaten is not None:
        assert _share(parse, out["만두"], dumplings) == pytest.approx(eaten, rel=0.03)


# ---------- the same without an LLM ----------

@pytest.mark.parametrize("text, eaten", [
    ("동생이 불고기 600g 중에 200g 먹고 나머지는 내가 다 먹었어", [("불고기", 400, "g")]),
    ("동생이 불고기 600g 중에 200g을 먼저 덜어갔고 나머지는 전부 내가 먹었어", [("불고기", 400, "g")]),
    ("동생이 200g 먼저 먹고 불고기 600g 중 나머지는 내가 다 먹었어", [("불고기", 400, "g")]),
    ("연어 200g 먹었어. 200g은 실수고 실제로는 150g 먹었어. 귤 2개도 먹었어", [("연어", 150, "g"), TANGERINE]),
    ("연어 200g이라고 한 건 실수야. 실제로는 150g 먹었어. 귤 2개도 먹었어", [("연어", 150, "g"), TANGERINE]),
    ("둘이서 피자 1판 나눠 먹었어. 사이다 500ml 마셨어", [("피자", 0.5, "판"), ("사이다", 500, "ml")]),
    ("만두 10개 중에 3개가 남았고 귤 5개 먹었어", [("만두", 7, "개"), ("귤", 5, "개")]),
])
def test_the_same_parts_are_read_without_an_llm(parse_without_llm, text, eaten):
    assert _portions(parse_without_llm(text)) == eaten


def test_long_logs_stay_fast():
    diet_personal.spell_out_shares("내 건 만두 4개")  # the patterns are built once
    for text in ("동생이 200g 먼저 먹고 " * 60 + "불고기 600g 중 나머지는 내가 다 먹었어", "연어 200g은 실수고 실제로는 " * 60, "나머지 " * 200 + "내가"):
        begin = time.perf_counter()
        diet_personal.spell_out_shares(diet_personal._take_back_the_mistake(text))
        assert time.perf_counter() - begin < 2.0
