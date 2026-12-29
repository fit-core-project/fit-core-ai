"""Whose part, which weight and which food an amount in the text belongs to (public `parse_diet_log` only).

The LLM is a stub and every food search is off, so each amount comes from the rules behind it. Nutrition is compared
with that of the same food logged alone. The sentences are made up.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser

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


def _portions(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


def _share(parse, item, food):
    """The part of `food`, as it is logged alone, whose nutrition `item` has."""
    alone, = parse(f"{food[0]} {food[1]}{food[2]} 먹었어", food)
    key = max(MACRO_KEYS, key=lambda name: alone[name])
    return item[key] / alone[key]


# ---------- what is left after someone else took a measured part ----------

@pytest.mark.parametrize("logged", ["total", "theirs", "mine"])
@pytest.mark.parametrize("text, name, total, theirs, unit", [
    ("불고기 600g 중에 동생이 200g 먹고 나머지는 내가 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g에서 동생이 200g 먹고 나머지 내가 다 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g 구워서 엄마가 250g 드시고 남은 건 내가 먹었어", "불고기", 600, 250, "g"),
    ("불고기 600g 중 친구가 200g 가져가고 나머지는 내가 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g 중에 200g은 동생 주고 나머지 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g 중에 200g은 동생이 먹고 나머지는 내가 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g을 시켰는데 동생이 200g을 먹어서 나머지를 내가 먹었어", "불고기", 600, 200, "g"),
    ("불고기 600g 구웠어. 동생이 200g 먹었고 나머지는 내가 다 먹었어", "불고기", 600, 200, "g"),
    ("만두 12개 중에 형이 5개 먹고 나머지는 내가 다 먹었어", "만두", 12, 5, "개"),
    ("미역국 900ml 중에 언니가 300ml 덜어가고 나머지는 내가 먹었어", "미역국", 900, 300, "ml"),
])
def test_the_rest_after_another_persons_measured_part_is_the_eaters(parse, text, name, total, theirs, unit, logged):
    amount = {"total": total, "theirs": theirs, "mine": total - theirs}[logged]
    out = parse(text, (name, amount, unit))
    assert _portions(out) == [(name, total - theirs, unit)]


def test_the_rest_belongs_to_the_food_it_was_taken_from(parse):
    noodles = ("냉면", 1, "그릇")
    out = parse("불고기 600g 중에 동생이 200g 먹고 나머지는 내가 먹었어. 냉면 1그릇도 먹었어", ("불고기", 600, "g"), noodles)
    assert _portions(out) == [("불고기", 400, "g"), noodles]
    assert _share(parse, out[1], noodles) == pytest.approx(1.0)


# ---------- the weight of one serving ----------

@pytest.mark.parametrize("text, food, grams", [
    ("350g짜리 비빔밥 한 그릇 먹었어", ("비빔밥", 1, "그릇"), 350),
    ("비빔밥 350g짜리 한 그릇 먹었어", ("비빔밥", 1, "그릇"), 350),
    ("비빔밥 350 g 짜리로 1그릇 먹었어", ("비빔밥", 1, "그릇"), 350),
    ("120g짜리 머핀 하나 먹었어", ("머핀", 1, "개"), 120),
    ("머핀 120g짜리 하나 먹었어", ("머핀", 1, "개"), 120),
    ("머핀 120그램짜리 하나를 먹었어", ("머핀", 1, "개"), 120),
    ("280g짜리 파스타 한 접시 먹었어", ("파스타", 1, "접시"), 280),
    ("파스타 280g짜리 한 접시 먹었어", ("파스타", 1, "접시"), 280),
    ("파스타 280g짜리 한 접시 먹었어", ("파스타", 280, "g"), 280),  # the LLM read the weight itself
])
def test_the_weight_of_a_single_serving_is_its_amount(parse, text, food, grams):
    out = parse(text, food)
    assert _portions(out) == [(food[0], grams, "g")]
    # the nutrition the LLM gave is that of this very serving
    assert [out[0][key] for key in MACRO_KEYS] == pytest.approx([20.0, 40.0, 10.0], abs=0.2)


def test_the_weight_of_a_serving_is_shared_like_any_amount(parse):
    out = parse("400g짜리 파스타 한 접시 둘이서 나눠 먹었어", ("파스타", 1, "접시"))
    assert _portions(out) == [("파스타", 200, "g")]


def test_the_weight_of_a_serving_stays_with_its_food(parse):
    out = parse("120g짜리 머핀 하나랑 커피 한 잔 마셨어", ("머핀", 1, "개"), ("커피", 1, "잔"))
    assert _portions(out) == [("머핀", 120, "g"), ("커피", 1, "잔")]
    out = parse("샐러드 한 접시랑 350g짜리 비빔밥 한 그릇 먹었어", ("샐러드", 1, "접시"), ("비빔밥", 1, "그릇"))
    assert _portions(out) == [("샐러드", 1, "접시"), ("비빔밥", 350, "g")]


@pytest.mark.parametrize("text, food, eaten", [
    ("머핀 120g짜리 두 개 먹었어", ("머핀", 2, "개"), (2, "개")),            # several pieces stay a count
    ("120g짜리 머핀 하나 아니 두 개 먹었어", ("머핀", 1, "개"), (2, "개")),
    ("비타민 500mg짜리 하나 먹었어", ("비타민", 1, "개"), (1, "개")),        # the strength of a pill
])
def test_a_size_that_is_not_the_whole_amount_leaves_the_count(parse, text, food, eaten):
    assert _portions(parse(text, food)) == [(food[0], *eaten)]


# ---------- an amount taken back ----------

SALMON, TANGERINE = ("연어", 200, "g"), ("귤", 2, "개")


@pytest.mark.parametrize("text", [
    "연어 200g 먹었어. 200g 아니고 150g이야. 그리고 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g이 아니라 150g이 맞아. 귤 2개도 먹었어",
    "연어 200g 먹었어. 아 200g은 취소하고 150g이 맞아. 귤 2개도 먹었어",
    "연어 200g 먹었는데 200g은 잘못 말한 거고 150g이 맞아. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 틀렸고 150g이야. 귤 2개도 추가",
    "연어 200g 먹었어. 200g은 잘못 적었어. 150g이 맞아. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 취소, 150g으로 정정해줘. 귤 2개도 먹었어",
    "연어 200g 먹었어. 200g은 취소하고 150g으로 기록해줘. 귤 2개도 먹었어",
    "연어 200g 먹었어. 연어 200g은 취소하고 150g이 맞아. 귤 2개도 먹었어",
    "연어 200g은 잘못 적었고 150g이 맞아. 귤 2개도 먹었어",
])
def test_the_announced_amount_replaces_the_one_taken_back(parse, text):
    for logged in (200, 150):
        assert _portions(parse(text, ("연어", logged, "g"), TANGERINE)) == [("연어", 150, "g"), TANGERINE]


def test_only_the_amount_taken_back_is_replaced(parse):
    out = parse("연어 200g이랑 밥 1공기 먹었어. 200g은 취소하고 150g이 맞아. 귤 2개도 먹었어", SALMON, ("밥", 1, "공기"), TANGERINE)
    assert _portions(out) == [("연어", 150, "g"), ("밥", 1, "공기"), TANGERINE]
    out = parse("귤 3개 먹었어. 3개는 잘못 적었고 2개가 맞아. 두유 1팩도 마셨어", ("귤", 3, "개"), ("두유", 1, "팩"))
    assert _portions(out) == [TANGERINE, ("두유", 1, "팩")]


def test_a_cancelled_order_is_no_corrected_amount(parse):
    # another food follows, not another amount of the cancelled one
    out = parse("연어 200g은 취소하고 귤 2개 먹었어", SALMON, TANGERINE)
    assert _portions(out) == [TANGERINE]


@pytest.mark.parametrize("text, eaten", [
    ("비빔밥 350g짜리 한 그릇 먹었어", [("비빔밥", 350, "g")]),
    ("120g짜리 머핀 하나 먹었어", [("머핀", 120, "g")]),
    ("연어 200g 먹었어. 200g은 취소하고 150g이 맞아. 귤 2개도 먹었어", [("연어", 150, "g"), TANGERINE]),
    ("불고기 600g 중에 동생이 200g 먹고 나머지는 내가 먹었어", [("불고기", 400, "g")]),
])
def test_the_same_amounts_are_read_without_an_llm(parse, monkeypatch, text, eaten):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", unavailable)
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", str)
    assert _portions(json.loads(diet_parser.parse_diet_log(text))["items"]) == eaten


# ---------- shared food next to one's own drink ----------

@pytest.mark.parametrize("text, shared, own, people", [
    ("친구랑 둘이서 피자 1판 나눠 먹었어. 나는 콜라 1캔 마셨어", ("피자", 1, "판"), ("콜라", 1, "캔"), 2),
    ("셋이서 보쌈 1접시 나눠 먹고 콜라 1캔은 나 혼자 마셨어", ("보쌈", 1, "접시"), ("콜라", 1, "캔"), 3),
    ("콜라 1캔 마시고 친구랑 둘이서 피자 1판 나눠 먹었어", ("피자", 1, "판"), ("콜라", 1, "캔"), 2),
    ("피자 1판은 둘이서 나눠 먹었고 맥주 1캔은 내가 마셨어", ("피자", 1, "판"), ("맥주", 1, "캔"), 2),
    ("둘이서 피자 1판 나눠 먹었어. 그리고 집에 와서 두유 1팩 마셨어", ("피자", 1, "판"), ("두유", 1, "팩"), 2),
    ("둘이서 피자 1판 나눠 먹었고 콜라 1캔 마셨어", ("피자", 1, "판"), ("콜라", 1, "캔"), 2),
    ("보쌈 1접시를 셋이서 나눠 먹었어. 식혜 1잔도 마셨어", ("보쌈", 1, "접시"), ("식혜", 1, "잔"), 3),
    ("친구 2명이랑 보쌈 1접시 나눠 먹었어, 맥주 1병은 따로 마셨어", ("보쌈", 1, "접시"), ("맥주", 1, "병"), 3),
])
def test_sharing_a_dish_does_not_divide_ones_own_drink(parse, text, shared, own, people):
    out = {item["food_name"]: item for item in parse(text, shared, own)}
    assert _share(parse, out[shared[0]], shared) == pytest.approx(1 / people, rel=0.03)
    assert (out[own[0]]["amount"], out[own[0]]["unit"]) == own[1:]
    assert _share(parse, out[own[0]], own) == pytest.approx(1.0)


# ---------- leftovers stay with their own food ----------

@pytest.mark.parametrize("text, first, second, eaten", [
    ("떡볶이 2인분 시켜서 반은 남기고 김밥 1줄 먹었어", ("떡볶이", 2, "인분"), ("김밥", 1, "줄"), 0.5),
    ("만두 10개 중에 3개 남기고 귤 5개 먹었어", ("만두", 10, "개"), ("귤", 5, "개"), 0.7),
    ("연어 300g 중에 100g 남겼고 두부 200g 먹었어", ("연어", 300, "g"), ("두부", 200, "g"), 2 / 3),
    ("연어 300g 먹다가 100g 남기고 두부 200g은 다 먹었어", ("연어", 300, "g"), ("두부", 200, "g"), 2 / 3),
    ("밥 1공기는 절반 남겼어. 계란 2개 먹었어", ("밥", 1, "공기"), ("계란", 2, "개"), 0.5),
    ("국수 1그릇 먹다가 반 남겼고, 만두 6개 먹었어", ("국수", 1, "그릇"), ("만두", 6, "개"), 0.5),
    ("만두 10개 먹다가 3개는 남겼고 귤 10개 먹었어", ("만두", 10, "개"), ("귤", 10, "개"), 0.7),
    ("김밥 2줄 중에 1줄 남기고 어묵 1줄 먹었어", ("김밥", 2, "줄"), ("어묵", 1, "줄"), 0.5),
    ("파스타 400g 시켜서 100g 남겼어. 빵 200g 먹었어", ("파스타", 400, "g"), ("빵", 200, "g"), 0.75),
])
def test_what_was_left_of_one_food_is_not_taken_from_the_next(parse, text, first, second, eaten):
    out = parse(text, first, second)
    assert _portions(out)[1] == second
    assert _share(parse, out[0], first) == pytest.approx(eaten, rel=0.03)
    assert _share(parse, out[1], second) == pytest.approx(1.0)
