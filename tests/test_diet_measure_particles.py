"""A count behind a food's 로/으로 ("참외로 240g") is that food's, and the 이나/나 behind a count ("240g이나 먹었어") is no food.

Public `parse_diet_log` on synthetic logs, with every nutrition source stubbed: with the LLM down, and with one that logged one
serving of each food. Next to the amounts, the whole answer must be the one for the same log written without the particle.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

G, ML, ONE = "g", "ml", (1, "인분")


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, logged=None):
        """`logged`: what the model answers, as (name, amount, unit); None when it is down."""
        def get_llm(*_args, **_kwargs):
            if logged is None:
                raise RuntimeError("stub: LLM unavailable")
            items = [LLMDietItem.model_validate({
                "food_name": name, "amount": amount, "unit": unit, "eaten": True, "protein_g": 12.0, "carbs_g": 24.0,
                "fat_g": 6.0}) for name, amount, unit in logged]
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: LLMDietLog(items=items))
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _amounts(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


def _cases(names, cases):
    return pytest.mark.parametrize(names, list(cases.values()), ids=list(cases))


MODEL = pytest.mark.parametrize("model", ["down", "one-serving"])


def _one_serving_each(model, final):
    return None if model == "down" else [(name, *ONE) for name, _amount, _unit in final]


@MODEL
@_cases("text, plain, final", {
    # 로 / 으로 in front of a weight or volume
    "ro": ("점심은 두부로 230g 먹었어", "점심은 두부 230g 먹었어", [("두부", 230, G)]),
    "ro-after-rieul": ("저녁에 오트밀로 65g 먹음", "저녁에 오트밀 65g 먹음", [("오트밀", 65, G)]),
    "euro": ("현미밥으로 185g 먹었어", "현미밥 185g 먹었어", [("현미밥", 185, G)]),
    "one-syllable": ("간식은 귤로 145g 먹었어", "간식은 귤 145g 먹었어", [("귤", 145, G)]),
    "decimals": ("바나나로 115.5g 먹었어", "바나나 115.5g 먹었어", [("바나나", 115.5, G)]),
    "no-space": ("고구마로165g 먹었어", "고구마 165g 먹었어", [("고구마", 165, G)]),
    "number-words": ("연어로 이백십 그램 먹었어", "연어 이백십 그램 먹었어", [("연어", 210, G)]),
    "about": ("연어로 약 135g 정도 먹었어", "연어 약 135g 정도 먹었어", [("연어", 135, G)]),
    "in-all": ("아보카도로 총 95g 먹었어", "아보카도 총 95g 먹었어", [("아보카도", 95, G)]),
    "bracketed": ("연어로(155g) 먹었어", "연어(155g) 먹었어", [("연어", 155, G)]),
    "another-word-before-the-verb": ("두부로 140g 든든하게 먹었어", "두부 140g 든든하게 먹었어", [("두부", 140, G)]),
    # a drink stays in the unit it was written in
    "millilitres": ("두유로 190ml 마셨어", "두유 190ml 마셨어", [("두유", 190, ML)]),
    "litres": ("우유로 0.4L 마셨어", "우유 0.4L 마셨어", [("우유", 0.4, "L")]),
    "cups": ("우유로 두 컵 마셨어", "우유 두 컵 마셨어", [("우유", 2, "컵")]),
    "packs": ("두유로 3팩 마셨어", "두유 3팩 마셨어", [("두유", 3, "팩")]),
    # what the text says after it still applies
    "corrected": ("연어로 220g 먹었어 아니 175g", "연어 220g 먹었어 아니 175g", [("연어", 175, G)]),
    "left-over": ("두부로 320g 부쳐서 90g 남겼어", "두부 320g 부쳐서 90g 남겼어", [("두부", 230, G)]),
    "divided": ("삼겹살로 840g 넷이서 나눠 먹었어", "삼겹살 840g 넷이서 나눠 먹었어", [("삼겹살", 210, G)]),
    "divided-people-first": ("셋이서 삼겹살로 540g 나눠 먹었어", "셋이서 삼겹살 540g 나눠 먹었어", [("삼겹살", 180, G)]),
    # several foods, each with its own
    "two": ("현미밥으로 195g이랑 두부로 85g 먹었어", "현미밥 195g이랑 두부 85g 먹었어", [("현미밥", 195, G), ("두부", 85, G)]),
    "next-without-a-joint": ("연어로 160g 고구마로 125g 먹었어", "연어 160g 고구마 125g 먹었어", [("연어", 160, G), ("고구마", 125, G)]),
    "each": ("연어랑 두부로 각각 110g 먹었어", "연어랑 두부 각각 110g 먹었어", [("연어", 110, G), ("두부", 110, G)]),
    "each-ssik": ("연어랑 두부로 110g씩 먹었어", "연어랑 두부 110g씩 먹었어", [("연어", 110, G), ("두부", 110, G)]),
    "two-meals": ("점심에 연어로 130g, 저녁에 연어로 170g 먹었어", "점심에 연어 130g, 저녁에 연어 170g 먹었어", [("연어", 130, G), ("연어", 170, G)]),
    "short-name-first": ("고구마로 105g 먹고 고구마라떼로 310ml 마셨어", "고구마 105g 먹고 고구마라떼 310ml 마셨어",
                         [("고구마", 105, G), ("고구마라떼", 310, ML)]),
    "longer-name-first": ("순두부로 270g이랑 두부로 75g 먹었어", "순두부 270g이랑 두부 75g 먹었어", [("순두부", 270, G), ("두부", 75, G)]),
    # 이나 / 나 behind it
    "ina": ("두부 310g이나 먹었어", "두부 310g 먹었어", [("두부", 310, G)]),
    "ina-spaced": ("고구마 260g 이나 먹었어", "고구마 260g 먹었어", [("고구마", 260, G)]),
    "ina-hangul-unit": ("연어 삼백 그램이나 먹었어", "연어 삼백 그램 먹었어", [("연어", 300, G)]),
    "ina-kg": ("삼겹살 1.2kg이나 먹었어", "삼겹살 1.2kg 먹었어", [("삼겹살", 1.2, "kg")]),
    "ssik-ina": ("연어 240g씩이나 먹었어", "연어 240g 먹었어", [("연어", 240, G)]),
    "jeongdo-na": ("연어 240g 정도나 먹었어", "연어 240g 정도 먹었어", [("연어", 240, G)]),
    "ina-bracketed": ("연어(240g)이나 먹었어", "연어(240g) 먹었어", [("연어", 240, G)]),
    "ina-amount-first": ("330g이나 두부를 먹었어", "330g 두부를 먹었어", [("두부", 330, G)]),
    "na": ("우유 700ml나 마셨어", "우유 700ml 마셨어", [("우유", 700, ML)]),
    "na-spaced": ("우유 700ml 나 마셨어", "우유 700ml 마셨어", [("우유", 700, ML)]),
    "ina-then-another-food": ("연어 230g이나 먹고 우유 350ml나 마셨어", "연어 230g 먹고 우유 350ml 마셨어", [("연어", 230, G), ("우유", 350, ML)]),
    "ina-listed": ("연어 230g이나, 두부 120g이나 먹었어", "연어 230g, 두부 120g 먹었어", [("연어", 230, G), ("두부", 120, G)]),
    "ina-divided": ("삼겹살 660g이나 셋이서 나눠 먹었어", "삼겹살 660g 셋이서 나눠 먹었어", [("삼겹살", 220, G)]),
    "both-particles": ("두부로 340g이나 먹었어", "두부 340g 먹었어", [("두부", 340, G)]),
    # letters of a name
    "name-in-na": ("바나나 135g이나 먹었어", "바나나 135g 먹었어", [("바나나", 135, G)]),
    "name-beginning-with-na": ("나초 45g 먹었어", "나초 45g 먹었어", [("나초", 45, G)]),
})
def test_particle_changes_nothing(parse, model, text, plain, final):
    logged = _one_serving_each(model, final)
    out = parse(text, logged)
    assert _amounts(out) == [(name, pytest.approx(amount, abs=0.001), unit) for name, amount, unit in final]
    assert out == parse(plain, logged)


@MODEL
@_cases("text, final", {
    "zero": ("콜라 제로 355ml 마셨어", [("콜라 제로", 355, ML)]),
    "snack": ("빼빼로 47g 먹었어", [("빼빼로", 47, G)]),
    "marshmallow": ("마시멜로 25g 먹었어", [("마시멜로", 25, G)]),
    "soju": ("진로 2병 마셨어", [("진로", 2, "병")]),
    "soju-half": ("새로 반 병 마셨어", [("새로", 0.5, "병")]),
    "taro": ("타로 90g 먹었어", [("타로", 90, G)]),
})
def test_a_name_that_ends_in_ro_keeps_it(parse, model, text, final):
    assert _amounts(parse(text, _one_serving_each(model, final))) == final


def test_a_name_that_ends_in_ro_with_the_particle(parse):
    assert _amounts(parse("빼빼로로 47g 먹었어", [("빼빼로", *ONE)])) == [("빼빼로", 47, G)]


@_cases("text, logged, final", {
    # the food beside it gets nothing, whether the model left it open or lent it the weight
    "neighbour": ("연어랑 고구마로 155g 먹었어", [("연어", *ONE), ("고구마", *ONE)], [("연어", *ONE), ("고구마", 155, G)]),
    "borrowed": ("연어랑 고구마로 155g 먹었어", [("연어", 155, G), ("고구마", *ONE)], [("연어", None, None), ("고구마", 155, G)]),
    "neighbour-behind": ("연어로 155g이랑 고구마 먹었어", [("연어", *ONE), ("고구마", *ONE)], [("연어", 155, G), ("고구마", *ONE)]),
    "along-with-it": ("연어로 155g 샐러드랑 먹었어", [("연어", *ONE), ("샐러드", *ONE)], [("연어", 155, G), ("샐러드", *ONE)]),
    "and-also": ("연어로 155g 샐러드도 먹었어", [("연어", *ONE), ("샐러드", *ONE)], [("연어", 155, G), ("샐러드", *ONE)]),
    "not-right-in-front": ("연어로 때우고 고구마 155g 먹었어", [("연어", *ONE), ("고구마", *ONE)], [("연어", *ONE), ("고구마", 155, G)]),
    # a short name next to a longer one that ends or begins with it
    "head-of-the-longer": ("두부랑 순두부로 280g 먹었어", [("두부", *ONE), ("순두부", *ONE)], [("두부", *ONE), ("순두부", 280, G)]),
    "head-of-one-not-logged": ("두부랑 순두부로 280g 먹었어", [("두부", *ONE)], [("두부", *ONE)]),
    "start-of-the-longer": ("고구마 먹고 고구마라떼로 310ml 마셨어", [("고구마", *ONE), ("고구마라떼", *ONE)], [("고구마", *ONE), ("고구마라떼", 310, ML)]),
    # the weight of the dish, not of what it is made of
    "dish-jjari": ("두부로 170g짜리 스테이크 만들어 먹었어", [("두부", *ONE), ("스테이크", 170, G)], [("두부", *ONE), ("스테이크", 170, G)]),
    "dish-of": ("두부로 170g의 스테이크 만들어 먹었어", [("두부", *ONE), ("스테이크", 170, G)], [("두부", *ONE), ("스테이크", 170, G)]),
    "made-of": ("두부로 만든 스테이크 170g 먹었어", [("두부", *ONE), ("스테이크", *ONE)], [("두부", *ONE), ("스테이크", 170, G)]),
})
def test_amount_of_another_food_is_not_taken(parse, text, logged, final):
    assert _amounts(parse(text, logged)) == final


@pytest.mark.parametrize("text", ["라떼를 두유로 280ml 마셨어", "라떼는 두유로 280ml 마셨어", "두유로 280ml 라떼 만들어 마셨어"])
def test_an_ingredient_does_not_get_the_amount_of_the_drink(parse, text):
    items = parse(text, [("라떼", 280, ML), ("두유", *ONE)])
    assert ("두유", *ONE) in _amounts(items)


@MODEL
def test_ina_between_two_amounts_still_leaves_it_open(parse, model):
    assert _amounts(parse("연어 160g이나 210g 먹었어", None if model == "down" else [("연어", 185, G)])) == [("연어", None, None)]
