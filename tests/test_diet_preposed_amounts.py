"""A weight or volume written in front of its food ("80g의 오이무침") is that food's, also behind another food ("현미밥에 80g의 오이무침").

Public `parse_diet_log` on synthetic logs, with every nutrition source stubbed. The model reads the text correctly unless a
test says otherwise, so each amount it logs must come out as it is, with the macros the same meal has when every amount is
written behind its food. An amount the text gives to another food is still not kept.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

G, ML = "g", "ml"


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, logged):
        """`logged`: what the model answers, as (name, amount, unit)."""
        items = [LLMDietItem.model_validate({
            "food_name": name, "amount": amount, "unit": unit, "eaten": True, "protein_g": (amount or 100.0) * 0.1,
            "carbs_g": (amount or 100.0) * 0.2, "fat_g": (amount or 100.0) * 0.05}) for name, amount, unit in logged]
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: LLMDietLog(items=items))
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _amounts(items):
    return [(item["food_name"], item["amount"], item["unit"]) for item in items]


def _macros(items):
    return [[item[key] for key in ("protein_g", "carbs_g", "fat_g")] for item in items]


def _cases(names, cases):
    return pytest.mark.parametrize(names, list(cases.values()), ids=list(cases))


RICE, CUCUMBER, TOFU = ("현미밥", 210, G), ("오이무침", 80, G), ("두부", 120, G)
MEAL = [RICE, CUCUMBER, TOFU]


@_cases("text, logged", {
    # the second food's weight in front of it, behind the first food's particle
    "side-dish": ("210g의 현미밥에 80g의 오이무침 곁들임", [RICE, CUCUMBER]),
    "then-suffix": ("210g의 현미밥에 80g의 오이무침 곁들임, 두부 120g", MEAL),
    "then-suffix-same-clause": ("210g의 현미밥에 80g의 오이무침을 곁들이고 두부 120g 먹었어", MEAL),
    "then-suffix-sentence": ("210g의 현미밥에 80g의 오이무침 곁들임. 두부는 120g 먹음", MEAL),
    "then-suffix-newline": ("210g의 현미밥에 80g의 오이무침 곁들임\n두부 120g", MEAL),
    "edaga": ("210g의 현미밥에다가 80g의 오이무침 곁들임, 두부 120g", MEAL),
    "on-top": ("210g의 현미밥 위에 80g의 오이무침 올려서 먹고 두부 120g", MEAL),
    "topic": ("210g의 현미밥은 80g의 오이무침이랑 먹고 두부 120g", MEAL),
    "about": ("약 210g의 현미밥에 약 80g의 오이무침 곁들임, 두부 120g", MEAL),
    "no-particle": ("210g의 현미밥 80g의 오이무침 두부 120g", MEAL),
    "joined": ("210g의 현미밥과 80g의 오이무침, 두부 120g", MEAL),
    "joined-then-suffix": ("210g의 현미밥과 80g의 오이무침과 두부 120g 먹었어", MEAL),
    "three-in-front": ("210g의 현미밥에 80g의 오이무침과 120g의 두부 곁들임", MEAL),
    "suffix-first": ("두부 120g, 210g의 현미밥에 80g의 오이무침 곁들임", [TOFU, RICE, CUCUMBER]),
    "suffix-base": ("현미밥 210g에 80g의 오이무침 곁들임, 두부 120g", MEAL),
    "same-weight": ("80g의 현미밥에 80g의 오이무침 곁들임, 두부 120g", [("현미밥", 80, G), CUCUMBER, TOFU]),
    "count-in-front": ("2공기의 현미밥에 80g의 오이무침 곁들임, 두부 120g", [("현미밥", 2, "공기"), CUCUMBER, TOFU]),
    "count-behind": ("현미밥 2공기에 80g의 오이무침 곁들임, 두부 120g", [("현미밥", 2, "공기"), CUCUMBER, TOFU]),
    "amount-on-both-sides": ("210g의 현미밥에 80g의 오이무침 2접시 곁들임, 두부 120g", MEAL),
    # without 의
    "bare": ("210g 현미밥에 80g 오이무침 곁들임, 두부 120g", MEAL),
    "bare-same-clause": ("210g 현미밥에 80g 오이무침을 곁들이고 두부 120g 먹었어", MEAL),
    "jjari": ("210g짜리 현미밥에 80g짜리 오이무침 곁들임, 두부 120g", MEAL),
    # how the measure is written
    "hangul-decimal": ("점심에 180.5그램의 잡곡밥에 62.5그램의 시금치나물 곁들임, 고등어구이 95그램",
                       [("잡곡밥", 180.5, G), ("시금치나물", 62.5, G), ("고등어구이", 95, G)]),
    "spaced": ("150 g 의 닭가슴살에  70 g 의  양배추 샐러드 곁들임. 우유 200 ml",
               [("닭가슴살", 150, G), ("양배추 샐러드", 70, G), ("우유", 200, ML)]),
    "millilitres": ("250ml의 두유에 32.5g의 그래놀라 곁들임, 바나나 110g",
                    [("두유", 250, ML), ("그래놀라", 32.5, G), ("바나나", 110, G)]),
    "millilitres-second": ("130g의 고구마에 180.5ml의 우유 곁들임, 삶은 달걀 55g",
                           [("고구마", 130, G), ("우유", 180.5, ML), ("삶은 달걀", 55, G)]),
    # words between the weight and the food's logged name
    "prepared": ("210g의 현미밥에 75g의 구운 버섯 곁들임, 두부 120g", [RICE, ("버섯", 75, G), TOFU]),
    "described": ("210g의 따뜻한 현미밥에 80g의 매콤한 오이무침 곁들임, 두부 120g", MEAL),
    "origin": ("210g의 현미밥에 80g의 국내산 오이무침 곁들임, 두부 120g", MEAL),
})
def test_amount_in_front_of_its_food_is_kept(parse, text, logged):
    out = parse(text, logged)
    assert _amounts(out) == logged
    behind = ", ".join(f"{name} {amount}{unit}" for name, amount, unit in logged)
    assert _macros(out) == _macros(parse(behind, logged))


@_cases("text, logged, final", {
    "neighbour": ("현미밥 210g이랑 오이무침", [RICE, ("오이무침", 210, G)], [RICE, ("오이무침", None, None)]),
    "side-without-amount": ("210g의 현미밥에 오이무침 곁들임, 두부 120g", [RICE, ("오이무침", 210, G), TOFU],
                            [RICE, ("오이무침", None, None), TOFU]),
    "last-without-amount": ("210g의 현미밥에 80g의 오이무침 곁들임, 두부도 먹음", [RICE, CUCUMBER, ("두부", 80, G)],
                            [RICE, CUCUMBER, ("두부", None, None)]),
    "of-the-food-before": ("두부 120g의 샐러드 먹음", [TOFU, ("샐러드", 120, G)], [TOFU, ("샐러드", None, None)]),
    "of-the-topic-before": ("두부는 120g 샐러드도 먹음", [TOFU, ("샐러드", 120, G)], [TOFU, ("샐러드", None, None)]),
    "nutrient": ("잡채에 단백질 30g의 두부 곁들임", [("잡채", 30, G), ("두부", 30, G)], [("잡채", None, None), ("두부", None, None)]),
})
def test_amount_of_another_food_is_still_not_kept(parse, text, logged, final):
    assert _amounts(parse(text, logged)) == final


def test_the_food_before_does_not_get_the_amount(parse):
    """`현미밥` has no amount in the text: one serving, whether the model left it open or gave it the 80 g of the side dish."""
    for amount, unit in ((None, None), (80, G)):
        out = parse("현미밥에 80g의 오이무침 곁들임, 두부 120g", [("현미밥", amount, unit), CUCUMBER, TOFU])
        assert _amounts(out) == [("현미밥", 1, "인분"), CUCUMBER, TOFU]


@_cases("text, final", {
    "corrected": ("210g의 현미밥에 80g의 오이무침 곁들임 아니 오이무침 90g, 두부 120g", [RICE, ("오이무침", 90, G), TOFU]),
    "half-eaten": ("210g의 현미밥에 80g의 오이무침 곁들였는데 오이무침은 반만 먹음, 두부 120g", [RICE, ("오이무침", 40, G), TOFU]),
    "side-not-eaten": ("210g의 현미밥에 80g의 오이무침은 안 먹고 두부 120g 먹었어", [RICE, TOFU]),
    "last-not-eaten": ("210g의 현미밥에 80g의 오이무침 곁들임, 두부 120g은 안 먹었어", [RICE, CUCUMBER]),
})
def test_what_the_text_says_after_it_still_applies(parse, text, final):
    assert _amounts(parse(text, MEAL)) == final


@pytest.mark.parametrize("text", [
    "현미밥 210g, 오이무침 80g, 두부 120g",
    "210g의 현미밥에 80g의 오이무침 2접시",
    "두부 120g의 샐러드",
    "두부 120g 현미밥 210g",
    "두부는 120g 현미밥은 210g",
    "각 100g의 두부와 현미밥",
    "80g의 오이무침 120g",
    "현미밥에 단백질 30g의 두부",
    "현미밥에 80g의 두부조림",
    "현미밥에 고구마 80g의 두부",
    "200g 현미밥이랑 두부 120g",
    "200g짜리 두부 2개",
    "2공기의 현미밥",
])
def test_an_amount_that_may_be_of_something_else_is_not_moved(text):
    assert diet_parser._amounts_behind_foods(text, ["현미밥", "오이무침", "두부", "샐러드"]) == text
