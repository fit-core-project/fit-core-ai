"""Bringing a weight next to its food must not take one that stands in front of another food, nor the cook for the eater.

Public `parse_diet_log` on synthetic logs, with the model and every nutrition source stubbed.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

G = "g"


@pytest.fixture
def parse(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(diet_parser.logger, "disabled", True)

    def run(text, logged):
        """`logged`: what the model answers, as (name, amount); None when it is down."""
        def invoke(*_args, **_kwargs):
            if logged is None:
                raise RuntimeError("down")
            return LLMDietLog(items=[LLMDietItem.model_validate({"food_name": name, "eaten": True, "amount": amount, "unit": G})
                                     for name, amount in logged])

        llm = SimpleNamespace(invoke=invoke)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return [(item["food_name"], item["amount"], item["unit"]) for item in json.loads(diet_parser.parse_diet_log(text))["items"]]

    return run


@pytest.mark.parametrize("text", [
    "가자미, 구운 90g의 두부 먹었어", "가자미랑 집에서 90g의 두부 먹었어", "가자미 집에서 먹고 90g의 두부 먹었어", "가자미, 집에서 90g짜리 두부 먹었어",
    "가자미 맛있게 먹고 매콤한 90g의 두부 먹었어",
])
def test_a_weight_in_front_of_the_next_food_is_not_taken(parse, text):
    assert parse(text, [("가자미", 90), ("두부", 90)]) == [("가자미", None, None), ("두부", 90, G)]


@pytest.mark.parametrize("text, first, final", [
    ("가자미 엄마가 구워줘서 210g 먹었어", 210, 210),
    ("가자미 친구네 집에서 210g 먹었어 아니 170g", 210, 170),
    ("가자미 친구네 집에서 210g 먹었어 아니 170g", 170, 170),
    ("가자미, 얼린 거 210g이었고 60g 남겼어", 210, 150),
    ("가자미 총 360g이었고 1/4 남겼어", 360, 270),
    ("가자미 아빠가 집에서 210g 먹었고 나는 조금 먹었어", 210, None),
    ("가자미 아빠가 구워서 210g 먹었고 나는 조금 먹었어", 210, None),
])
def test_who_cooked_it_is_not_who_ate_it(parse, text, first, final):
    assert parse(text, [("가자미", first)]) == [("가자미", final, final and G)]


@pytest.mark.parametrize("text, foods", [
    ("가자미랑 두부 먹었는데, 가자미는 90g 먹었어", {("가자미", 90, G), ("두부", None, None)}),
    ("가자미랑 두부 합쳐서 300g 먹었는데 두부는 90g이었어", {("가자미", None, None), ("두부", 90, G)}),
])
def test_a_food_named_again_with_its_count_is_listed_once(parse, text, foods):
    out = parse(text, None)
    assert len(out) == 2 and set(out) == foods
