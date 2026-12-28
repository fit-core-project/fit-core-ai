"""The measured quantity decides which density may be used, whatever source it comes from.

1. A row of a nearly water-free food (powder, dry flakes) is per 100 g of the dry food. 300 ml of it is what was made
   with water or milk, not 300 g of the row, so a far lower estimate of the model stands: for the parser's own table,
   an engine row with the very name, and a product line alike.
2. A corrected quantity is converted once, however its weight or volume is spelled.

Invented foods on stubbed sources. Each rule comes with counterexamples that must keep using the row.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser as dp

POWDER = {"protein_g": 75.0, "carbs_g": 10.0, "fat_g": 6.0, "kcal": 390.0}  # per 100 g
SHAKE = (24.0, 3.0, 1.5)  # the model's estimate for 300 ml: one scoop in water
VOLUMES = [(300, "ml"), (300, "cc"), (300, "미리"), (300, "밀리리터"), (0.3, "L"), (0.3, "리터")]
NO_ESTIMATE = pytest.mark.parametrize("estimate", [(None, None, None), (0.0, 0.0, 0.0)], ids=["null", "zero"])


def _macros(item):
    return item.protein_g, item.carbs_g, item.fat_g


def _scaled(per100, grams):
    return {key: round(value * grams / 100.0, 1) for key, value in per100.items()}


@pytest.fixture
def sources(monkeypatch):
    """Every nutrition source is off until a test sets it."""

    def configure(*, table=None, hit=None, category=None, family=None):
        engine = SimpleNamespace(available=True, search=lambda *_args, **_kwargs: dict(hit) if hit else None)
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "category_nutrition", lambda *_args, **_kwargs: dict(category) if category else None)
        monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: dict(family) if family else None)
        for name, per100 in (table or {}).items():
            monkeypatch.setitem(dp._FOOD_PER_100G, name, per100)

    configure()
    return configure


def _log(name, amount, unit, estimate=(None, None, None), **fields):
    protein, carbs, fat = estimate
    item = dp.DietParseItem(food_name=name, amount=amount, unit=unit, protein_g=protein, carbs_g=carbs, fat_g=fat, **fields)
    logged = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (logged.food_name, logged.amount, logged.unit) == (name, amount, unit)  # as the user wrote it
    return logged


# ---------- the parser's own table ----------

@pytest.mark.parametrize("amount, unit", VOLUMES)
def test_a_poured_volume_is_no_weight_of_the_dry_table_row(sources, amount, unit):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", amount, unit, SHAKE)
    assert (logged.source, _macros(logged), logged.kcal) == (None, SHAKE, None)


@pytest.mark.parametrize("name, estimate", [("프로틴", SHAKE), ("WPI", SHAKE), ("오트밀", (6.0, 27.0, 3.5))])
def test_the_shipped_dry_rows_follow_the_rule(sources, name, estimate):
    logged = _log(name, 300, "ml", estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


def test_an_estimate_of_only_kcal_is_not_replaced_by_the_dry_row(sources):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", 300, "ml", kcal=120.0)
    assert (logged.source, _macros(logged), logged.kcal) == (None, (None, None, None), 120.0)


@pytest.mark.parametrize("amount, unit", [(30, "g"), (30, "그람"), (0.03, "kg"), (0.03, "키로"), (1, "스쿱")])
def test_a_weight_or_scoop_still_uses_the_dry_row(sources, amount, unit):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", amount, unit, (10.0, 3.0, 1.5))
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (22.5, 3.0, 1.8), 117.0)


@NO_ESTIMATE
def test_without_an_estimate_the_dry_row_still_answers(sources, estimate):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", 300, "ml", estimate)
    assert (logged.source, _macros(logged)) == ("db", (225.0, 30.0, 18.0))


def test_a_moist_row_still_answers_for_a_volume(sources):
    sources(table={"돌배죽": {"protein_g": 2.0, "carbs_g": 12.0, "fat_g": 1.0}})
    logged = _log("돌배죽", 300, "ml", (1.0, 8.0, 0.5))
    assert (logged.source, _macros(logged)) == ("db", (6.0, 36.0, 3.0))


def test_a_drink_row_still_answers_for_a_weight(sources):
    logged = _log("콜라", 300, "g", (0.0, 9.0, 0.0))
    assert (logged.source, _macros(logged)) == ("db", (0.0, 31.8, 0.0))


def test_a_syrup_whose_estimate_agrees_still_uses_the_row(sources):
    # as rich in carbs as a powder, but poured as it is: the estimate does not contradict the row
    sources(table={"돌배청": {"protein_g": 0.0, "carbs_g": 80.0, "fat_g": 0.0}})
    logged = _log("돌배청", 20, "ml", (0.0, 14.0, 0.0))
    assert (logged.source, _macros(logged)) == ("db", (0.0, 16.0, 0.0))


# ---------- engine rows, the category and the product line ----------

def _hit(per100, basis, grams=300.0, name="돌배분말"):
    return {"matched_name": name, "basis_unit": basis, "resolved_grams": grams, **_scaled(per100, grams)}


@pytest.mark.parametrize("amount, unit", VOLUMES)
def test_a_dry_engine_row_with_the_very_name_does_not_replace_the_estimate(sources, amount, unit):
    sources(hit=_hit(POWDER, "g"))
    logged = _log("돌배분말", amount, unit, SHAKE)
    assert (logged.source, _macros(logged)) == (None, SHAKE)


@pytest.mark.parametrize("hit, amount, unit, protein", [
    (_hit(POWDER, "g", 30.0), 30, "g", 22.5),
    (_hit({"protein_g": 3.0, "carbs_g": 12.0, "fat_g": 1.0, "kcal": 70.0}, "g"), 300, "ml", 9.0),  # moist
])
def test_an_engine_row_that_fits_the_quantity_is_used(sources, hit, amount, unit, protein):
    sources(hit=hit)
    logged = _log("돌배분말", amount, unit, (4.0, 3.0, 1.5))
    assert (logged.source, logged.protein_g) == ("db", protein)


@NO_ESTIMATE
def test_without_an_estimate_the_dry_engine_row_still_answers(sources, estimate):
    sources(hit=_hit(POWDER, "g"))
    logged = _log("돌배분말", 300, "ml", estimate)
    assert (logged.source, logged.protein_g) == ("db", 225.0)


def test_a_row_per_100_ml_is_preferred_to_the_dry_table_row_and_the_estimate(sources):
    made = {"protein_g": 7.0, "carbs_g": 2.0, "fat_g": 0.5, "kcal": 41.0}
    sources(table={"돌배분말": POWDER}, hit=_hit(made, "ml"))
    logged = _log("돌배분말", 300, "ml", SHAKE)
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (21.0, 6.0, 1.5), 123.0)


def test_the_median_of_other_solid_dishes_does_not_step_in_for_the_dry_row(sources):
    median = {"basis": "g", "grams": 300.0, "amount": 300, "unit": "미리", **_scaled({**POWDER, "kcal": 140.0}, 300.0)}
    sources(table={"돌배분말": POWDER}, category=median)
    logged = _log("돌배분말", 300, "미리", SHAKE)
    assert (logged.source, _macros(logged)) == (None, SHAKE)


POWDER_LINE = {"kcal_100": 390.0, "protein_100": 75.0, "carbs_100": 10.0, "fat_100": 6.0, "unit_g": 30.0}


def test_a_dry_product_line_does_not_replace_a_light_estimate(sources):
    # 36 kcal in 300 ml reads as water-like, but 1170 kcal of powder is no better answer
    sources(family=POWDER_LINE)
    logged = _log("돌배분말", 300, "ml", (8.0, 1.0, 0.0))
    assert (logged.source, _macros(logged)) == (None, (8.0, 1.0, 0.0))


@pytest.mark.parametrize("amount, unit, estimate, protein", [
    (300, "ml", (0.0, 0.0, 0.0), 225.0), (30, "g", (0.5, 0.1, 0.0), 22.5), (1, "팩", (0.0, 0.0, 0.0), 22.5),
])
def test_a_product_line_still_answers_a_missing_or_weighed_estimate(sources, amount, unit, estimate, protein):
    sources(family=POWDER_LINE)
    logged = _log("돌배분말", amount, unit, estimate)
    assert (logged.source, logged.protein_g) == ("db", protein)


# ---------- a corrected quantity is converted once, in every spelling ----------

@pytest.fixture
def parse(sources, monkeypatch):
    """The public parser, with a stubbed model that answers with one item."""

    def run(text, name, amount, unit, estimate):
        protein, carbs, fat = estimate
        item = {"food_name": name, "amount": amount, "unit": unit, "protein_g": protein, "carbs_g": carbs, "fat_g": fat}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
        monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
        (logged,) = json.loads(dp.parse_diet_log(text))["items"]
        return logged

    return run


def _logged_macros(item):
    return item["protein_g"], item["carbs_g"], item["fat_g"]


@pytest.mark.parametrize("written, llm_unit, amount, unit", [
    ("300g", "g", 300, "g"), ("0.3kg", "g", 0.3, "kg"), ("0.3키로", "g", 0.3, "키로"), ("300그람", "g", 300, "그람"),
    ("300g", "그람", 300, "g"), ("300g", "근", 300, "g"),
    ("300ml", "ml", 300, "ml"), ("300미리", "ml", 300, "미리"), ("0.3리터", "ml", 0.3, "리터"),
])
def test_a_misread_measure_is_converted_to_the_written_one(parse, written, llm_unit, amount, unit):
    # the model read 600 (one 근); the user wrote half of it
    read = 1 if llm_unit == "근" else 600
    logged = parse(f"점심에 돌배범벅 {written} 먹었어", "돌배범벅", read, llm_unit, (40.0, 30.0, 24.0))
    assert (logged["amount"], logged["unit"], _logged_macros(logged)) == (amount, unit, (20.0, 15.0, 12.0))


@pytest.mark.parametrize("written, amount, unit", [
    ("0.6kg", 0.6, "kg"), ("0.6키로", 0.6, "키로"), ("600g", 600, "g"), ("600그람", 600, "그람"),
    ("0.6L", 0.6, "L"), ("600미리", 600, "미리"),
])
def test_a_measure_the_model_only_counted_keeps_its_macros(parse, written, amount, unit):
    logged = parse(f"점심에 돌배범벅 {written} 먹었어", "돌배범벅", 1, "그릇", (20.0, 15.0, 12.0))
    assert (logged["amount"], logged["unit"], _logged_macros(logged)) == (amount, unit, (20.0, 15.0, 12.0))


@pytest.mark.parametrize("amount, unit", [
    (600, "g"), (600, "그람"), (0.6, "kg"), (0.6, "키로"), (600, "미리"), (1, "근")])
def test_a_count_the_model_only_weighed_keeps_its_macros(parse, amount, unit):
    logged = parse("점심에 돌배범벅 1그릇 먹었어", "돌배범벅", amount, unit, (20.0, 15.0, 12.0))
    assert (logged["amount"], logged["unit"], _logged_macros(logged)) == (1, "그릇", (20.0, 15.0, 12.0))


@pytest.mark.parametrize("unit", ["g", "그람"])
def test_a_known_piece_weight_still_converts_the_models_weight(parse, unit):
    # 교자 1개 = 35 g is known: 4 pieces are 140 g, so macros made for 280 g are halved
    logged = parse("점심에 교자 4개 먹었어", "교자", 280, unit, (20.0, 40.0, 16.0))
    assert (logged["amount"], logged["unit"], _logged_macros(logged)) == (4, "개", (10.0, 20.0, 8.0))


def test_a_shake_through_the_public_parser(parse):
    logged = parse("운동하고 프로틴 300ml 마셨어", "프로틴", 300, "ml", SHAKE)
    assert (logged["amount"], logged["unit"], logged["source"], _logged_macros(logged)) == (300, "ml", None, SHAKE)
