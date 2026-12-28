"""A glass, bottle or can of a powder is the drink made from it, not that volume filled with the dry powder.

`test_quantity_basis_boundaries` has this rule for ml / L. 잔 / 병 / 캔 are the same kind of amount, only counted: 1잔 of a
per-100 g powder row is no 250 g of powder when the model's estimate is one scoop. Invented foods on stubbed sources.
The counterexamples (weights, scoops, cups, bowls, packs, labels, no estimate) must keep the answer they had.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser as dp

POWDER = {"protein_g": 75.0, "carbs_g": 10.0, "fat_g": 6.0, "kcal": 390.0}  # per 100 g
SHAKE = (24.0, 3.0, 1.5)  # the model's estimate: one scoop in water
LIGHT = (8.0, 1.0, 0.0)  # 36 kcal: water-like for a glass, still far nearer than a glass full of powder
CONTAINERS = [(1, "잔"), (1, "병"), (1, "캔"), (2, "잔"), (0.5, "병")]
NO_ESTIMATE = pytest.mark.parametrize("estimate", [(None, None, None), (0.0, 0.0, 0.0)], ids=["null", "zero"])


def _macros(item):
    return item.protein_g, item.carbs_g, item.fat_g


def _hit(per100, basis, grams):
    """An engine row with the very name, scaled to `grams`."""
    return {"matched_name": "돌배분말", "basis_unit": basis, "resolved_grams": grams,
            **{key: round(value * grams / 100.0, 1) for key, value in per100.items()}}


@pytest.fixture
def sources(monkeypatch):
    """Every nutrition source is off until a test sets it."""

    def configure(*, table=None, hit=None, category=None, family=None, label=None):
        engine = SimpleNamespace(available=True, search=lambda *_args, **_kwargs: dict(hit) if hit else None)
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "category_nutrition", lambda *_args, **_kwargs: dict(category) if category else None)
        monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: dict(label) if label else None)
        monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: dict(family) if family else None)
        for name, per100 in (table or {}).items():
            monkeypatch.setitem(dp._FOOD_PER_100G, name, per100)

    configure()
    return configure


def _item(name, amount, unit, estimate=(None, None, None), **fields):
    protein, carbs, fat = estimate
    return dp.DietParseItem(food_name=name, amount=amount, unit=unit, protein_g=protein, carbs_g=carbs, fat_g=fat, **fields)


def _log(*args, **fields):
    item = _item(*args, **fields)
    logged = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (logged.food_name, logged.amount, logged.unit) == (item.food_name, item.amount, item.unit)  # as the user wrote it
    return logged


# ---------- the made drink is not its volume in powder ----------

@pytest.mark.parametrize("amount, unit", CONTAINERS)
def test_a_container_of_the_drink_is_no_weight_of_the_dry_table_row(sources, amount, unit):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", amount, unit, SHAKE)
    assert (logged.source, _macros(logged), logged.kcal) == (None, SHAKE, None)


@pytest.mark.parametrize("unit", ["잔", "병"])
@pytest.mark.parametrize("name, estimate", [
    ("프로틴", SHAKE), ("웨이 프로틴", SHAKE), ("단백질 보충제", SHAKE), ("WPI", SHAKE), ("오트밀", (6.0, 27.0, 3.5))])
def test_the_shipped_dry_rows_follow_the_rule(sources, name, estimate, unit):
    logged = _log(name, 1, unit, estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


@pytest.mark.parametrize("amount, unit, grams", [(1, "잔", 250.0), (1, "병", 500.0), (1, "캔", 355.0)])
def test_a_dry_engine_row_does_not_replace_the_estimate(sources, amount, unit, grams):
    sources(hit=_hit(POWDER, "g", grams))
    logged = _log("돌배분말", amount, unit, SHAKE)
    assert (logged.source, _macros(logged)) == (None, SHAKE)


def test_an_estimate_of_only_kcal_is_not_replaced_by_the_dry_row(sources):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", 1, "잔", kcal=120.0)
    assert (logged.source, _macros(logged), logged.kcal) == (None, (None, None, None), 120.0)


@pytest.mark.parametrize("dry", [{"table": {"돌배분말": POWDER}}, {"hit": _hit(POWDER, "g", 250.0)}], ids=["table", "engine"])
def test_the_median_of_other_solid_dishes_does_not_step_in_for_the_dry_row(sources, dry):
    median = {"basis": "g", "grams": 250.0, "amount": 1, "unit": "잔",
              "kcal": 350.0, "protein_g": 10.0, "carbs_g": 50.0, "fat_g": 12.0}  # 140 kcal per 100 g
    sources(category=median, **dry)
    logged = _log("돌배분말", 1, "잔", SHAKE)
    assert (logged.source, _macros(logged)) == (None, SHAKE)


@pytest.mark.parametrize("dry", [{"table": {"돌배분말": POWDER}}, {"hit": _hit(POWDER, "g", 250.0)}], ids=["table", "engine"])
@pytest.mark.parametrize("amount, unit", [(1, "잔"), (250, "ml")])
def test_a_light_estimate_does_not_become_a_sugary_drink(sources, dry, amount, unit):
    # the density of a common soft drink (0.8 g protein, 9 g carbs) says nothing about a drink made from a known powder
    sources(**dry)
    logged = _log("돌배분말", amount, unit, LIGHT)
    assert (logged.source, _macros(logged)) == (None, LIGHT)


def _line(unit_g):
    return {"kcal_100": 390.0, "protein_100": 75.0, "carbs_100": 10.0, "fat_100": 6.0, "unit_g": unit_g}


def test_a_dry_product_line_does_not_fill_the_glass(sources):
    sources(family=_line(50.0))  # 돌배쉐이크 1잔 is known as 400 ml, which is no 400 g of the powder
    logged = _log("돌배쉐이크", 1, "잔", LIGHT)
    assert (logged.source, _macros(logged)) == (None, LIGHT)


# ---------- counterexamples: the amount really is the dry food, or a better source answers ----------

@pytest.mark.parametrize("amount, unit, protein", [
    (30, "g", 22.5), (30, "그람", 22.5), (0.03, "kg", 22.5), (1, "스쿱", 22.5), (2, "스쿱", 45.0), (1, "scoop", 22.5)])
def test_a_weight_or_scoop_still_uses_the_dry_row(sources, amount, unit, protein):
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", amount, unit, (10.0, 3.0, 1.5))
    assert (logged.source, logged.protein_g) == ("db", protein)


@NO_ESTIMATE
def test_without_an_estimate_the_dry_row_still_answers(sources, estimate):
    # as for 300 ml: there is nothing better to log, and no recipe is made up
    sources(table={"돌배분말": POWDER})
    logged = _log("돌배분말", 1, "잔", estimate)
    assert (logged.source, _macros(logged)) == ("db", (187.5, 25.0, 15.0))


@pytest.mark.parametrize("name, unit, protein", [
    ("오트밀", "컵", 13.5), ("돌배분말", "컵", 150.0), ("돌배분말", "그릇", 300.0), ("돌배분말", "인분", 150.0),
    ("돌배분말", "봉지", 75.0), ("돌배분말", "팩", 150.0)])
def test_a_cup_bowl_or_pack_may_hold_the_dry_food(sources, name, unit, protein):
    sources(table={"돌배분말": POWDER})
    logged = _log(name, 1, unit, (6.0, 10.0, 1.5))
    assert (logged.source, logged.protein_g) == ("db", protein)


@pytest.mark.parametrize("name, per100, unit, estimate, expected", [
    ("돌배청", {"protein_g": 0.0, "carbs_g": 80.0, "fat_g": 0.0}, "병", (0.0, 380.0, 0.0), (0.0, 400.0, 0.0)),  # agrees
    ("돌배죽", {"protein_g": 2.0, "carbs_g": 12.0, "fat_g": 1.0}, "병", (1.0, 8.0, 0.5), (10.0, 60.0, 5.0)),  # moist
])
def test_a_row_that_can_fill_the_container_still_answers(sources, name, per100, unit, estimate, expected):
    sources(table={name: per100})
    logged = _log(name, 1, unit, estimate)
    assert (logged.source, _macros(logged)) == ("db", expected)


def test_a_drink_row_per_100_ml_is_preferred_to_the_powder_and_the_estimate(sources):
    made = {"protein_g": 7.0, "carbs_g": 2.0, "fat_g": 0.5, "kcal": 41.0}
    sources(table={"돌배분말": POWDER}, hit=_hit(made, "ml", 250.0))
    logged = _log("돌배분말", 1, "잔", SHAKE)
    assert (logged.source, logged.protein_g, logged.kcal) == ("db", 17.5, 102.5)


def test_a_verified_label_still_comes_first(sources):
    sources(table={"돌배분말": POWDER}, label={"protein_g": 20.0, "carbs_g": 9.0, "fat_g": 2.5, "kcal": 140.0})
    logged = _log("돌배분말", 1, "병", SHAKE)
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (20.0, 9.0, 2.5), 140.0)


def test_one_package_of_a_dry_product_line_still_makes_the_glass(sources):
    sources(family=_line(30.0))  # 30 g of powder, not 250 g: that amount fits a glass
    logged = _log("돌배분말", 1, "잔", LIGHT)
    assert (logged.source, _macros(logged)) == ("db", (22.5, 3.0, 1.8))


def test_a_glass_and_a_scoop_in_one_log_are_judged_apart(sources):
    sources(table={"돌배분말": POWDER})
    items = [_item("돌배분말", 1, "잔", SHAKE), _item("돌배분말", 1, "스쿱", SHAKE), _item("오트밀", 1, "컵", (6.0, 10.0, 1.5))]
    logged = dp._enrich_macros(dp.ParsedDietLog(items=items)).items
    assert [(item.source, item.protein_g) for item in logged] == [(None, 24.0), ("db", 22.5), ("db", 13.5)]


# ---------- the public parser ----------

@pytest.fixture
def parse(sources, monkeypatch):
    def run(text, name, amount, unit, estimate):
        protein, carbs, fat = estimate
        item = {"food_name": name, "amount": amount, "unit": unit, "protein_g": protein, "carbs_g": carbs, "fat_g": fat}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
        monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
        (logged,) = json.loads(dp.parse_diet_log(text))["items"]
        return (logged["amount"], logged["unit"], logged["source"],
                (logged["protein_g"], logged["carbs_g"], logged["fat_g"]))

    return run


@pytest.mark.parametrize("written, llm_unit, unit", [("1잔", "잔", "잔"), ("한 잔", "glass", "잔"), ("1병", "병", "병"), ("1병", "bottle", "병")])
def test_a_shake_by_the_glass_through_the_public_parser(parse, written, llm_unit, unit):
    assert parse(f"운동하고 프로틴 {written} 마셨어", "프로틴", 1, llm_unit, SHAKE) == (1, unit, None, SHAKE)


@pytest.mark.parametrize("weighed, unit", [(30, "g"), (250, "ml")])
def test_a_glass_the_model_weighed_keeps_the_macros_of_that_weight(parse, weighed, unit):
    # 30 g of powder is denser than any drink, but it is what went into the glass
    scoop = (22.5, 3.0, 1.8)
    assert parse("운동하고 프로틴 1잔 마셨어", "프로틴", weighed, unit, scoop) == (1, "잔", None, scoop)


@pytest.mark.parametrize("scoops, scoop_unit, macros", [
    (1, "스쿱", (22.5, 3.0, 1.8)), (2, "스쿱", (45.0, 6.0, 3.6)), (1, "scoop", (22.5, 3.0, 1.8))])
@pytest.mark.parametrize("written, unit", [("1잔", "잔"), ("1병", "병")])
def test_a_glass_the_model_counted_in_scoops_is_not_filled_with_scoops(parse, written, unit, scoops, scoop_unit, macros):
    # a scoop is a weight of the powder too: "1잔" only renames that portion, it is no 250 g / 30 g = 8 scoops
    assert parse(f"운동하고 프로틴 {written} 마셨어", "프로틴", scoops, scoop_unit, macros) == (1, unit, None, macros)


@pytest.mark.parametrize("llm_unit", ["잔", "병"])
def test_a_written_scoop_the_model_read_as_a_glass_is_a_scoop(parse, llm_unit):
    assert parse("운동하고 프로틴 1스쿱 마셨어", "프로틴", 1, llm_unit, SHAKE) == (1, "스쿱", "db", (22.5, 3.0, 1.8))


@pytest.mark.parametrize("text, amount, unit", [
    ("운동하고 프로틴 30g 마셨어", 30, "g"), ("운동하고 프로틴 1스쿱 마셨어", 1, "스쿱"), ("운동하고 프로틴 30g 1잔 마셨어", 30, "g")])
def test_a_written_weight_or_scoop_of_powder_stays_exact(parse, text, amount, unit):
    assert parse(text, "프로틴", amount, unit, (20.0, 5.0, 2.0)) == (amount, unit, "db", (22.5, 3.0, 1.8))
