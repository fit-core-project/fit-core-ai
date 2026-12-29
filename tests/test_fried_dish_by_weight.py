"""A weighed fried dish uses its row per 100 g when the row per 100 ml is the same recipe in a looser volume.

test_supported_basis_choice has the general rule: the g and ml rows of one name may be different recipes, and only an
estimate that bears a row out chooses it. Fried pieces hold air, so their two rows differ even for one recipe. That is
all this covers: another composition, category or unit still needs the estimate.

Invented foods on synthetic rows; the last test takes every expected value from the shipped catalog.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

DISH, FRIED = "음식", "튀김류"
NAME = "돌버섯튀김"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]
_MACROS = ("protein_g", "carb_g", "fat_g")


def _row(kcal, protein, carb, fat, basis="g", category=FRIED):
    return {"name": NAME, "rep_name": NAME, "data_type": DISH, "major_category": category, "basis_value": "100",
            "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb, "fat_g": fat, "embed_text": NAME}


BY_WEIGHT = (240, 4, 28, 12.4)
BY_VOLUME = (144, 2.4, 16.8, 7.4)  # 0.6 of it: the same recipe
WEIGHED_300 = (12.0, 84.0, 37.2)
NO_ESTIMATE = {}


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(*rows):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"F{number:03d}", **row})
        _clear_caches()
        return fe.FoodSearchEngine()

    yield build
    _clear_caches()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("amount, unit, written", [
    (300, "g", f"점심에 {NAME} 300g 먹었어"), (300, "g", f"점심에 {NAME}300g 먹었어"), (0.3, "kg", f"점심에 {NAME} 0.3kg 먹었어"),
])
@pytest.mark.parametrize("estimate", [(7.2, 50.4, 22.2), (20.0, 60.0, 50.0), (None, None, None)],
                         ids=["like the other row", "like neither", "none"])
def test_a_written_weight_is_logged_from_the_row_by_weight(make_engine, monkeypatch, reverse, amount, unit, written, estimate):
    rows = [_row(*BY_WEIGHT), _row(*BY_VOLUME, basis="ml")]
    engine = make_engine(*(rows[::-1] if reverse else rows))
    item = {"food_name": NAME, "amount": amount, "unit": unit, **dict(zip(("protein_g", "carbs_g", "fat_g"), estimate))}
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    (logged,) = json.loads(dp.parse_diet_log(written))["items"]
    assert (logged["food_name"], logged["amount"], logged["unit"], logged["source"]) == (NAME, amount, unit, "db")
    assert (logged["protein_g"], logged["carbs_g"], logged["fat_g"]) == WEIGHED_300
    assert logged["kcal"] == 720.0


@pytest.mark.parametrize("amount, unit", [
    (300, "ml"), (0.3, "L"),  # a volume of fried pieces
    (3, "개"), (1, "접시"), (1, "인분"), (0.5, "근"), (300, None), (None, "g"),  # no weight the user gave
])
def test_nothing_but_a_weight_is_taken_from_the_row_by_weight(make_engine, amount, unit):
    engine = make_engine(_row(*BY_WEIGHT), _row(*BY_VOLUME, basis="ml"))
    assert engine.measured_nutrition(NAME, amount, unit, NO_ESTIMATE) is None


@pytest.mark.parametrize("rows", [
    [_row(*BY_WEIGHT), _row(144, 14, 12, 4.4, "ml")],  # the energy comes from other macros
    [_row(*BY_VOLUME), _row(*BY_WEIGHT, "ml")],  # a volume cannot hold more of it than the weight
    [_row(*BY_WEIGHT, category="찌개 및 전골류"), _row(*BY_VOLUME, "ml", "찌개 및 전골류")],  # may be more water
    [_row(*BY_WEIGHT), _row(*BY_VOLUME, "ml", "")],  # one row is not known to be fried
    [_row(*BY_WEIGHT), _row(144, 2.4, "", "", "ml")],  # a row that cannot be compared
    [_row(*BY_WEIGHT), _row(*BY_WEIGHT), _row(*BY_VOLUME, "ml")],  # not one measured row
], ids=["other macros", "richer by volume", "stew", "category", "incomplete", "twice"])
def test_rows_that_are_not_one_fried_recipe_still_need_the_estimate(make_engine, rows):
    for ordered in (rows, rows[::-1]):
        assert make_engine(*ordered).measured_nutrition(NAME, 300, "g", NO_ESTIMATE) is None


def test_catalog_a_weighed_fried_dish_has_the_values_of_its_own_row_or_none(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")
    _clear_caches()
    engine, by_name = fe.FoodSearchEngine(), {}
    with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            by_name.setdefault(row["name"], []).append(row)
    answered = 0
    for name, rows in by_name.items():
        hit = engine.measured_nutrition(name, 300, "g", NO_ESTIMATE) if len(rows) == 2 else None
        if hit is None:
            continue
        answered += 1
        (row,) = [row for row in rows if row["basis_unit"] == "g"]
        assert {row["major_category"] for row in rows} == {FRIED}
        assert (hit["basis_unit"], hit["resolved_grams"]) == ("g", 300.0)
        assert [hit["protein_g"], hit["carbs_g"], hit["fat_g"]] == [round(float(row[key]) * 3, 1) for key in _MACROS]
    assert answered > 0
