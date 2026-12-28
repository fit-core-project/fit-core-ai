"""Two recipes share one name, one measured per 100 g and one per 100 ml. Which of them was eaten?

The unit the user wrote does not tell: a stew is weighed or poured whatever is in it. A row replaces the model's
estimate only when that estimate, made without the table, bears the row out: it agrees with every value of it and is
clearly another dish than the other row. In every other case the estimate stands, with or without a vector index.

Invented foods on synthetic rows, through the public parser with a stubbed model.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

DISH = "음식"
STEW = "돌버섯찌개"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name=STEW, rep="", *, kcal, protein, carb, fat, basis="g", per=100, data_type=DISH):
    """A CSV row per `per` g / ml; "" leaves a value blank."""
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": "",
            "basis_value": str(per), "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


RICH = {"kcal": 150, "protein": 12, "carb": 12, "fat": 6}
THIN = {"kcal": 60, "protein": 2, "carb": 9, "fat": 1.8}
BY_WEIGHT, BY_VOLUME = _row(**RICH), _row(**THIN, basis="ml")
# the model's numbers for 300 g / ml of either recipe, close to the row but not taken from it
LIKE_RICH, LIKE_THIN = (35.0, 37.0, 18.5), (6.3, 26.0, 5.6)
RICH_300, THIN_300 = (36.0, 36.0, 18.0), (6.0, 27.0, 5.4)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; `indexed` adds a vector index that returns every row, in CSV order."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, indexed=False):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"S{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if indexed:
            index = engine._canonical_index
            found = [(record.to_document(), 0.05) for name in dict.fromkeys(row["name"] for row in rows)
                     for record in index.lookup(name, limit=None) if record.metadata["name"] == name]
            engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)
        return engine

    yield build
    _clear_caches()


@pytest.fixture
def log(monkeypatch):
    """What the public parser logs for a text, given the model's item: (source, (protein, carbs, fat))."""

    def run(engine, amount, unit, estimate, *, text=None, name=STEW, **fields):
        protein, carbs, fat = estimate
        item = {"food_name": name, "amount": amount, "unit": unit, "protein_g": protein, "carbs_g": carbs,
                "fat_g": fat, **fields}
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
        monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: None)
        (logged,) = json.loads(dp.parse_diet_log(text or f"점심에 {name} {amount}{unit} 먹었어"))["items"]
        spelled = {"그램": "g"}.get(unit, unit)  # the parser's own spelling of what it read in the text
        assert (logged["food_name"], logged["amount"], logged["unit"]) == (name, amount, spelled)
        return logged["source"], (logged["protein_g"], logged["carbs_g"], logged["fat_g"])

    return run


both_ways = pytest.mark.parametrize("indexed", [False, True], ids=["csv", "vector"])


# ---------- the estimate bears one recipe out ----------

@both_ways
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("amount, unit, estimate, expected", [
    (300, "g", LIKE_RICH, RICH_300), (0.3, "kg", LIKE_RICH, RICH_300), (300, "그램", LIKE_RICH, RICH_300),
    (300, "ml", LIKE_THIN, THIN_300), (0.3, "L", LIKE_THIN, THIN_300), (300, "cc", LIKE_THIN, THIN_300),
])
def test_a_supported_row_is_scaled_to_the_measured_portion(make_engine, log, indexed, reverse, amount, unit, estimate, expected):
    rows = [BY_WEIGHT, BY_VOLUME]
    engine = make_engine(rows[::-1] if reverse else rows, indexed)
    assert log(engine, amount, unit, estimate) == ("db", expected)


@both_ways
def test_rows_are_compared_per_the_same_amount(make_engine, log, indexed):
    half = {key: value / 2 for key, value in RICH.items()}
    engine = make_engine([_row(**half, per=50), BY_VOLUME], indexed)
    assert log(engine, 300, "g", LIKE_RICH) == ("db", RICH_300)


# ---------- the unit alone does not tell the recipe ----------

@both_ways
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("unit, estimate", [
    ("g", LIKE_THIN), ("ml", LIKE_RICH),  # the other recipe, weighed or poured
    ("g", (21.0, 31.5, 12.0)), ("ml", (21.0, 31.5, 12.0)),  # between the two
    ("g", (75.0, 15.0, 45.0)), ("ml", (0.6, 3.0, 5.0)),  # beyond both
    ("g", (9.0, 69.0, 15.0)),  # the energy of the row, from other macros
    ("g", (24.0, 36.0, 23.4)),  # as above, by one macro only: 8 g of protein per 100 g is not 12 g
    ("g", (12.0, 12.0, 6.0)),  # the row's values per 100 g, given for 300 g
])
def test_an_estimate_that_does_not_fit_the_row_stands(make_engine, log, indexed, reverse, unit, estimate):
    rows = [BY_WEIGHT, BY_VOLUME]
    engine = make_engine(rows[::-1] if reverse else rows, indexed)
    assert log(engine, 300, unit, estimate) == (None, estimate)


@both_ways
@pytest.mark.parametrize("by_weight, by_volume, amount, estimate", [
    # one composition at two close densities: the estimate fits both
    (RICH, {"kcal": 125, "protein": 10, "carb": 10, "fat": 5}, 300, RICH_300),
    # two thin soups: within a gram of one, but not much further from the other
    ({"kcal": 30, "protein": 1, "carb": 4.25, "fat": 1}, {"kcal": 30, "protein": 3.4, "carb": 1.85, "fat": 1},
     200, (3.8, 6.7, 2.0)),
])
def test_an_estimate_near_both_recipes_stands(make_engine, log, indexed, by_weight, by_volume, amount, estimate):
    engine = make_engine([_row(**by_weight), _row(**by_volume, basis="ml")], indexed)
    assert log(engine, amount, "g", estimate) == (None, estimate)


@both_ways
@pytest.mark.parametrize("estimate, kcal", [
    ((36.0, None, None), None), ((None, 36.0, 18.0), None), ((-0.5, 36.0, 18.0), None),
    (LIKE_RICH, 200.0),  # its own energy belongs to another dish
])
def test_an_incomplete_or_impossible_estimate_supports_nothing(make_engine, log, indexed, estimate, kcal):
    source, macros = log(make_engine([BY_WEIGHT, BY_VOLUME], indexed), 300, "g", estimate, kcal=kcal)
    assert (source, macros) == (None, estimate)


_NULL, _ZERO = (None, None, None), (0.0, 0.0, 0.0)


@pytest.mark.parametrize("unit, estimate, expected", [
    ("g", _NULL, (None, _NULL)), ("ml", _NULL, (None, _NULL)), ("g", _ZERO, (None, _ZERO)),
    # 0 kcal poured is replaced by the density of a common drink, as for any food without a row; not by THIN_300
    ("ml", _ZERO, ("db", (2.4, 27.0, 1.8))),
])
def test_without_an_estimate_nothing_supports_a_recipe(make_engine, log, unit, estimate, expected):
    assert log(make_engine([BY_WEIGHT, BY_VOLUME]), 300, unit, estimate) == expected


def test_without_an_estimate_the_vector_search_still_answers(make_engine, log):
    # as ever: there is no estimate to protect, and the fallback is better than nothing
    assert log(make_engine([BY_WEIGHT, BY_VOLUME], indexed=True), 300, "g", (None, None, None)) == ("db", RICH_300)


# ---------- the portion or the food is not the user's own word ----------

@both_ways
@pytest.mark.parametrize("amount, unit, text", [
    (1, "그릇", None), (2, "인분", None), (0.5, "근", None),
])
def test_a_portion_that_was_not_measured_keeps_its_estimate(make_engine, log, indexed, amount, unit, text):
    assert log(make_engine([BY_WEIGHT, BY_VOLUME], indexed), amount, unit, LIKE_RICH, text=text) == (None, LIKE_RICH)


@both_ways
@pytest.mark.parametrize("said", ["두부 빼고", "건더기만", "국물 없이", "치즈 추가해서", "(매운맛)", "말린 거"])
def test_a_changed_recipe_keeps_its_estimate(make_engine, log, indexed, said):
    engine = make_engine([BY_WEIGHT, BY_VOLUME], indexed)
    assert log(engine, 300, "g", LIKE_RICH, text=f"점심에 {STEW} 300g {said} 먹었어") == (None, LIKE_RICH)


# ---------- the rows do not say what the name is ----------

_BLANK = {"kcal": 60, "protein": 2, "carb": "", "fat": ""}


@both_ways
@pytest.mark.parametrize("rows", [
    [BY_WEIGHT, BY_WEIGHT, BY_VOLUME],  # not one measured row, even if both say the same
    [BY_WEIGHT, _row(kcal=150, protein=3, carb=27, fat=3.3), BY_VOLUME],
    [BY_WEIGHT, BY_VOLUME, _row(kcal=300, protein=5, carb=40, fat=13, basis="ml")],  # three recipes
    [_row(**{**RICH, "fat": ""}), BY_VOLUME],  # the measured row is incomplete
    [BY_WEIGHT, _row(**_BLANK, basis="ml")],  # the other one is: it cannot be ruled out
    [BY_WEIGHT, _row(**{**THIN, "kcal": 251}, basis="ml")],  # kJ
    [BY_WEIGHT, _row(rep="돌버섯", **THIN, basis="ml")],  # another family
    [BY_WEIGHT, _row(**THIN, basis="ml", data_type="원재료성 식품")],
], ids=["same twice", "twice", "three", "incomplete", "other incomplete", "impossible", "family", "ingredient"])
def test_unclear_rows_leave_the_estimate(make_engine, log, indexed, rows):
    for ordered in (rows, rows[::-1]):
        assert log(make_engine(ordered, indexed), 300, "g", LIKE_RICH) == (None, LIKE_RICH)


def test_a_dish_found_under_its_category_is_not_chosen_by_the_unit_either(make_engine, log):
    rows = [_row("조림 돌배조림", "조림", **RICH), _row("조림 돌배조림", "조림", **THIN, basis="ml")]
    assert log(make_engine(rows), 300, "g", LIKE_THIN, name="돌배조림") == (None, LIKE_THIN)


# ---------- what stays as it was ----------

@both_ways
def test_rows_that_agree_in_both_units_still_answer(make_engine, log, indexed):
    engine = make_engine([BY_WEIGHT, _row(kcal=145, protein=11.6, carb=11.6, fat=5.8, basis="ml")], indexed)
    assert log(engine, 300, "g", LIKE_THIN) == ("db", RICH_300)


@both_ways
def test_a_recipe_named_in_full_keeps_its_own_row(make_engine, log, indexed):
    named = _row(f"{STEW} 들깨", STEW, kcal=100, protein=6, carb=10, fat=4)
    engine = make_engine([BY_WEIGHT, BY_VOLUME, named], indexed)
    assert log(engine, 300, "g", LIKE_THIN, name=f"{STEW} 들깨") == ("db", (18.0, 30.0, 12.0))


def test_a_product_label_comes_first(make_engine, log, monkeypatch):
    label = {"protein_g": 9.0, "carbs_g": 8.0, "fat_g": 7.0, "kcal": 131.0}
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: label)
    assert log(make_engine([BY_WEIGHT, BY_VOLUME]), 300, "g", LIKE_RICH) == ("db", (9.0, 8.0, 7.0))
