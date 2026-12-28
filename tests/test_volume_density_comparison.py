"""One volume, one nutrition: ml, cc, 미리 and 밀리리터 meet the same density checks.

A category median far denser than any drink is refused for a drink. That check used to know some spellings of a
volume only, so a sauce lost its nutrition in "ml" and kept it in "미리", while an unnamed drink was refused in "ml"
and logged as a dessert in "미리". Invented foods on a synthetic CSV; every rule comes with counterexamples.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

ML_SPELLINGS = ["ml", "mL", "cc", "밀리리터", "미리", "밀리", "씨씨", "㎖", "㏄", "milliliters"]
LITER_SPELLINGS = ["L", "리터", "ℓ", "liter"]
NOTHING = (None, None, None)

_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _volumes(ml):
    return [*((ml, unit) for unit in ML_SPELLINGS), *((ml / 1000, unit) for unit in LITER_SPELLINGS)]


def _rows(head, kcal, protein, carb, fat):
    return [{"name": f"{kind} {head}", "rep_name": head, "data_type": "음식", "major_category": "", "basis_value": "100",
             "basis_unit": "g", "kcal": kcal, "protein_g": protein, "carb_g": carb, "fat_g": fat, "embed_text": head}
            for kind in ("참깨", "흑임자", "딸기", "유자", "민트")]


def _macros(item):
    return item.protein_g, item.carbs_g, item.fat_g


@pytest.fixture
def no_products(monkeypatch):
    monkeypatch.setattr(dp, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(dp, name, lambda *_args, **_kwargs: None)


@pytest.fixture
def catalog(tmp_path, monkeypatch, no_products):
    """The real engine and the real category median over dense dressings, sauces and desserts, all per 100 g."""
    caches = (fe._dish_rows_by_rep, fe._dish_rows_by_suffix, fe._searchable_names, fr._food_name_vocab)
    path = tmp_path / "foods.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        rows = [*_rows("드레싱", 400, 1, 20, 35), *_rows("시럽", 300, 0, 75, 0), *_rows("스위트", 277, 4, 40, 11),
                *_rows("수프", 50, 1, 6, 2)]
        for number, row in enumerate(rows, start=1):
            writer.writerow({"food_id": f"V{number:03d}", **row})
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")
    for cache in caches:
        cache.cache_clear()
    engine = fe.FoodSearchEngine()
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    yield engine
    for cache in caches:
        cache.cache_clear()


def _log(name, amount, unit, estimate=NOTHING):
    protein, carbs, fat = estimate
    item = dp.DietParseItem(food_name=name, amount=amount, unit=unit, protein_g=protein, carbs_g=carbs, fat_g=fat)
    logged = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (logged.food_name, logged.amount, logged.unit) == (name, amount, unit)  # as the user wrote it
    return logged


# ---------- the category median, without an estimate ----------

@pytest.mark.parametrize("amount, unit", _volumes(30))
@pytest.mark.parametrize("name, macros, kcal", [("돌배드레싱", (0.3, 6.0, 10.5), 120.0), ("돌배시럽", (0.0, 22.5, 0.0), 90.0)])
def test_a_dense_sauce_has_the_same_nutrition_in_every_volume(catalog, name, macros, kcal, amount, unit):
    logged = _log(name, amount, unit)
    assert (logged.source, _macros(logged), logged.kcal) == ("db", macros, kcal)


@pytest.mark.parametrize("amount, unit", _volumes(190))
def test_a_drink_never_gets_a_dessert_density_however_its_volume_is_spelled(catalog, amount, unit):
    logged = _log("돌배언스위트", amount, unit)
    assert (logged.source, _macros(logged), logged.kcal) == (None, NOTHING, None)


@pytest.mark.parametrize("name", ["돌배라떼스위트", "커피스위트", "돌배라떼시럽"])
@pytest.mark.parametrize("amount, unit", [(200, "ml"), (200, "미리"), (200, "cc"), (200, "g"), (1, "잔"), (1, "컵")])
def test_a_name_that_says_drink_is_refused_in_every_unit(catalog, name, amount, unit):
    assert _log(name, amount, unit).source is None


@pytest.mark.parametrize("unit", ["잔", "캔", "병"])
def test_a_container_is_no_written_volume(catalog, unit):
    # nobody measured it: a generic 250-500 g of sauce stays refused as before
    assert _log("돌배드레싱", 1, unit).source is None


@pytest.mark.parametrize("amount, unit", [(30, "g"), (30, "그람"), (0.03, "kg"), (0.03, "키로"), (30000, "mg")])
def test_a_weight_uses_the_median_as_before(catalog, amount, unit):
    assert _macros(_log("돌배드레싱", amount, unit)) == (0.3, 6.0, 10.5)
    assert _log("돌배언스위트", amount, unit).kcal == 83.1


@pytest.mark.parametrize("amount, unit, kcal", [(1, "개", 277.0), (2, "조각", 554.0), (1, "큰술", 33.2)])
def test_a_count_uses_the_median_as_before(catalog, amount, unit, kcal):
    assert _log("돌배언스위트", amount, unit).kcal == pytest.approx(kcal)


@pytest.mark.parametrize("amount, unit", _volumes(200))
def test_a_thin_category_answers_for_every_volume(catalog, amount, unit):
    assert _log("돌배수프", amount, unit).kcal == 100.0


# ---------- with an estimate ----------

@pytest.mark.parametrize("amount, unit", _volumes(30))
def test_a_plausible_estimate_of_a_sauce_stands_in_every_volume(catalog, amount, unit):
    estimate = (0.2, 5.0, 9.0)
    logged = _log("돌배드레싱", amount, unit, estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


@pytest.mark.parametrize("amount, unit", _volumes(200))
@pytest.mark.parametrize("name", ["돌배우유", "돌배요구르트", "돌배쉐이크"])
def test_an_impossible_drink_estimate_is_corrected_in_every_volume(no_products, name, amount, unit):
    logged = _log(name, amount, unit, (10.0, 60.0, 60.0))
    assert (logged.source, logged.kcal) == ("db", 90.0)


# ---------- a product line ----------

BLOCK = {"kcal_100": 300.0, "protein_100": 10.0, "carbs_100": 40.0, "fat_100": 11.0, "unit_g": 12.0}


@pytest.mark.parametrize("amount, unit", [(200, "g"), (200, "그람"), (200, "gm"), (0.2, "kg"), (0.2, "키로"), *_volumes(200)])
def test_a_measured_product_line_is_scaled_alike_in_every_spelling(monkeypatch, no_products, amount, unit):
    monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: dict(BLOCK))
    logged = _log("돌배블록", amount, unit, (0.0, 0.0, 0.0))
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (20.0, 80.0, 22.0), 600.0)


def test_a_bowl_is_still_not_filled_with_the_dry_block(monkeypatch, no_products):
    monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: dict(BLOCK))
    assert _log("돌배블록", 1, "그릇", (0.0, 0.0, 0.0)).source is None


# ---------- through the public parser ----------

@pytest.fixture
def parse(monkeypatch, no_products):
    def run(text, *answer):
        """The one item logged. `answer`: the LLM's (name, amount, unit, macros); none when there is no LLM."""
        def get_llm(*_args, **_kwargs):
            if not answer:
                raise RuntimeError("stub: LLM unavailable")
            name, amount, unit, macros = answer
            result = dp.LLMDietLog(items=[dp.LLMDietItem.model_validate({
                "food_name": name, "eaten": True, "amount": amount, "unit": unit,
                **dict(zip(("protein_g", "carbs_g", "fat_g"), macros))})])
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: result)
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(dp, "get_llm", get_llm)
        item, = json.loads(dp.parse_diet_log(text))["items"]
        return item

    monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    return run


@pytest.mark.parametrize("space", ["", " "], ids=["attached", "spaced"])
@pytest.mark.parametrize("unit", ["ml", "cc", "미리", "밀리리터", "㎖"])
def test_a_logged_sauce_keeps_its_unit_and_nutrition(parse, catalog, unit, space):
    text = f"돌배드레싱 30{space}{unit} 먹었어"
    for item in (parse(text), parse(text, "돌배드레싱", 30, unit, NOTHING), parse(text, "돌배드레싱", 30, "ml", NOTHING)):
        assert (item["food_name"], item["amount"], item["kcal"], item["source"]) == ("돌배드레싱", 30, 120.0, "db")
        assert item["unit"] == unit


GLASS = (3.2, 4.7, 3.4)  # 100 ml of milk


@pytest.mark.parametrize("space", ["", " "], ids=["attached", "spaced"])
@pytest.mark.parametrize("written", ["ml", "ML", "미리", "cc", "밀리리터", "밀리", "씨씨", "㎖"])
def test_a_hundred_in_words_is_an_amount_the_user_wrote(parse, written, space):
    item = parse(f"우유 백{space}{written} 마셨어", "우유", 100, "ml", GLASS)
    assert (item["amount"], item["unit"]) == (100, "ml")
    assert (item["protein_g"], item["carbs_g"], item["fat_g"]) == GLASS


@pytest.mark.parametrize("written", ["g", "그램", "그람"])
def test_a_hundred_grams_in_words_is_an_amount_too(parse, written):
    item = parse(f"우유 백 {written} 마셨어", "우유", 100, "g", GLASS)
    assert (item["amount"], item["unit"], item["protein_g"]) == (100, "g", 3.2)


@pytest.mark.parametrize("unit", ["ml", "cc", "밀리리터", "미리", "g", "그램", "그람"])
def test_a_hundred_nobody_wrote_is_a_placeholder_in_every_spelling(parse, unit):
    item = parse("우유 마셨어", "우유", 100, unit, GLASS)
    assert item["amount"] is None
    assert (item["protein_g"], item["carbs_g"], item["fat_g"]) == (6.4, 9.4, 6.8)  # one 200 g serving


@pytest.mark.parametrize("text", ["백김치 먹었어", "백설기 먹었어", "백미밥 먹었어"])
def test_a_food_that_begins_with_the_syllable_is_no_hundred(parse, text):
    name = text.split()[0]
    assert parse(text, name, 100, "g", (1.0, 5.0, 0.2))["amount"] != 100
