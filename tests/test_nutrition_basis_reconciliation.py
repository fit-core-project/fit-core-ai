"""A logged item gets its macros from one source, measured on the basis the user logged.

Either the DB row (its unit basis and cooking state fit the item, and it states every macro) or the
model's own estimate, whole. Invented foods on synthetic rows, plus the shipped public catalog.
Each rule comes with counterexamples: items that must keep using the DB, or keep an unknown.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", *, kcal=100.0, protein=5.0, carb=10.0, fat=3.0, basis="g", data_type=DISH, category=""):
    """A CSV row per 100 g / ml; "" leaves a value blank."""
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _raw(name, rep, **values):
    return _row(name, rep, data_type=RAW, category="버섯류", **values)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; `nearest` names the row a vector index would return."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, nearest=None):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"B{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if nearest:
            document = engine._canonical_index.lookup_name(nearest).to_document()
            engine._vector_store = SimpleNamespace(
                similarity_search_with_score=lambda *_args, **_kwargs: [(document, 0.05)])
        return engine

    yield build
    _clear_caches()


@pytest.fixture
def log_item(monkeypatch):
    """One item with a model estimate (protein, carbs, fat) through the diet log's macro step."""

    def run(engine, food_name, amount, unit, estimate=(None, None, None), **fields):
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: None)
        protein, carbs, fat = estimate
        item = dp.DietParseItem(food_name=food_name, amount=amount, unit=unit,
                                protein_g=protein, carbs_g=carbs, fat_g=fat, **fields)
        logged = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
        assert (logged.food_name, logged.amount, logged.unit) == (food_name, amount, unit)  # as the user wrote it
        return logged

    return run


def _macros(item):
    return item.protein_g, item.carbs_g, item.fat_g


def _stub_engine(**hit):
    """An engine whose search always answers with this row, already scaled."""
    return SimpleNamespace(available=True, search=lambda *_args, **_kwargs: dict(hit))


ESTIMATE = (20.0, 15.0, 12.0)
WEIGHTS = [(300, "g"), (300, "그램"), (300, "그람"), (0.3, "kg"), (0.3, "키로"), (0.5, "근")]
VOLUMES = [(300, "ml"), (300, "cc"), (300, "미리"), (300, "밀리리터"), (0.3, "L"), (0.3, "리터")]


# ---------- the unit basis, however the unit is spelled ----------

@pytest.mark.parametrize("basis, portions", [("ml", WEIGHTS), ("g", VOLUMES)], ids=["weighed", "poured"])
def test_every_spelling_of_a_unit_meets_the_same_basis_rule(make_engine, log_item, basis, portions):
    # the row is known by another name (its note), and only per 100 of the other basis
    engine = make_engine([_row("돌버섯국(돌버섯탕)", kcal=40, protein=3, carb=4, fat=1.5, basis=basis)])
    for amount, unit in portions:
        logged = log_item(engine, "돌버섯국", amount, unit, ESTIMATE)
        assert (logged.source, _macros(logged)) == (None, ESTIMATE), unit


@pytest.mark.parametrize("basis, portions", [("g", WEIGHTS), ("ml", VOLUMES)], ids=["weighed", "poured"])
def test_a_row_of_the_logged_basis_is_scaled_alike_for_every_spelling(make_engine, log_item, basis, portions):
    engine = make_engine([_row("돌버섯국(돌버섯탕)", kcal=40, protein=3, carb=4, fat=1.5, basis=basis)])
    for amount, unit in portions:
        logged = log_item(engine, "돌버섯국", amount, unit, ESTIMATE)
        assert (logged.source, _macros(logged), logged.kcal) == ("db", (9.0, 12.0, 4.5), 120.0), unit


@pytest.mark.parametrize("amount, unit", [(300, "g"), (0.3, "kg"), (300, "ml"), (300, "cc")])
def test_a_row_with_the_very_name_answers_in_either_basis(make_engine, log_item, amount, unit):
    engine = make_engine([_row("돌버섯국", kcal=40, protein=3, carb=4, fat=1.5, basis="ml")])
    logged = log_item(engine, "돌버섯국", amount, unit, ESTIMATE)
    assert (logged.source, _macros(logged)) == ("db", (9.0, 12.0, 4.5))


@pytest.mark.parametrize("amount, unit", [(1, "그릇"), (2, "인분")])
def test_a_counted_serving_is_not_a_weight_and_still_uses_the_row(make_engine, log_item, amount, unit):
    engine = make_engine([_row("돌버섯국(돌버섯탕)", kcal=40, protein=3, carb=4, fat=1.5, basis="ml")])
    assert log_item(engine, "돌버섯국", amount, unit, ESTIMATE).source == "db"


# ---------- the category median obeys the same basis rule ----------

_LATTES = [_row(f"커피 {kind} 라떼", "커피", kcal=90, protein=1, carb=15, fat=3, basis="ml")
           for kind in ("고구마", "녹차", "딸기", "흑임자", "민트")]
_SOUPS = [_row(f"{kind} 수프", "수프", kcal=kcal, protein=1, carb=6, fat=2)
          for kind, kcal in (("감자", 50), ("양파", 45), ("당근", 48), ("호박", 52), ("버섯", 47))]


@pytest.mark.parametrize("rows, name, amount, unit", [
    (_LATTES, "돌배라떼", 250, "g"), (_LATTES, "돌배라떼", 0.25, "kg"),
    (_SOUPS, "돌배수프", 250, "ml"), (_SOUPS, "돌배수프", 250, "cc"),
])
def test_other_dishes_of_the_other_basis_do_not_replace_an_estimate(make_engine, log_item, rows, name, amount, unit):
    estimate = (6.0, 20.0, 5.0)
    logged = log_item(make_engine(rows), name, amount, unit, estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


@pytest.mark.parametrize("rows, name, unit, expected", [
    (_LATTES, "돌배라떼", "ml", (2.5, 37.5, 7.5)), (_SOUPS, "돌배수프", "g", (2.5, 15.0, 5.0)),
])
def test_the_category_median_still_answers_in_its_own_basis(make_engine, log_item, rows, name, unit, expected):
    logged = log_item(make_engine(rows), name, 250, unit, (6.0, 20.0, 5.0))
    assert (logged.source, _macros(logged)) == ("db", expected)


# ---------- 0 / 0 / 0 is how the model says "no data" ----------

@pytest.mark.parametrize("estimate", [(None, None, None), (0.0, 0.0, 0.0)], ids=["null", "zero"])
def test_without_an_estimate_the_other_basis_is_better_than_nothing(make_engine, log_item, estimate):
    named = make_engine([_row("돌버섯국(돌버섯탕)", kcal=40, protein=3, carb=4, fat=1.5, basis="ml")])
    assert _macros(log_item(named, "돌버섯국", 300, "g", estimate)) == (9.0, 12.0, 4.5)
    assert _macros(log_item(make_engine(_LATTES), "돌배라떼", 200, "g", estimate)) == (2.0, 30.0, 6.0)


def test_a_drink_that_has_no_calories_keeps_its_zero(log_item):
    engine = _stub_engine(matched_name="차 돌배보리차 가당", basis_unit="ml", protein_g=0.3, carbs_g=20.0, fat_g=0.0, kcal=81.0)
    logged = log_item(engine, "보리차", 300, "g", (0.0, 0.0, 0.0))
    assert (logged.source, _macros(logged)) == (None, (0.0, 0.0, 0.0))


# ---------- raw, dried and cooked weigh differently ----------

_FRESH = _raw("돌버섯 재배 생것", "돌버섯", kcal=22, protein=2.7, carb=7.4, fat=0.4)
_DRIED = _raw("돌버섯 재배 말린것", "돌버섯", kcal=180, protein=21.4, carb=62.9, fat=2.5)
_BOILED = _raw("돌버섯 재배 삶은것", "돌버섯", kcal=20, protein=2.5, carb=6.9, fat=0.3)
_SOAKED = _raw("돌버섯 재배 말린것을 삶은것", "돌버섯", kcal=27, protein=2.9, carb=9.7, fat=0.4)


@pytest.mark.parametrize("row, name", [
    (_FRESH, "말린 돌버섯"), (_FRESH, "말린돌버섯"), (_FRESH, "건돌버섯"), (_FRESH, "마른 돌버섯"), (_FRESH, "돌버섯 말린것"),
    (_FRESH, "삶은 돌버섯"), (_FRESH, "군돌버섯"), (_FRESH, "튀긴 돌버섯"),
    (_DRIED, "삶은 돌버섯"), (_DRIED, "생돌버섯"), (_DRIED, "생 돌버섯"),
    (_BOILED, "생돌버섯"), (_BOILED, "튀긴 돌버섯"), (_BOILED, "볶은 돌버섯"), (_SOAKED, "말린 돌버섯"),
])
def test_a_row_in_another_state_does_not_replace_an_estimate(make_engine, log_item, row, name):
    estimate = (6.0, 18.0, 0.8)
    logged = log_item(make_engine([row], nearest=row["name"]), name, 30, "g", estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


@pytest.mark.parametrize("row, name, protein", [
    (_FRESH, "돌버섯", 2.7), (_FRESH, "생돌버섯", 2.7), (_FRESH, "생 돌버섯", 2.7),
    (_DRIED, "건돌버섯", 21.4), (_DRIED, "말린 돌버섯", 21.4),
    (_BOILED, "삶은 돌버섯", 2.5), (_SOAKED, "삶은 돌버섯", 2.9),
    (_BOILED, "데친 돌버섯", 2.5), (_BOILED, "찐 돌버섯", 2.5),  # heat and water only: the same kind of weight
    (_BOILED, "건강돌버섯", 2.5),  # healthy, not dried
])
def test_a_row_in_the_logged_or_no_named_state_is_used(make_engine, log_item, row, name, protein):
    logged = log_item(make_engine([row], nearest=row["name"]), name, 100, "g", (6.0, 18.0, 0.8))
    assert (logged.source, logged.protein_g) == ("db", protein)


@pytest.mark.parametrize("name, matched", [
    ("생강", "생강 말린것"), ("생강차", "생강차 생강 말린것"), ("군소", "군소류 군소 육 데친것 대표 평균"),
    ("날치알", "날치알 삶은것"), ("건빵", "건빵 보리 구운것"),
])
def test_a_first_syllable_of_the_foods_own_name_is_no_state(log_item, name, matched):
    engine = _stub_engine(matched_name=matched, basis_unit="g", protein_g=4.0, carbs_g=9.0, fat_g=1.0, kcal=61.0)
    assert log_item(engine, name, 100, "g", (2.0, 5.0, 1.0)).source == "db"


# ---------- one source for all macros ----------

def test_a_row_with_blank_macros_does_not_erase_a_whole_estimate(make_engine, log_item):
    row = _row("돌배조림", kcal=90, protein=7, carb="", fat="")
    logged = log_item(make_engine([row], nearest="돌배조림"), "돌배조림", 100, "g", (8.0, 5.0, 4.0))
    assert (logged.source, _macros(logged), logged.kcal) == (None, (8.0, 5.0, 4.0), None)


@pytest.mark.parametrize("estimate", [(None, None, None), (8.0, None, None), (0.0, 0.0, 0.0)],
                         ids=["null", "partial", "zero"])
def test_a_blank_macro_stays_unknown_and_is_never_filled_in(make_engine, log_item, estimate):
    row = _row("돌배조림", kcal=90, protein=7, carb="", fat="")
    logged = log_item(make_engine([row], nearest="돌배조림"), "돌배조림", 200, "g", estimate)
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (14.0, None, None), 180.0)


def test_table_macros_do_not_keep_the_kcal_of_the_estimate(log_item):
    logged = log_item(None, "닭가슴살", 200, "g", (40.0, 5.0, 3.0), kcal=207.0)
    assert (logged.source, _macros(logged), logged.kcal) == ("db", (62.0, 0.0, 7.2), None)  # the backend sums 4/4/9


def test_a_table_label_with_its_own_kcal_keeps_it(log_item):
    logged = log_item(None, "소주", 100, "ml", (0.0, 0.0, 0.0), kcal=5.0)
    assert (logged.source, logged.kcal) == ("db", 113.0)  # alcohol: no macro explains it


# ---------- a volume does not make a food a drink ----------

@pytest.mark.parametrize("name, amount, unit, estimate", [
    ("돌배씨오일", 15, "ml", (0.0, 0.0, 13.8)), ("돌배씨오일", 15, "cc", (0.0, 0.0, 13.8)),
    ("돌배드레싱", 30, "ml", (0.3, 4.0, 9.0)), ("돌배조청", 0.02, "L", (0.0, 16.0, 0.0)),
])
def test_a_dense_food_measured_by_volume_keeps_its_estimate(log_item, name, amount, unit, estimate):
    logged = log_item(None, name, amount, unit, estimate)
    assert (logged.source, _macros(logged)) == (None, estimate)


@pytest.mark.parametrize("name, amount, unit", [
    ("돌배쉐이크", 200, "ml"), ("돌배음료", 0.2, "L"), ("돌배우유", 200, "ml"), ("돌배언스위트", 1, "잔"), ("돌배언스위트", 1, "캔"),
])
def test_a_drink_too_dense_for_one_is_still_corrected(log_item, name, amount, unit):
    logged = log_item(None, name, amount, unit, (10.0, 60.0, 60.0))
    assert logged.source == "db"
    assert logged.kcal < 200


def test_an_impossible_volume_estimate_is_still_dropped(log_item):
    # 10 ml cannot hold 40 g of fat: per-100 values, converted to the logged portion
    assert _macros(log_item(None, "돌배씨오일", 10, "ml", (0.0, 0.0, 92.0))) == (0.0, 0.0, 9.2)


# ---------- the shipped catalog and the public entry point ----------

@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        yield fe.FoodSearchEngine()
    _clear_caches()


def test_catalog_row_by_volume_treats_every_weight_alike(catalog, log_item):
    # 섞어찌개(모듬찌개) was measured per 100 ml only
    assert {(logged.source, _macros(logged)) for logged in (
        log_item(catalog, "섞어찌개", amount, unit, ESTIMATE) for amount, unit in WEIGHTS)} == {(None, ESTIMATE)}
    assert log_item(catalog, "섞어찌개", 0.3, "L", ESTIMATE).protein_g == pytest.approx(8.1)


@pytest.mark.parametrize("amount, unit, source, protein", [(0.3, "kg", None, 20.0), (0.3, "L", "db", 8.1)])
def test_a_weighed_stew_through_the_public_parser(catalog, monkeypatch, amount, unit, source, protein):
    item = {"food_name": "섞어찌개", "amount": amount, "unit": unit, "protein_g": 20.0, "carbs_g": 15.0, "fat_g": 12.0}
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(dp, "get_food_engine", lambda: catalog)
    (logged,) = json.loads(dp.parse_diet_log(f"점심에 섞어찌개 {amount}{unit} 먹었어"))["items"]
    assert (logged["amount"], logged["unit"], logged["source"]) == (amount, unit, source)
    assert logged["protein_g"] == pytest.approx(protein)
