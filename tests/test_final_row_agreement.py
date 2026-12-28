"""The row that is finally logged is still the one the user named: the logged basis and the stated preparation.

After the ranking picked a row, three steps may still exchange it: the g / ml preference, the median-density row
and the cooked sibling of a dried row. None of them may leave the logged basis, or the state the user told, while
a trustworthy row of the same name has it. Conflicting recipes and incomplete rows are never swapped in.
Invented foods on synthetic rows, with a fake vector index and with the CSV alone, plus the shipped catalog.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", *, kcal=100.0, protein=5.0, carb=10.0, fat=3.0, basis="g", data_type=DISH, category=""):
    """A CSV row per 100 g / ml; "" leaves a value blank."""
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _raw(name, rep, category="두류", **values):
    return _row(name, rep, data_type=RAW, category=category, **values)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_of(engine, *wanted):
    """A vector index that returns these (name, basis) rows for every query, the closest one first."""
    found = []
    for rank, (name, basis) in enumerate(wanted):
        record = next(r for r in engine._canonical_index.lookup(name, limit=None)
                      if (r.metadata["name"], r.metadata["basis_unit"]) == (name, basis))
        found.append((record.to_document(), 0.05 + rank / 100))
    return SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; `nearest` are the rows a vector index returns (none: the CSV alone)."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, *nearest):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"F{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if nearest:
            engine._vector_store = _index_of(engine, *nearest)
        return engine

    yield build
    _clear_caches()


def _picked(hit):
    return hit and (hit["matched_name"], hit["basis_unit"], hit["kcal"])


# ---------- the logged basis: the row of the same name was cut off before the g / ml preference ----------

def _soup_rows(found, other, **other_values):
    """A soup measured on two bases behind enough variants to fill the top hits of a lookup by its name."""
    variants = [_row(f"돌배탕 {kind}", "돌배탕", basis=found) for kind in ("산골", "들판", "바다")]
    return [*variants, _row("돌배탕", basis=found), _row("돌배탕", basis=other, **{"kcal": 92.0, **other_values})]


@pytest.mark.parametrize("found, logged, amount, unit", [
    ("g", "ml", 100, "ml"), ("g", "ml", 0.1, "L"), ("ml", "g", 100, "g"), ("ml", "g", 0.1, "kg"),
])
def test_the_row_of_the_logged_basis_is_used_when_only_the_other_one_was_found(
        make_engine, found, logged, amount, unit):
    rows = _soup_rows(found, logged)
    by_vector = make_engine(rows, ("돌배탕", found)).search("돌배탕", amount, unit)
    by_name = make_engine(rows).search("돌배탕", amount, unit)
    assert _picked(by_vector) == _picked(by_name) == ("돌배탕", logged, 92.0)


@pytest.mark.parametrize("unit, kcal", [("ml", 92.0), ("g", 100.0)])
def test_another_name_between_the_two_rows_does_not_hide_the_logged_basis(make_engine, unit, kcal):
    rows = [_row("돌배탕 산골", "돌배탕"), _row("돌배탕 들판", "돌배탕"), _row("돌배탕 산골", "돌배탕", kcal=92.0, basis="ml")]
    engine = make_engine(rows, *((row["name"], row["basis_unit"]) for row in rows))
    assert _picked(engine.search("돌배탕", 100, unit)) == ("돌배탕 산골", unit, kcal)


@pytest.mark.parametrize("ml_kcal, one_recipe", [(85.0, True), (84.9, False)])
def test_only_normal_variation_is_the_same_recipe(make_engine, ml_kcal, one_recipe):
    # the existing 15 % limit between the two bases, from both sides
    engine = make_engine(_soup_rows("g", "ml", kcal=ml_kcal), ("돌배탕", "g"))
    assert (engine.search("돌배탕", 100, "ml")["basis_unit"] == "ml") is one_recipe


@pytest.mark.parametrize("other", [
    dict(kcal=100, protein=17, carb=2, fat=2.7),  # another recipe of equal energy
    dict(kcal=40, protein=2, carb=4, fat=1.2),  # a much thinner one
    dict(fat=""),  # incomplete
], ids=["other macros", "thinner", "blank fat"])
def test_a_conflicting_or_incomplete_row_is_not_swapped_in(make_engine, other):
    engine = make_engine(_soup_rows("g", "ml", **other), ("돌배탕", "g"))
    assert _picked(engine.search("돌배탕", 100, "ml")) in (None, ("돌배탕", "g", 100.0))


def test_a_row_without_a_twin_still_answers_in_its_own_basis(make_engine):
    engine = make_engine([_row("돌배탕"), _row("들배탕", basis="ml")], ("돌배탕", "g"))
    assert _picked(engine.search("돌배탕", 100, "ml")) == ("돌배탕", "g", 100.0)


def test_the_median_row_stays_on_the_logged_basis(make_engine):
    outlier = _row("돌배탕", kcal=300, protein=15, carb=30, fat=9)
    variants = [_row(f"돌배탕 {kind}", "돌배탕", kcal=kcal, basis=basis)
                for basis, kcal in (("ml", 60), ("g", 100)) for kind in ("산골", "들판", "바다")]
    engine = make_engine([outlier, *variants], ("돌배탕", "g"))
    assert _picked(engine.search("돌배탕", 100, "g"))[1:] == ("g", 100.0)


# ---------- the cooked sibling: its basis ----------

_DRIED = _raw("돌콩 말린것", "돌콩", kcal=350, protein=22, carb=60, fat=2)
_BOILED = _raw("돌콩 말린것을 삶은것", "돌콩", kcal=150, protein=10, carb=25, fat=1)
_BOILED_ML = {**_BOILED, "kcal": 140.0, "protein_g": 9.5, "carb_g": 24.0, "basis_unit": "ml"}


@pytest.mark.parametrize("unit, kcal", [("g", 150.0), ("ml", 140.0)])
@pytest.mark.parametrize("order", [(_BOILED, _BOILED_ML), (_BOILED_ML, _BOILED)], ids=["g first", "ml first"])
def test_the_cooked_sibling_is_taken_on_the_logged_basis(make_engine, order, unit, kcal):
    engine = make_engine([_DRIED, *order], ("돌콩 말린것", "g"))
    assert _picked(engine.search("돌콩", 100, unit)) == ("돌콩 말린것을 삶은것", unit, kcal)


# ---------- the cooked sibling: not for a food the user logged dried ----------

_DRIED_SQUID = _raw("돌주꾸미 말린것", "돌주꾸미", "채소류", kcal=300, protein=60, carb=5, fat=3)
_BOILED_SQUID = _raw("돌주꾸미 말린것을 삶은것", "돌주꾸미", "채소류", kcal=80, protein=16, carb=1, fat=1)


@pytest.mark.parametrize("vector", [True, False], ids=["vector", "csv only"])
@pytest.mark.parametrize("spoken, rows", [
    ("건돌콩", (_DRIED, _BOILED)), ("건돌콩 100g", (_DRIED, _BOILED)), ("건 돌콩 2컵", (_DRIED, _BOILED)),
    ("돌콩(건)", (_DRIED, _BOILED)),
    ("건돌주꾸미", (_DRIED_SQUID, _BOILED_SQUID)), ("건돌쭈꾸미", (_DRIED_SQUID, _BOILED_SQUID)),  # one food, two spellings
    ("건 돌쭈꾸미 100g", (_DRIED_SQUID, _BOILED_SQUID)),
])
def test_a_food_logged_dried_is_not_exchanged_for_the_boiled_one(make_engine, spoken, rows, vector):
    dried = rows[0]
    engine = make_engine(rows, *([(dried["name"], "g")] if vector else []))
    assert _picked(engine.search(spoken, 100, "g")) == (dried["name"], "g", float(dried["kcal"]))


@pytest.mark.parametrize("spoken", ["돌콩", "돌콩 100g", "삶은 돌콩", "삶은 돌콩 100g", "건강돌콩", "건강돌콩 100g"])
def test_a_food_not_logged_dried_still_gets_the_boiled_row(make_engine, spoken):
    engine = make_engine([_DRIED, _BOILED], ("돌콩 말린것", "g"))
    assert _picked(engine.search(spoken, 100, "g")) == ("돌콩 말린것을 삶은것", "g", 150.0)


# ---------- the shipped catalog ----------

@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        yield fe.FoodSearchEngine()
    _clear_caches()


@pytest.mark.parametrize("vector", [True, False], ids=["vector", "csv only"])
@pytest.mark.parametrize("spoken", ["건병아리콩", "건 병아리콩", "건병아리콩 100g", "건 병아리콩 100g"])
def test_catalog_dried_pulse_with_an_amount_in_its_name_stays_dried(catalog, monkeypatch, spoken, vector):
    dried = "병아리콩 수입산(인도산) 말린것"
    if vector:
        monkeypatch.setattr(catalog, "_vector_store", _index_of(catalog, (dried, "g")))
    assert catalog.search(spoken, 100, "g")["matched_name"] == dried
