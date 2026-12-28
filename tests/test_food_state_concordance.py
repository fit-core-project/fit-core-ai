"""A boiled row may stand for the same food steamed or blanched, but only when the table has nothing closer.

The diet log treats food cooked by heat and water as one kind of weight; the search engine keeps the states
of a food apart. Both hold when an ingredient was measured boiled, steamed or blanched, and in no other
state: that row answers for the other two ways. Wherever the table tells the states of the food apart, the
stated one is looked up and nothing else. Invented foods on synthetic rows, then every ingredient of the
shipped catalog.
"""
from __future__ import annotations

import csv
import re
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

RAW = "원재료성 식품"
DISH = "음식"
SEAFOOD = "어패류 및 기타 수산물"
MOIST = ("삶은", "찐", "데친")
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", category="", *, kcal=20.0, protein=1.0, carb=4.0, fat=0.1, basis="g", data_type=DISH):
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _raw(name, rep, category="채소류", **values):
    return _row(name, rep, category, data_type=RAW, **values)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_of(engine, *names, distance=0.05):
    """A vector index that returns these rows for every query, the closest one first."""
    found = [(engine._canonical_index.lookup_name(name).to_document(), distance + rank / 100)
             for rank, name in enumerate(names)]
    return SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV and a vector index that returns `nearest` (default: the first row)."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, *nearest, distance=0.05):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"C{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        engine._vector_store = _index_of(engine, *(nearest or [rows[0]["name"]]), distance=distance)
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


_BOILED = _raw("둥근무 재배 삶은것", "둥근무")


# ---------- the only row of the food was cooked by heat and water, like the logged food ----------

@pytest.mark.parametrize("spoken", [
    "찐 둥근무", "찐둥근무", "둥근무 찐것", "둥근무 찐거", "둥근무(찐 것)", "둥근무(찐)",
    "데친 둥근무", "데친둥근무", "둥근무(데친것)", "찐 둥근무(국내산)",
])
def test_the_one_moist_cooked_row_answers_for_the_other_ways(make_engine, spoken):
    assert _name(make_engine([_BOILED]).search(spoken, 100, "g")) == _BOILED["name"]


@pytest.mark.parametrize("name, rep, category, spoken", [
    ("꿩알 찐것", "꿩알", "난류", "삶은 꿩알"),  # the other way round
    ("꿩알 찐것", "꿩알", "난류", "데친 꿩알"),
    ("은어류 은어 육 데친것 대표 평균", "은어류", SEAFOOD, "삶은 은어"),
    ("둥근버섯(왕버섯) 삶은것", "둥근버섯(왕버섯)", "버섯류", "찐 왕버섯"),  # its other name
    ("둥근콩 수입산(인도산) 삶은것", "둥근콩", "두류", "찐 둥근콩"),  # where it was grown
    ("돌감자 수미 삶은것", "돌감자", "감자 및 전분류", "찐 돌감자 수미"),  # the variety the user named
    ("돌감자 수미 삶은것", "돌감자", "감자 및 전분류", "찐 돌감자(수미)"),
])
def test_the_rule_does_not_depend_on_the_kind_of_ingredient(make_engine, name, rep, category, spoken):
    assert _name(make_engine([_raw(name, rep, category)]).search(spoken, 100, "g")) == name


def test_the_right_food_is_kept_behind_a_closer_vector_of_another_food(make_engine):
    other = _raw("모난무 재배 삶은것", "모난무", kcal=90)
    engine = make_engine([_BOILED, other], other["name"], _BOILED["name"])
    assert _name(engine.search("찐 둥근무", 100, "g")) == _BOILED["name"]


# ---------- something closer exists: exact names and states first ----------

@pytest.mark.parametrize("closer, spoken", [
    (_raw("둥근무 재배 찐것", "둥근무", kcal=24), "찐 둥근무"),
    (_row("찐둥근무", kcal=31), "찐 둥근무"),  # a dish of that very name
])
def test_an_exact_row_beats_the_moist_cooked_one(make_engine, closer, spoken):
    assert _name(make_engine([_BOILED, closer]).search(spoken, 100, "g")) == closer["name"]


@pytest.mark.parametrize("other_state", ["생", "말린", "구운", "볶은", "찐"])
def test_a_food_measured_in_several_states_has_none_to_spare(make_engine, other_state):
    # the other row was not retrieved: the answer must not depend on what the index happened to return
    engine = make_engine([_BOILED, _raw(f"둥근무 재배 {other_state}것", "둥근무", kcal=30)])
    assert _name(engine.search("데친 둥근무", 100, "g")) is None


def test_a_dish_of_that_name_with_conflicting_units_is_not_settled_by_the_ingredient(make_engine):
    engine = make_engine([_BOILED, _row("찐둥근무", kcal=130, carb=27), _row("찐둥근무", kcal=60, carb=8, basis="ml")])
    assert _name(engine.search("찐 둥근무", 100, "g")) is None


# ---------- not the same weight ----------

@pytest.mark.parametrize("measured, spoken", [
    *[("삶은", spoken) for spoken in (
        "구운 둥근무", "군둥근무", "볶은 둥근무", "튀긴 둥근무", "말린 둥근무", "건둥근무", "생 둥근무", "생둥근무")],
    # roasting drives water off: 188 kcal per 100 g of chestnut, 155 boiled
    *[("구운", f"{state} 둥근무") for state in MOIST],
    *[(state, "찐 둥근무") for state in ("생", "말린", "볶은", "튀긴")],
    ("말린것을 삶은", "찐 둥근무"),  # dried first
])
def test_another_kind_of_cooking_is_still_refused(make_engine, measured, spoken):
    assert _name(make_engine([_raw(f"둥근무 재배 {measured}것", "둥근무")]).search(spoken, 100, "g")) is None


# ---------- not the same food ----------

@pytest.mark.parametrize("name, rep, category, spoken", [
    ("모난무 재배 삶은것", "모난무", "채소류", "찐 둥근무"),  # another food
    ("둥근무 줄기 삶은것", "둥근무", "채소류", "찐 둥근무"),  # a part of it
    ("꿩알 난백 삶은것", "꿩알", "난류", "찐 꿩알"),
    ("돌감자 수미 삶은것", "돌감자", "감자 및 전분류", "찐 돌감자"),  # a variety nobody named
    ("돌감자 수미 삶은것", "돌감자", "감자 및 전분류", "찐 돌감자(자색)"),
    ("돼지고기 뒷덜미 삶은것", "돼지고기", "육류", "찐 돼지고기"),
    ("둥근무 재배 삶은것", "둥근무", "채소류", "찐 둥근무(양념)"),  # a recipe
    ("둥근무 재배 삶은것", "둥근무", "채소류", "찐 둥근무(줄기)"),
    ("둥근무 재배 삶은것", "둥근무", "채소류", "찐 둥근무(야생)"),
    ("둥근무 재배 삶은것", "둥근무", "채소류", "찐 둥근무만두"),
    ("은어류 은어 육 삶은것 대표 평균", "은어류", SEAFOOD, "찐 강은어"),
])
def test_another_food_part_variety_or_recipe_is_still_refused(make_engine, name, rep, category, spoken):
    assert _name(make_engine([_raw(name, rep, category)]).search(spoken, 100, "g")) is None


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("second", [
    {"kcal": 60, "protein": 9, "carb": 3, "fat": 1.2, "basis": "ml"},  # per 100 ml, another recipe
    {"kcal": 60, "protein": 9, "carb": 3, "fat": 1.2, "basis": "g"},
    {"kcal": 26, "protein": 1.3, "carb": 5.2, "fat": 0.1, "basis": "ml"},  # close, but over the strict 15 %
])
def test_rows_that_contradict_each_other_do_not_answer(make_engine, second, unit):
    engine = make_engine([_BOILED, {**_BOILED, **_raw(_BOILED["name"], "둥근무", **second)}])
    assert _name(engine.search("찐 둥근무", 100, unit)) is None


def test_a_distant_vector_is_not_accepted_for_its_state(make_engine):
    assert _name(make_engine([_BOILED], distance=0.5).search("찐 둥근무", 100, "g")) is None


def test_without_a_vector_index_only_the_stated_state_answers(make_engine):
    engine = make_engine([_BOILED])
    engine._vector_store = None
    assert _name(engine.search("찐 둥근무", 100, "g")) is None
    assert _name(engine.search("삶은 둥근무", 100, "g")) == _BOILED["name"]


# ---------- the diet log agrees with the engine ----------

@pytest.mark.parametrize("name, basis, expected", [
    ("찐 둥근무", "g", ("db", 2.0, 8.0, 0.2)),
    ("구운 둥근무", "g", (None, 6.0, 18.0, 0.8)),
    ("찐 둥근무", "ml", (None, 6.0, 18.0, 0.8)),  # logged by weight, measured by volume
])
def test_the_log_uses_the_row_or_keeps_the_whole_estimate(make_engine, monkeypatch, name, basis, expected):
    engine = make_engine([{**_BOILED, "basis_unit": basis}])
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
    item = dp.DietParseItem(food_name=name, amount=200, unit="g", protein_g=6.0, carbs_g=18.0, fat_g=0.8)
    done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (done.source, done.protein_g, done.carbs_g, done.fat_g) == expected


# ---------- the shipped catalog ----------

_STATE_RE = re.compile(r" (?:(?:삶아서 )?말린것을 ?)?(생|삶은|구운|찐|볶은|튀긴|말린|데친) ?것(?=[ (]|$).*")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, raw-ingredient rows) over the real CSV."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["data_type"] == RAW]
        yield fe.FoodSearchEngine(), rows
    _clear_caches()


def test_catalog_only_a_food_measured_in_one_moist_state_gains_an_answer(catalog, monkeypatch):
    """Every ingredient cooked by heat, asked for in the other ways of cooking, with and without the rule."""
    engine, rows = catalog
    states = {}  # {what the row names before its state, and its food alone: the states measured}
    for row in rows:
        if match := _STATE_RE.search(row["name"]):
            for food in {row["name"][:match.start()], row["rep_name"]}:
                states.setdefault(food, set()).add(match[1])
    gained, wrong, asked = [], [], 0
    for row in rows:
        match = _STATE_RE.search(row["name"])
        if not match or match[1] not in (*MOIST, "구운"):
            continue
        # the worst retrieval: only this row was found
        monkeypatch.setattr(engine, "_vector_store", _index_of(engine, row["name"]))
        for food in sorted({row["name"][:match.start()], row["rep_name"]}):
            for state in sorted({*MOIST, "구운"} - {match[1]}):
                asked += 1
                hit = _name(engine.search(f"{state} {food}", 100, "g"))
                with monkeypatch.context() as patch:
                    patch.setattr(engine, "_moist_cooked_keys", lambda *_args: set())
                    before = _name(engine.search(f"{state} {food}", 100, "g"))
                if hit == before:
                    continue
                gained.append(f"{state} {food}: {before} -> {hit}")
                if (before is not None or hit != row["name"] or states[food] != {match[1]}
                        or "구운" in (state, match[1]) or "말린것" in hit):
                    wrong.append(gained[-1])
    assert not wrong, f"{len(wrong)} of {len(gained)} (asked {asked}): " + " | ".join(wrong[:20])
    assert asked > 1000
    assert "찐 닭 부산물 발: None -> 닭 부산물 발 삶은것" in gained  # chicken feet were measured boiled only
