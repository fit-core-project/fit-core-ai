"""A food whose preparation is told in steps, corrected or weighed at another moment than it was eaten.

"삶은 뒤 구운 돌감자" ends up grilled, "생것 말고 구운 돌감자" is not raw, and "구운 돌감자(생것 200g)" gives the
raw weight of a grilled food, which no single row measured. The vector index returns every state of a food side
by side, so a state that is misread or dropped lets the nearest row through, whatever its preparation.
Invented foods on synthetic rows, then a few of the shipped catalog.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep, category="감자 및 전분류", *, kcal=70.0, protein=2.0, carb=15.0, fat=0.1, data_type=RAW):
    return {"name": name, "rep_name": rep, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": "g", "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


_KCAL = {"생": 70, "삶은": 75, "구운": 110, "말린": 340}
_POTATO = [_row(f"돌감자 {state}것", "돌감자", kcal=kcal, carb=kcal / 4.5) for state, kcal in _KCAL.items()]
_STATES = tuple(_KCAL)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_of(engine, *names):
    """A vector index that returns these rows for every query, the closest one first."""
    found = [(engine._canonical_index.lookup_name(name).to_document(), 0.05 + rank / 100)
             for rank, name in enumerate(names)]
    return SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; `nearest` are the rows its vector index returns, None for no index."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, nearest):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"S{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        engine._vector_store = _index_of(engine, *nearest) if nearest is not None else None
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


def _found_first(state):
    """Every row of the food, the one in this state closest."""
    return [f"돌감자 {s}것" for s in sorted(_STATES, key=lambda s: s != state)]


# ---------- two states that contradict each other ----------

_CONTRADICTIONS = [
    "삶은 돌감자(구운것)", "돌감자(삶은것)(생것)", "돌감자 삶은것(생)", "구운 돌감자(생것)",
    # the weight before cooking of a food that was eaten cooked
    "구운 돌감자(생것 200g)", "구운 돌감자(생것 기준)", "구운 돌감자(생것 기준 200g)", "구운 돌감자(조리 전 200g)",
    "구운 돌감자(굽기 전 무게)", "삶은 돌감자(삶기 전)",
]


@pytest.mark.parametrize("nearest", _STATES)
@pytest.mark.parametrize("spoken", _CONTRADICTIONS)
def test_contradicting_states_never_fall_back_to_the_nearest_row(make_engine, spoken, nearest):
    assert _name(make_engine(_POTATO, _found_first(nearest)).search(spoken, 200, "g")) is None


@pytest.mark.parametrize("spoken", _CONTRADICTIONS)
def test_contradicting_states_are_refused_without_an_index_too(make_engine, spoken):
    assert _name(make_engine(_POTATO, None).search(spoken, 200, "g")) is None


# ---------- several steps: the food is in the state of the last one ----------

@pytest.mark.parametrize("nearest", _STATES)
@pytest.mark.parametrize("spoken, last", [
    ("삶은 뒤 구운 돌감자", "구운"), ("삶은 후 구운 돌감자", "구운"), ("삶은 다음에 구운 돌감자", "구운"),
    ("삶아서 구운 돌감자", "구운"), ("생것을 구운 돌감자", "구운"), ("말린 것을 삶은 돌감자", "삶은"),
    ("구워서 말린 돌감자", "말린"), ("데쳐서 구워 말린 돌감자", "말린"), ("돌감자(삶은 뒤 구운것)", "구운"),
    ("돌감자 삶아서 구운것", "구운"),  # already understood
])
def test_the_last_step_decides(make_engine, spoken, last, nearest):
    assert _name(make_engine(_POTATO, _found_first(nearest)).search(spoken, 100, "g")) == f"돌감자 {last}것"


@pytest.mark.parametrize("spoken", ["삶은 뒤 구운 돌감자", "삶아서 구운 돌감자", "돌감자(삶아서 구운것)"])
def test_an_earlier_step_is_no_answer_when_the_last_one_was_not_found(make_engine, spoken):
    assert _name(make_engine(_POTATO[:2], ["돌감자 삶은것", "돌감자 생것"]).search(spoken, 100, "g")) is None


def test_without_an_index_the_plain_row_does_not_stand_for_a_recipe_of_two_steps(make_engine):
    assert _name(make_engine(_POTATO, None).search("삶아서 구운 돌감자", 100, "g")) is None


# ---------- a corrected state ----------

@pytest.mark.parametrize("spoken, meant", [
    ("생것 말고 구운 돌감자", "구운"), ("생 돌감자 말고 구운 돌감자", "구운"), ("생돌감자 말고 돌감자 구운것", "구운"),
    ("생돌감자 말고 구운것", "구운"), ("생것이 아니라 삶은 돌감자", "삶은"), ("삶은 돌감자가 아니라 말린 돌감자", "말린"),
    ("구운 거 아니고 생 돌감자", "생"), ("돌감자(생것 말고 구운것)", "구운"), ("돌감자 생것 말고 구운것", "구운"),
])
@pytest.mark.parametrize("found", ["rejected first", "rejected only", "no index"])
def test_the_state_taken_back_is_not_used(make_engine, spoken, meant, found):
    rejected = next(s for s in ("생", "삶은", "구운") if s in spoken and s != meant)
    nearest = {"rejected first": _found_first(rejected), "rejected only": [f"돌감자 {rejected}것"], "no index": None}
    assert _name(make_engine(_POTATO, nearest[found]).search(spoken, 100, "g")) == f"돌감자 {meant}것"


# ---------- the state at the moment it was weighed ----------

@pytest.mark.parametrize("nearest", ["말린", "생", "구운"])
@pytest.mark.parametrize("spoken, state", [
    ("돌감자(구운것 200g)", "구운"), ("돌감자(구운 후 200g)", "구운"), ("돌감자(구운 뒤 무게)", "구운"),
    ("돌감자 구운 후 200g", "구운"), ("구운 돌감자(구운 후 200g)", "구운"), ("돌감자 구운것 기준", "구운"),
    ("돌감자(생것 200g)", "생"), ("돌감자(조리 전 200g)", "생"), ("돌감자 굽기 전 200g", "생"), ("조리 전 돌감자", "생"),
])
def test_a_weight_names_the_state_it_was_taken_in(make_engine, spoken, state, nearest):
    hit = make_engine(_POTATO, _found_first(nearest)).search(spoken, 200, "g")
    assert (_name(hit), hit["kcal"]) == (f"돌감자 {state}것", 2.0 * _KCAL[state])


# ---------- opposing cases: legitimate rows are kept ----------

_SOAKED = _row("돌토란 줄기 말린것을 데친것", "돌토란", "채소류")
_COOKED_BEAN = _row("둥근콩 말린것을 삶은 것", "둥근콩", "두류", kcal=160)


@pytest.mark.parametrize("row, spoken", [
    (_SOAKED, "돌토란 줄기 말린것을 데친것"),  # the exact name
    (_SOAKED, "말린것을 데친 돌토란"), (_SOAKED, "말린 뒤 데친 돌토란"), (_SOAKED, "돌토란(말린것을 데친것)"),
    (_SOAKED, "말린 돌토란(데친것)"),  # two states, and the row was in both
    (_COOKED_BEAN, "말린 둥근콩(삶은것)"), (_COOKED_BEAN, "말린것을 삶은 둥근콩"),
    (_row("돌감자 구운것(생것 기준)", "돌감자"), "돌감자 구운것(생것 기준)"),  # exact, though it reads as two states
    (_row("돌감자구이", "돌감자구이", "구이류", data_type=DISH), "구운 돌감자구이(생것)"),  # a dish: no measured state
    (_row("생선구이", "생선구이", "구이류", data_type=DISH), "생선구이(구운것)"),  # 생선 is no raw 선
])
def test_the_row_that_went_through_these_states_is_kept(make_engine, row, spoken):
    assert _name(make_engine([row], [row["name"]]).search(spoken, 100, "g")) == row["name"]


@pytest.mark.parametrize("spoken", [
    "데친 뒤 말린 돌토란", "데쳐서 말린 돌토란", "돌토란 데친 뒤 말린것",  # the same steps the other way round
    "데친 돌토란 말고 말린 돌토란", "말린 돌토란(구운것)",
])
def test_a_row_of_other_steps_is_refused(make_engine, spoken):
    assert _name(make_engine([_SOAKED], [_SOAKED["name"]]).search(spoken, 100, "g")) is None


@pytest.mark.parametrize("spoken", ["돌감자", "돌감자(200g)", "구운 돌감자 말고 돌감자"])
def test_no_state_named_leaves_the_nearest_row(make_engine, spoken):
    assert _name(make_engine(_POTATO, ["돌감자 생것", "돌감자 구운것"]).search(spoken, 100, "g")) == "돌감자 생것"


# ---------- the diet log ----------

@pytest.mark.parametrize("name, expected", [
    ("구운 돌감자(생것 200g)", (None, 6.0, 40.0, 0.8)),  # the whole estimate stays
    ("돌감자(생것 말고 구운것)", ("db", 4.0, 48.9, 0.2)),
])
def test_the_log_keeps_its_estimate_or_takes_the_corrected_row(make_engine, monkeypatch, name, expected):
    engine = make_engine(_POTATO, _found_first("말린"))
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
    item = dp.DietParseItem(food_name=name, amount=200, unit="g", protein_g=6.0, carbs_g=40.0, fat_g=0.8)
    done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (done.source, done.protein_g, done.carbs_g, done.fat_g) == expected


# ---------- the shipped catalog ----------

@pytest.mark.parametrize("spoken, nearest, expected", [
    ("삶은 고구마(찐것)", "고구마 분질(밤) 고구마 찐것", None),
    ("삶은 계란(생것)", "달걀 생것", None),
    ("생것 말고 삶은 계란", "달걀 생것", "달걀 삶은것"),
    ("계란(삶은것 100g)", "달걀 생것", "달걀 삶은것"),
])
def test_catalog_states(monkeypatch, tmp_path, spoken, nearest, expected):
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")
    _clear_caches()
    engine = fe.FoodSearchEngine()
    engine._vector_store = _index_of(engine, nearest)
    assert _name(engine.search(spoken, 100, "g")) == expected


# Preparation is a constraint even when the user names the appliance or
# weighs the portion after cooking. No density or cooking yield is assumed.
@pytest.mark.parametrize("spoken, expected", [
    ("오븐에 구운 돌감자", "구운"),
    ("에어프라이어로 구운 돌감자", "구운"),
    ("돌감자(기름 없이 구운 것)", "구운"),
    ("물에 삶은 돌감자", "삶은"),
    ("돌감자(삶고 나서 150g)", "삶은"),
    ("돌감자(구워서 잰 무게)", "구운"),
    ("돌감자(삶은 다음 무게)", "삶은"),
])
@pytest.mark.parametrize("vector", [False, True])
def test_appliance_and_weighing_phrases(make_engine, spoken, expected, vector):
    engine = make_engine(_POTATO, _found_first("생") if vector else None)
    assert _name(engine.search(spoken, 150, "g")) == f"돌감자 {expected}것"


@pytest.mark.parametrize("spoken", [
    "오븐에 구운 돌감자(조리 전 무게)", "삶은 돌감자(구워서 잰 무게)",
    "에어프라이어로 구운 돌감자(생것 200g)",
])
def test_cooking_words_do_not_hide_conflicting_weigh_in(make_engine, spoken):
    assert make_engine(_POTATO, _found_first("생")).search(spoken, 150, "g") is None


@pytest.mark.parametrize("spoken", ["오븐 돌감자", "에어프라이어 돌감자", "기름에 튀긴 돌감자", "버터에 구운 돌감자"])
def test_appliance_alone_or_added_fat_is_not_plain_roasting(spoken):
    assert fe._split_state(spoken) != ("돌감자", "구운")
