"""The diet log reads the state of a food the way the food engine did when it chose the row.

"생것 말고 구운 돌감자" is grilled. The engine finds the grilled row, and the log must not throw it away because
the first state word is 생. Nor may it accept a row the whole name contradicts. Invented foods on synthetic rows.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]
ESTIMATE = (6.0, 18.0, 0.8)
KEPT = (None, ESTIMATE)  # the model's own estimate, whole


def _row(name, rep, category, kcal, protein, carb, fat):
    return {"name": name, "rep_name": rep, "data_type": "원재료성 식품", "major_category": category,
            "basis_value": "100", "basis_unit": "g", "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


_PER_100G = {"생": (70, 2.0, 15.0, 0.1), "삶은": (75, 2.2, 16.0, 0.1), "구운": (110, 2.9, 24.0, 0.2),
             "말린": (340, 8.0, 75.0, 0.6), "튀긴": (300, 4.0, 35.0, 15.0)}
_POTATO = [_row(f"돌감자 {state}것", "돌감자", "감자 및 전분류", *values) for state, values in _PER_100G.items()]
_BLANCHED = _row("돌토란 줄기 말린것을 데친것", "돌토란", "채소류", 20, 1.0, 4.0, 0.1)
_NOTED = _row("돌감자 구운것(생것 기준)", "돌감자", "감자 및 전분류", 90, 2.5, 19.0, 0.2)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """A real engine over a synthetic CSV; `nearest` are the rows its vector index returns, none for no index."""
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
                writer.writerow({"food_id": f"R{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if nearest:
            found = [(engine._canonical_index.lookup_name(name).to_document(), 0.05 + rank / 100)
                     for rank, name in enumerate(nearest)]
            engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)
        return engine

    yield build
    _clear_caches()


@pytest.fixture
def log(monkeypatch):
    """(source, macros) of 100 g of a food after the macro step of the diet log."""

    def run(engine, food_name, estimate=ESTIMATE):
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(dp, "product_family_density", lambda *_args, **_kwargs: None)
        protein, carbs, fat = estimate
        item = dp.DietParseItem(food_name=food_name, amount=100, unit="g", protein_g=protein, carbs_g=carbs, fat_g=fat)
        done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
        assert done.food_name == food_name  # as the user wrote it
        return done.source, (done.protein_g, done.carbs_g, done.fat_g)

    return run


FOUND = {"protein_g": 4.0, "carbs_g": 9.0, "fat_g": 1.0, "kcal": 61.0, "basis_unit": "g"}
USED = ("db", (4.0, 9.0, 1.0))


def _answers(matched_name, **reading):
    """An engine that finds this row whatever was asked, so that only the log judges its state."""
    return SimpleNamespace(available=True, search=lambda *_args, **_kwargs: {**FOUND, "matched_name": matched_name},
                           **reading)


# ---------- the row the engine chose for a corrected or a later state is used ----------

@pytest.mark.parametrize("index", ["rejected row first", "no index"])
@pytest.mark.parametrize("spoken, rejected, meant", [
    ("생것 말고 구운 돌감자", "생", "구운"), ("생 돌감자 말고 구운 돌감자", "생", "구운"),
    ("삶은 돌감자가 아니라 말린 돌감자", "삶은", "말린"), ("구운 거 아니고 생 돌감자", "구운", "생"),
    ("구운 돌감자 말고 생돌감자", "구운", "생"), ("말린 돌감자 말고 튀긴 돌감자", "말린", "튀긴"),
    ("돌감자 생것 말고 구운것", "생", "구운"), ("돌감자(생것 말고 구운것)", "생", "구운"),  # already right
])
def test_a_corrected_state_takes_its_row(make_engine, log, spoken, rejected, meant, index):
    nearest = [f"돌감자 {rejected}것", f"돌감자 {meant}것"] if index != "no index" else []
    assert log(make_engine(_POTATO, *nearest), spoken) == ("db", _PER_100G[meant][1:])


@pytest.mark.parametrize("spoken, last", [
    ("말린 것을 삶은 돌감자", "삶은"), ("삶은 뒤 말린 돌감자", "말린"), ("삶은 후 튀긴 돌감자", "튀긴"),
    ("삶아서 말린 돌감자", "말린"),  # already right
])
def test_the_last_step_takes_its_row(make_engine, log, spoken, last):
    engine = make_engine(_POTATO, *(row["name"] for row in _POTATO))
    assert log(engine, spoken) == ("db", _PER_100G[last][1:])


@pytest.mark.parametrize("spoken", [
    "말린 돌토란(데친것)", "말린 데친 돌토란", "말린 뒤 데친 돌토란", "말린것을 데친 돌토란", "데친 돌토란", "돌토란",
])
def test_a_row_of_both_steps_answers_for_both(make_engine, log, spoken):
    assert log(make_engine([_BLANCHED], _BLANCHED["name"]), spoken) == ("db", (1.0, 4.0, 0.1))


def test_a_state_taken_back_for_the_plain_food_is_not_required(make_engine, log):
    engine = make_engine(_POTATO, "돌감자 생것", "돌감자 구운것")
    assert log(engine, "구운 돌감자 말고 돌감자") == log(engine, "돌감자") == ("db", _PER_100G["생"][1:])


def test_the_very_name_of_a_row_is_in_no_other_state(make_engine, log):
    assert log(make_engine([_NOTED], _NOTED["name"]), _NOTED["name"]) == ("db", (2.5, 19.0, 0.2))


# ---------- counterexamples: a row the name contradicts never replaces the estimate ----------

@pytest.mark.parametrize("spoken, row", [
    ("생것이 아니라 삶은 돌감자", "말린"), ("구운 돌감자 말고 생돌감자", "구운"), ("생것 말고 구운 돌감자", "생"),
    ("돌감자(생것 말고 구운것)", "생"), ("돌감자(구운 후 200g)", "생"), ("조리 전 돌감자", "구운"),
    ("삶아서 튀긴 돌감자", "삶은"), ("삶은 뒤 말린 돌감자", "삶은"),
    # states that contradict each other: neither row is that food
    ("구운 돌감자(생것 200g)", "구운"), ("구운 돌감자(생것 200g)", "생"), ("삶은 돌감자(구운것)", "구운"),
    ("생돌감자(구운것)", "생"),
    # not read by the engine (a word follows the state), but told all the same
    ("돌감자 구운것 조금", "생"), ("구운 돌감자 말고 돌감자 말린것 조금", "구운"),
])
def test_a_row_in_another_state_is_refused(make_engine, log, spoken, row):
    lookup = make_engine(_POTATO)._csv_lookup
    assert log(_answers(f"돌감자 {row}것", _csv_lookup=lookup), spoken) == KEPT


@pytest.mark.parametrize("spoken", ["말린 돌토란", "데친 뒤 말린 돌토란", "말린 돌토란(구운것)", "생 돌토란(데친것)"])
def test_a_step_the_row_did_not_end_in_or_never_had_is_refused(make_engine, log, spoken):
    lookup = make_engine([_BLANCHED])._csv_lookup
    assert log(_answers(_BLANCHED["name"], _csv_lookup=lookup), spoken) == KEPT


def test_contradicting_states_keep_the_estimate_with_the_real_engine(make_engine, log):
    engine = make_engine(_POTATO, *(row["name"] for row in _POTATO))
    assert log(engine, "구운 돌감자(생것 200g)") == KEPT


# ---------- opposing cases: no state is made up ----------

@pytest.mark.parametrize("spoken, matched", [
    ("건강돌감자", "돌감자 삶은것"), ("건강돌감자(삶은것)", "돌감자 삶은것"),  # healthy, not dried
    ("생강", "생강 말린것"), ("생강차", "생강차 생강 말린것"), ("날치알", "날치알 삶은것"), ("찐빵", "찐빵 생것"),
    ("군소", "군소류 군소 육 데친것 대표 평균"),
    ("찐 돌감자", "돌감자 삶은것"), ("생것 말고 찐 돌감자", "돌감자 삶은것"),  # water and heat only: close weights
    ("구운 돌감자", "돌감자볶음"), ("생것 말고 구운 돌감자", "돌감자볶음"),  # the row tells no state
])
def test_a_row_nothing_contradicts_is_used(make_engine, log, spoken, matched):
    assert log(_answers(matched, _csv_lookup=make_engine(_POTATO)._csv_lookup), spoken) == USED


@pytest.mark.parametrize("spoken, matched, expected", [
    ("건강쭈꾸미", "주꾸미 삶은것", USED),  # the engine reads it in the spelling of the table
    ("생쭈꾸미", "주꾸미 말린것", KEPT), ("생쭈꾸미", "주꾸미 생것", USED),
    ("무 생것", "무 말린것", KEPT),  # 생것 is a state, whatever the length of the food's name
])
def test_a_first_syllable_is_told_from_a_state_in_any_spelling(make_engine, log, spoken, matched, expected):
    assert log(_answers(matched, _csv_lookup=make_engine(_POTATO)._csv_lookup), spoken) == expected


def test_horse_meat_is_no_correction(make_engine, log):
    lookup = make_engine(_POTATO)._csv_lookup
    assert log(_answers("말고기 생것", _csv_lookup=lookup), "구운 말고기") == KEPT
    assert log(_answers("말고기 구운것", _csv_lookup=lookup), "구운 말고기") == USED


# ---------- an engine that cannot read states is judged as before ----------

@pytest.mark.parametrize("reading", [{}, {"_csv_lookup": lambda: None}, {"_csv_lookup": lambda: SimpleNamespace()}],
                         ids=["other engine", "no CSV", "older lookup"])
@pytest.mark.parametrize("spoken, matched, expected", [
    ("말린 돌감자", "돌감자 생것", KEPT), ("돌감자 구운것", "돌감자 말린것", KEPT), ("구운 돌감자", "돌감자 삶은것", USED),
    ("돌감자 생것 말고 구운것", "돌감자 구운것", USED), ("돌감자", "돌감자 말린것", USED), ("생강", "생강 말린것", USED),
])
def test_without_the_reading_the_first_state_word_still_decides(make_engine, log, reading, spoken, matched, expected):
    make_engine(_POTATO)  # the category median reads the CSV too: the synthetic one, not the shipped catalog
    assert log(_answers(matched, **reading), spoken) == expected


def test_without_a_food_engine_the_estimate_stands(log, monkeypatch):
    assert log(None, "생것 말고 구운 돌감자") == KEPT
    monkeypatch.setattr(dp, "get_food_engine", None)
    item = dp.DietParseItem(food_name="생것 말고 구운 돌감자", amount=100, unit="g", protein_g=6.0, carbs_g=18.0, fat_g=0.8)
    assert dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0].source is None


# ---------- the public entry point ----------

@pytest.mark.parametrize("spoken, state", [("말린 것을 삶은 돌감자", "삶은"), ("생것 말고 구운 돌감자", "구운")])
def test_through_the_public_parser(make_engine, monkeypatch, spoken, state):
    engine = make_engine(_POTATO, *(row["name"] for row in _POTATO))
    item = {"food_name": spoken, "amount": 100, "unit": "g", "protein_g": 6.0, "carbs_g": 18.0, "fat_g": 0.8}
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [item]})
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    (logged,) = json.loads(dp.parse_diet_log(f"저녁에 {spoken} 100g 먹었어"))["items"]
    assert (logged["source"], logged["amount"], logged["protein_g"]) == ("db", 100, _PER_100G[state][1])
