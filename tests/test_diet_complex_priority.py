"""Which row answers when several rows of one food tell a state, and what was retrieved is not all of them.

A row whose name cannot be taken apart answers for the state it ended in. These cases put such a row beside
others of the same food: one in another state, a plain one in the same state, a second complex one in the same
state. What was retrieved, and in which order, must never give a row that ended in another state, and must not
replace an explicitly named row with a different preparation. Invented foods on synthetic rows only.
"""
from __future__ import annotations

import csv
import itertools
import re
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr

RAW = "원재료성 식품"
SEAFOOD = "어패류 및 기타 수산물"
STATES = ("생", "삶은", "구운", "찐", "볶은", "튀긴", "말린", "데친")
SPOKEN = {"날": "생", "군": "구운", "건조": "말린", "마른": "말린"}
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _raw(name, rep, category="채소류", *, kcal=20.0, protein=1.0, carb=4.0, fat=0.1):
    return {"name": name, "rep_name": rep, "data_type": RAW, "major_category": category, "basis_value": "100",
            "basis_unit": "g", "kcal": kcal, "protein_g": protein, "carb_g": carb, "fat_g": fat, "embed_text": name}


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; its vector index returns `nearest` for every query, the closest first."""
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
                writer.writerow({"food_id": f"Y{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        found = [(engine._canonical_index.lookup_name(name).to_document(), 0.05 + rank / 100)
                 for rank, name in enumerate(nearest)]
        engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_a, **_k: found)
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


def _ended_in(name):
    """The states a row name ends in: what was done to "…것을" is over."""
    words = re.sub(r"\([^()]*\)", " ", name).replace(" 것", "것").split()
    split = [word.partition("것") for word in words]
    return {state for state, thing, particle in split if thing and state in STATES and particle != "을"}


def _retrievals(*names):
    """Every non-empty ordered subset of the rows: the index may have found any of them, in any order."""
    return [order for size in range(1, len(names) + 1) for order in itertools.permutations(names, size)]


# ---------- a complex row beside one in another state ----------

DRIED = "갯나물 삶아서 말린것"
BLANCHED = "갯나물 삶아서 말린것을 데친것"
_GREENS = [_raw(DRIED, "갯나물", kcal=270, protein=20, carb=50, fat=2), _raw(BLANCHED, "갯나물", kcal=30)]


@pytest.mark.parametrize("found", _retrievals(DRIED, BLANCHED), ids=" > ".join)
@pytest.mark.parametrize("word", [*STATES, *SPOKEN])
def test_no_retrieval_gives_a_row_that_ended_in_another_state(make_engine, word, found):
    engine, state = make_engine(_GREENS, *found), SPOKEN.get(word, word)
    for spoken in (f"{word} 갯나물", f"갯나물({word} 것)"):
        hit = _name(engine.search(spoken, 100, "g"))
        assert hit is None or state in _ended_in(hit), f"{spoken} -> {hit}"


@pytest.mark.parametrize("spoken, right", [("말린 갯나물", DRIED), ("마른 갯나물", DRIED), ("데친 갯나물", BLANCHED)])
@pytest.mark.parametrize("found", [(DRIED, BLANCHED), (BLANCHED, DRIED)], ids=" > ".join)
def test_the_row_of_the_stated_state_is_found_behind_the_other(make_engine, spoken, right, found):
    assert _name(make_engine(_GREENS, *found).search(spoken, 100, "g")) == right


# ---------- a plain and a complex row in the same state ----------

PLAIN_DRIED = "갯나물 말린것"
_TWO_DRIED = [_raw(DRIED, "갯나물", kcal=270, protein=20, carb=50, fat=2),
              _raw(PLAIN_DRIED, "갯나물", kcal=210, protein=12, carb=45, fat=1)]


@pytest.mark.parametrize("spoken", ["말린 갯나물", "마른 갯나물", "갯나물(말린 것)"])
def test_sole_same_state_hit_is_not_lost_to_a_plain_sibling(make_engine, spoken):
    for found in _retrievals(DRIED, PLAIN_DRIED):
        hit = _name(make_engine(_TWO_DRIED, *found).search(spoken, 100, "g"))
        assert hit in found


def test_exact_row_name_beats_a_different_preparation(make_engine):
    assert _name(make_engine(_TWO_DRIED, DRIED).search(PLAIN_DRIED, 100, "g")) == PLAIN_DRIED


def test_distant_or_absent_vector_does_not_cancel_confirmed_food(make_engine):
    engine = make_engine(_TWO_DRIED, DRIED)
    doc = engine._canonical_index.lookup_name(DRIED).to_document()
    for hits in ([], [(doc, 0.95)]):
        engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *a, **kw: hits)
        assert _name(engine.search("말린 갯나물", 100, "g")) == PLAIN_DRIED


def test_qualified_step_does_not_take_values_from_another_row(make_engine):
    engine = make_engine(_TWO_DRIED, PLAIN_DRIED)
    hit = engine.search("삶아서 말린 갯나물", 50, "g")
    assert (hit["matched_name"], hit["kcal"], hit["protein_g"]) == (DRIED, 135, 10)


def test_another_ingredient_in_the_same_state_is_not_an_alternative(make_engine):
    other = "갯버섯 삶아서 말린것"
    engine = make_engine([*_TWO_DRIED, _raw(other, "갯버섯")], other)
    assert _name(engine.search("말린 갯나물", 100, "g")) == PLAIN_DRIED


@pytest.mark.parametrize("found", _retrievals(DRIED, PLAIN_DRIED), ids=" > ".join)
def test_naming_the_steps_of_the_complex_row_is_not_the_plain_one(make_engine, found):
    hit = _name(make_engine(_TWO_DRIED, *found).search("삶아서 말린 갯나물", 100, "g"))
    assert hit in (DRIED, None), hit  # never the row that was only dried


@pytest.mark.parametrize("found", _retrievals(DRIED, PLAIN_DRIED), ids=" > ".join)
@pytest.mark.parametrize("state", ["생", "구운", "튀긴", "볶은", "데친"])
def test_two_rows_in_one_state_do_not_answer_for_another(make_engine, state, found):
    assert engine_hit(make_engine, _TWO_DRIED, found, f"{state} 갯나물") is None


def engine_hit(make_engine, rows, found, spoken):
    return _name(make_engine(rows, *found).search(spoken, 100, "g"))


# ---------- two complex rows that ended in the same state ----------

SEASONED = "먹치류 먹치 육 조미하여 구운것 대표 평균"
HALF_DRIED = "먹치류 먹치 육 반정도 말린것을 구운것 대표 평균"
_FISH = [_raw(SEASONED, "먹치류", SEAFOOD, kcal=250, protein=24, carb=12, fat=11),
         _raw(HALF_DRIED, "먹치류", SEAFOOD, kcal=190, protein=30, carb=1, fat=7)]


@pytest.mark.parametrize("found", _retrievals(SEASONED, HALF_DRIED), ids=" > ".join)
def test_a_second_row_of_the_same_end_state_does_not_lose_the_food(make_engine, found):
    """구운 먹치 says nothing of seasoning or drying: the closest grilled row found answers, as it would alone."""
    assert engine_hit(make_engine, _FISH, found, "구운 먹치") == found[0]


@pytest.mark.parametrize("found", _retrievals(SEASONED, HALF_DRIED), ids=" > ".join)
@pytest.mark.parametrize("word", ["말린", "마른", "생", "찐", "튀긴"])
def test_a_step_one_of_them_went_through_is_not_the_state_of_either(make_engine, word, found):
    assert engine_hit(make_engine, _FISH, found, f"{word} 먹치") is None  # half dried, then grilled: not dried
