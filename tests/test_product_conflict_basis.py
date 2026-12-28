"""A product named with its own label is not answered with a sibling product of the same family.

누리바(검은콩) and 누리바(아몬드) are two products: a shared family name, a near embedding or a fitting unit
does not make one the other. A row that is explicitly that product, or one that does not say which product it
is, may answer; otherwise the caller's estimate stands. Words in parentheses that name no other product (size,
amount, temperature, origin, another name of the food) change nothing.

Invented products on synthetic rows and an in-memory index. The last section reads the shipped catalog.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="누리바", *, kcal=400.0, protein=8.0, carb=60.0, fat=14.0, basis="g", data_type=DISH, category=""):
    return {"name": name, "rep_name": rep, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_of(engine, *names):
    """A vector index that returns these rows for every query, the closest one first."""
    found = [(engine._canonical_index.lookup_name(name).to_document(), 0.04 + rank / 100)
             for rank, name in enumerate(names)]
    return SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV and an index that returns `nearest` (default: every row, in order)."""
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
                writer.writerow({"food_id": f"B{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        engine._vector_store = _index_of(engine, *(nearest or dict.fromkeys(row["name"] for row in rows)))
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


# the sibling is the closest vector and has the protein of another recipe
_SIBLING = _row("누리바(아몬드)", kcal=520, protein=30, carb=30, fat=31)


# ---------- a sibling product is not the answer ----------

@pytest.mark.parametrize("basis, amount, unit", [
    ("g", 50, "g"), ("ml", 50, "ml"), ("g", 1, "개"), ("g", 2, "봉지"), ("ml", 1, "병"), ("g", None, None)])
def test_a_fitting_unit_does_not_make_a_sibling_the_named_product(make_engine, basis, amount, unit):
    engine = make_engine([{**_SIBLING, "basis_unit": basis}])
    assert _name(engine.search("누리바(검은콩)", amount, unit)) is None


@pytest.mark.parametrize("spoken, sibling", [
    ("누리바(무가당)", "누리바(가당)"),  # one is written inside the other
    ("누리바(초코 제로)", "누리바(초코 오리지널)"),  # they share a word
    ("누리바(카카오 90%)", "누리바(카카오 70%)"),
    ("누리바 (검은콩)", "누리바 (아몬드)"),
    ("누리바(검은콩, 2개입)", "누리바(아몬드, 2개입)"),  # the same package
    ("누리바(검은콩) 2개", "누리바(아몬드)"),
])
def test_labels_are_compared_as_whole_words(make_engine, spoken, sibling):
    assert _name(make_engine([_row(sibling)]).search(spoken, 100, "g")) is None


def test_another_member_of_the_family_does_not_step_in_for_the_sibling(make_engine):
    engine = make_engine([_SIBLING, _row("누리바 라이트"), _row("누리바 라이트(검은콩)")])
    assert _name(engine.search("누리바(검은콩)", 100, "g")) is None


@pytest.mark.parametrize("spoken", ["누리바(검은콩)", "누리바(아몬드)"])
def test_the_answer_does_not_depend_on_having_a_vector_index(make_engine, spoken):
    engine = make_engine([_SIBLING])
    with_index = _name(engine.search(spoken, 100, "g"))
    engine._vector_store = None
    assert with_index == _name(engine.search(spoken, 100, "g"))


def test_the_log_keeps_the_whole_estimate(make_engine, monkeypatch):
    engine = make_engine([_SIBLING])
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)

    def log(name):
        item = dp.DietParseItem(food_name=name, amount=50, unit="g", protein_g=4.0, carbs_g=30.0, fat_g=7.0)
        done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
        return done.source, done.protein_g, done.carbs_g, done.fat_g

    assert log("누리바(검은콩)") == (None, 4.0, 30.0, 7.0)
    assert log("누리바(아몬드)") == ("db", 15.0, 15.0, 15.5)


# ---------- the compatible row behind the sibling is ----------

@pytest.mark.parametrize("compatible", ["누리바 검은콩", "검은콩 누리바", "누리바(검은콩)", "누리바(검은콩/서리태)", "누리바"])
@pytest.mark.parametrize("unit, sibling_basis", [("g", "g"), ("ml", "ml")])
def test_a_compatible_row_beats_a_closer_sibling_in_the_logged_unit(make_engine, compatible, unit, sibling_basis):
    engine = make_engine([{**_SIBLING, "basis_unit": sibling_basis}, _row(compatible)])
    hit = engine.search("누리바(검은콩)", 50, unit)
    assert (_name(hit), hit["protein_g"], hit["kcal"]) == (compatible, 4.0, 200.0)


def test_the_row_that_names_the_label_beats_the_one_that_does_not(make_engine):
    engine = make_engine([_SIBLING, _row("누리바", protein=10), _row("누리바 검은콩")])
    assert _name(engine.search("누리바(검은콩)", 100, "g")) == "누리바 검은콩"


def test_the_named_product_is_found_even_if_the_index_missed_it(make_engine):
    engine = make_engine([_SIBLING, _row("누리바(검은콩)")], _SIBLING["name"])
    assert _name(engine.search("누리 바(검은콩)", 100, "g")) == "누리바(검은콩)"  # another spacing


def test_the_plain_row_does_not_settle_a_product_whose_own_rows_conflict(make_engine):
    engine = make_engine([
        _SIBLING, _row("누리바"),
        _row("누리바(검은콩)", kcal=400, protein=40, carb=30, fat=13),
        _row("누리바(검은콩)", kcal=400, protein=5, carb=65, fat=13)], _SIBLING["name"], "누리바")
    assert _name(engine.search("누리 바(검은콩)", 100, "g")) is None


# ---------- what stays as it was ----------

@pytest.mark.parametrize("amount, unit", [(50, "g"), (3, "개"), (1, "봉지"), (None, None)])
def test_the_exact_product_is_scaled_from_its_own_row(make_engine, amount, unit):
    hit = make_engine([_SIBLING, _row("누리바(검은콩)")]).search("누리바(검은콩)", amount, unit)
    assert _name(hit) == "누리바(검은콩)"
    assert hit["protein_g"] == round(8.0 * hit["resolved_grams"] / 100, 1)


@pytest.mark.parametrize("spoken, name, rep", [
    ("누리바", "누리바(아몬드)", "누리바"),  # no product was named
    ("누리바 아몬드", "누리바(아몬드)", "누리바"),
    ("아몬드 누리바(수제)", "누리바(아몬드)", "누리바"),  # its label is told outside the parentheses
    ("누리바(수제)", "누리바 아몬드", "누리바"),  # the row has no label to contradict
    ("누리바(대)", "누리바(소)", "누리바"),  # size, package, amount, temperature
    ("누리바(조각)", "누리바(아몬드)", "누리바"),
    ("누리바(3개입)", "누리바(아몬드)", "누리바"),
    ("누리바(50g)", "누리바(아몬드)", "누리바"),
    ("누리바(검은콩)", "누리바(미니)", "누리바"),
    ("누리바(검은콩)", "누리바(Tall)", "누리바"),
    ("누리바(ICED)", "누리바(HOT)", "누리바"),
    ("누리바(국내산)", "누리바(수입산)", "누리바"),  # where it was grown
    ("누리바(구운것)", "누리바(아몬드)", "누리바"),  # a state is no product
    ("누리볶음(매운맛)", "누리볶음(누리갈비)", "누리볶음(누리갈비)"),  # another name of the whole family
    ("누리갈비(매운맛)", "누리볶음(누리갈비/누리구이)", "누리볶음"),  # one of its listed names
    ("누리바(계란)", "누리바(달걀)", "누리바"),  # two words or spellings for one thing
    ("누리바(소세지)", "누리바(소시지)", "누리바"),
])
def test_a_note_that_names_no_other_product_changes_nothing(make_engine, spoken, name, rep):
    assert _name(make_engine([_row(name, rep)]).search(spoken, 100, "g")) == name


def test_an_ingredient_is_still_judged_by_its_state(make_engine):
    engine = make_engine([
        _row("돌감자(왕감자) 삶은것", "돌감자(왕감자)", kcal=80, protein=2, carb=18, fat=0.1, data_type=RAW,
             category="감자 및 전분류"),
        _row("돌감자(왕감자) 생것", "돌감자(왕감자)", kcal=70, protein=2, carb=16, fat=0.1, data_type=RAW,
             category="감자 및 전분류")])
    assert _name(engine.search("삶은 돌감자", 100, "g")) == "돌감자(왕감자) 삶은것"
    assert _name(engine.search("돌감자(생것)", 100, "g")) == "돌감자(왕감자) 생것"


# ---------- the shipped catalog ----------

@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, names of the labelled dishes) over the real CSV. A dish that is its own rep_name is left out:
    its note is another name of the family (쌀죽(흰죽)), whose row may give way to the median of its variants."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            names = Counter((row["name"], row["rep_name"]) for row in csv.DictReader(handle) if row["data_type"] == DISH)
        yield fe.FoodSearchEngine(), [
            name for (name, rep), count in names.items()
            if count == 1 and name != rep and re.search(r"[가-힣]\([가-힣][^()]*\)$", name)]
    _clear_caches()


def test_catalog_labelled_dishes_still_find_themselves(catalog, monkeypatch):
    """The worst retrieval: the index returns only the other products of the family."""
    engine, labelled = catalog
    wrong = []
    for name in labelled:
        family = name[:name.rindex("(") + 1]
        siblings = [other for other in labelled if other != name and other.startswith(family)]
        monkeypatch.setattr(engine, "_vector_store", _index_of(engine, *siblings))
        if (hit := _name(engine.search(name, 100, "g"))) != name:
            wrong.append(f"{name} -> {hit}")
    assert len(labelled) > 30
    assert wrong == []


@pytest.mark.parametrize("spoken, sibling", [
    ("베이글 플레인 베이글(통밀)", "베이글 플레인 베이글(파베이크)"),
    ("닭튀김 다리(순살)", "닭튀김 다리(넓적다리)"),
])
def test_catalog_sibling_answered_for_an_unlisted_product_without_the_rule(catalog, monkeypatch, spoken, sibling):
    engine, _ = catalog
    monkeypatch.setattr(engine, "_vector_store", _index_of(engine, sibling))
    assert _name(engine.search(spoken, 100, "g")) is None
    monkeypatch.setattr(fe, "_is_sibling_product", lambda *_args: False)
    assert _name(engine.search(spoken, 100, "g")) == sibling
