"""The macros of a named food are that food's own measured values, or the caller's estimate.

Synthetic rows only; each test pins one general rule of the CSV lookup, never a dataset case.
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


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV, without a vector index."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"P{number:03d}", **row})
        _clear_caches()
        return fe.FoodSearchEngine()

    yield build
    _clear_caches()


@pytest.fixture
def log_item(monkeypatch):
    """Run one item with a model estimate through the diet log's macro step (real category fallback)."""
    from engines.quicklog import diet_parser as dp

    def run(engine, food_name, amount, unit, **estimate):
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
        item = dp.DietParseItem(food_name=food_name, amount=amount, unit=unit, **estimate)
        return dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]

    return run


def _macros(hit):
    return hit["kcal"], hit["protein_g"], hit["carbs_g"], hit["fat_g"]


# ---------- a named recipe keeps its own row ----------

_QUALIFIED = [
    _row("떡볶이 치즈", "떡볶이", kcal=100, protein=4, carb=15, fat=2.5),
    _row("떡볶이 치즈로제", "떡볶이", kcal=220, protein=6, carb=30, fat=8),
    _row("떡볶이 치즈짜장", "떡볶이", kcal=230, protein=7, carb=32, fat=8),
    _row("떡볶이 치즈마라", "떡볶이", kcal=240, protein=8, carb=33, fat=8.5),
]


def test_qualified_name_is_not_replaced_by_dishes_that_only_contain_it(make_engine):
    hit = make_engine(_QUALIFIED).search("떡볶이 치즈", 100, "g")
    assert hit["matched_name"] == "떡볶이 치즈"
    assert _macros(hit) == (100.0, 4.0, 15.0, 2.5)


def test_dish_under_its_category_is_not_replaced_by_longer_dish_names(make_engine):
    hit = make_engine([
        _row("떡볶이 치즈떡볶이", "떡볶이", kcal=120, protein=5, carb=18, fat=3),
        _row("떡볶이 매운치즈떡볶이", "떡볶이", kcal=230),
        _row("떡볶이 로제치즈떡볶이", "떡볶이", kcal=240),
        _row("떡볶이 짜장치즈떡볶이", "떡볶이", kcal=250),
    ]).search("치즈떡볶이", 100, "g")
    assert _macros(hit) == (120.0, 5.0, 18.0, 3.0)


def test_qualified_name_keeps_its_row_with_a_vector_index_too(make_engine):
    engine = make_engine(_QUALIFIED)
    neighbour = SimpleNamespace(page_content="떡볶이 치즈로제", metadata={
        "food_id": "P002", "name": "떡볶이 치즈로제", "rep_name": "떡볶이", "data_type": DISH, "kcal": 220.0,
        "protein_g": 6.0, "carb_g": 30.0, "fat_g": 8.0, "basis_value": 100.0, "basis_unit": "g"})
    engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: [(neighbour, 0.1)])
    assert _macros(engine.search("떡볶이 치즈", 100, "g")) == (100.0, 4.0, 15.0, 2.5)


def test_bare_name_outlier_is_replaced_only_by_a_complete_row(make_engine):
    # the generic row is an outlier among its variants; the variant at the median has no macros
    hit = make_engine([
        _row("샐러드", kcal=15, protein=1, carb=2, fat=0.2),
        _row("샐러드 콥", "샐러드", kcal=130, protein=8, carb=6, fat=8),
        _row("샐러드 두부", "샐러드", kcal=135, protein="", carb="", fat=""),
        _row("샐러드 리코타", "샐러드", kcal=141, protein=6, carb=8, fat=9),
    ]).search("샐러드", 100, "g")
    assert hit["matched_name"] == "샐러드 콥"
    assert _macros(hit) == (130.0, 8.0, 6.0, 8.0)


def test_bare_name_keeps_its_row_when_no_complete_row_is_near_the_median(make_engine):
    blank = {"protein": "", "carb": "", "fat": ""}
    hit = make_engine([
        _row("샐러드", kcal=15, protein=1, carb=2, fat=0.2),
        _row("샐러드 콥", "샐러드", kcal=130, **blank),
        _row("샐러드 두부", "샐러드", kcal=135, **blank),
        _row("샐러드 버섯", "샐러드", kcal=140, **blank),
        _row("샐러드 튀김", "샐러드", kcal=200, protein=9, carb=12, fat=13),
    ]).search("샐러드", 100, "g")
    assert _macros(hit) == (15.0, 1.0, 2.0, 0.2)


# ---------- several rows under one name ----------

_LEAN = {"kcal": 150, "protein": 20, "carb": 8, "fat": 4}
_STARCHY = {"kcal": 150, "protein": 3, "carb": 27, "fat": 3}


def test_equal_calories_do_not_hide_different_macros(make_engine):
    engine = make_engine([_row("볶음면 해물 L", "볶음면", **_LEAN), _row("볶음면 해물 R", "볶음면", **_STARCHY)])
    assert engine.search("볶음면 해물", 100, "g") is None
    assert engine.search("볶음면 해물 L", 100, "g")["protein_g"] == 20.0  # the full name still decides


def test_the_recipe_most_rows_share_is_used(make_engine):
    engine = make_engine([
        _row("볶음면 해물 L", "볶음면", **_LEAN),
        _row("볶음면 해물 M", "볶음면", **_STARCHY),
        _row("볶음면 해물 R", "볶음면", **_STARCHY),
    ])
    assert _macros(engine.search("볶음면 해물", 100, "g")) == (150.0, 3.0, 27.0, 3.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_csv_order_does_not_choose_between_conflicting_duplicates(make_engine, reverse):
    rows = [_row("두부조림", kcal=70, protein=7, carb=4, fat=3), _row("두부조림", kcal=160, protein=7, carb=20, fat=6)]
    assert make_engine(rows[::-1] if reverse else rows).search("두부조림", 100, "g") is None


def test_duplicates_with_rounding_differences_still_match(make_engine):
    engine = make_engine([_row("두부조림", kcal=70, protein=7, carb=4, fat=3),
                          _row("두부조림", kcal=74, protein=7.3, carb=4.2, fat=3.1)])
    assert _macros(engine.search("두부조림", 200, "g")) == (140.0, 14.0, 8.0, 6.0)


@pytest.mark.parametrize("names, spoken", [
    (("두부조림", "두부조림"), "두부조림"),
    (("볶음면 해물 L", "볶음면 해물 R"), "볶음면 해물"),
])
@pytest.mark.parametrize("one, other", [
    # a third of the same 150 kcal comes from another macro
    ({"protein": 15, "carb": 15, "fat": 3.3}, {"protein": 3, "carb": 27, "fat": 3.3}),
    ({"protein": 6, "carb": 22, "fat": 4}, {"protein": 6, "carb": 10, "fat": 9.3}),
    ({"protein": 17, "carb": 8, "fat": 5.5}, {"protein": 5, "carb": 8, "fat": 10.8}),
])
def test_equal_calories_made_of_other_macros_are_another_recipe(make_engine, names, spoken, one, other):
    rep = spoken.split()[0]
    engine = make_engine([_row(names[0], rep, kcal=150, **one), _row(names[1], rep, kcal=150, **other)])
    assert engine.search(spoken, 100, "g") is None


@pytest.mark.parametrize("one, other", [
    # ordinary variation between two cooks
    ({"kcal": 150, "protein": 8, "carb": 20, "fat": 4.2}, {"kcal": 150, "protein": 11, "carb": 17, "fat": 4.2}),
    # one recipe with more water: every value is lower, the composition is the same
    ({"kcal": 100, "protein": 5, "carb": 16, "fat": 1.8}, {"kcal": 135, "protein": 6.8, "carb": 21.6, "fat": 2.4}),
    # hardly any energy: its composition means nothing
    ({"kcal": 3, "protein": 0.1, "carb": 0.6, "fat": 0}, {"kcal": 8, "protein": 1.5, "carb": 0.5, "fat": 0}),
    ({"kcal": 2, "protein": 0, "carb": 2, "fat": 0}, {"kcal": 6, "protein": 0, "carb": 2.2, "fat": 0}),
])
def test_one_recipe_measured_twice_still_matches(make_engine, one, other):
    hit = make_engine([_row("두부조림", **one), _row("두부조림", **other)]).search("두부조림", 100, "g")
    assert hit["protein_g"] in (one["protein"], other["protein"])


@pytest.mark.parametrize("recipes", [
    # the lean recipe is also the wetter one: at equal energy 28 % of it comes from another macro
    [(100, 9.5, 7.8, 3.4), (160, 4, 18, 8)],
    # each row is near the median of every macro, yet no two rows agree
    [(150, 7, 12.5, 7.8), (150, 18, 7, 5.5), (150, 12.5, 18, 3.2)],
    # a light soup: 10 g or 3 g of protein in one bowl
    [(25, 3.4, 1, 0.8), (25, 1, 3.4, 0.8)],
    # a row that does not state its protein cannot decide between 20 g and 9 g
    [(150, 20, 8, 4.2), (150, 9, 13.5, 6.6), (150, "", 10, "")],
])
def test_no_recipe_is_chosen_when_the_measured_rows_disagree(make_engine, recipes):
    rows = [_row("두부조림", kcal=kcal, protein=protein, carb=carb, fat=fat) for kcal, protein, carb, fat in recipes]
    assert make_engine(rows).search("두부조림", 100, "g") is None


def test_rows_that_state_different_macros_do_not_contradict_each_other(make_engine):
    blank = {"kcal": "", "protein": "", "carb": "", "fat": ""}
    engine = make_engine([_row("두부조림", **{**blank, "protein": 5}), _row("두부조림", **{**blank, "carb": 10}),
                          _row("두부조림", kcal=80, protein=5, carb=10, fat=2.2)])
    assert _macros(engine.search("두부조림", 100, "g")) == (80.0, 5.0, 10.0, 2.2)


def test_outlier_is_not_replaced_by_one_of_two_conflicting_duplicates(make_engine):
    engine = make_engine([
        _row("샐러드", kcal=15, protein=1, carb=2, fat=0.2),
        _row("샐러드 콥", "샐러드", kcal=130, protein=8, carb=6, fat=8),
        _row("샐러드 콥", "샐러드", kcal=130, protein=2, carb=26, fat=2),
        _row("샐러드 리코타", "샐러드", kcal=141, protein=6, carb=8, fat=9),
    ])
    assert engine.search("샐러드", 100, "g") is None


# ---------- the same rule with a vector index ----------

def _with_index(engine):
    """The engine with a vector index whose own hits add nothing to the rows the CSV names."""
    engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: [])
    return engine


@pytest.mark.parametrize("reverse", [False, True])
def test_vector_hit_with_a_conflicting_duplicate_keeps_the_model_estimate(make_engine, log_item, reverse):
    rows = [_row("두부조림", **_LEAN), _row("두부조림", **_STARCHY)]
    engine = _with_index(make_engine(rows[::-1] if reverse else rows))
    assert engine.search("두부조림", 100, "g") is None
    logged = log_item(engine, "두부조림", 100, "g", protein_g=8.0, carbs_g=5.0, fat_g=4.0)
    assert (logged.source, logged.protein_g, logged.carbs_g, logged.fat_g) == (None, 8.0, 5.0, 4.0)


def test_vector_hit_yields_to_the_recipe_most_duplicates_share(make_engine):
    engine = _with_index(make_engine([_row("두부조림", **_LEAN), *(_row("두부조림", **_STARCHY) for _ in range(2))]))
    assert _macros(engine.search("두부조림", 100, "g")) == (150.0, 3.0, 27.0, 3.0)


def test_vector_hit_that_agrees_with_its_duplicates_is_kept(make_engine):
    engine = _with_index(make_engine([_row("두부조림", kcal=70, protein=7, carb=4, fat=3),
                                      _row("두부조림", kcal=74, protein=7.3, carb=4.2, fat="")]))
    assert _macros(engine.search("두부조림", 200, "g")) == (140.0, 14.0, 8.0, 6.0)


# ---------- rows with a blank macro ----------

def test_complete_row_of_the_same_recipe_is_used_when_the_unit_row_has_a_blank(make_engine):
    hit = make_engine([
        _row("검은콩수프", kcal=80, protein=5, carb=10, fat="", basis="g"),
        _row("검은콩수프", kcal=80, protein=5, carb=10, fat=2.2, basis="ml"),
    ]).search("검은콩수프", 100, "g")
    assert _macros(hit) == (80.0, 5.0, 10.0, 2.2)


@pytest.mark.parametrize("unit", ["g", "ml"])
def test_row_with_blanks_still_counts_as_a_conflicting_recipe(make_engine, unit):
    engine = make_engine([
        _row("검은콩수프", kcal="", protein=12, carb="", fat="", basis="g"),
        _row("검은콩수프", kcal=80, protein=5, carb=10, fat=2.2, basis="ml"),
    ])
    assert engine.search("검은콩수프", 100, unit) is None


def test_the_other_basis_does_not_settle_a_conflict_between_incomplete_rows(make_engine):
    engine = make_engine([
        _row("수프 단호박수프 L", "수프", kcal=40, protein=1, carb=6, fat="", basis="g"),
        _row("수프 단호박수프 XL", "수프", kcal=120, protein=3, carb=15, fat="", basis="g"),
        *(_row(f"수프 단호박수프{size}", "수프", kcal=45, protein=1, carb=6, fat=1.8, basis="ml")
          for size in (" S", " M", " R")),
    ])
    assert engine.search("단호박수프", 100, "g") is None
    assert engine.search("단호박수프", 100, "ml")["kcal"] == 45.0


@pytest.mark.parametrize("complete, sparse", [
    # blanks are unknown, not 0: everything the sparse row does say agrees with the complete one
    ({"kcal": 80, "protein": 5, "carb": 10, "fat": 2.2}, {"kcal": "", "protein": 5, "carb": "", "fat": ""}),
    # a spirit: its energy is in none of the three macros
    ({"kcal": 130, "protein": 0, "carb": 0, "fat": 0}, {"kcal": "", "protein": 0, "carb": 0, "fat": 0}),
])
def test_blank_calories_do_not_contradict_a_complete_duplicate(make_engine, complete, sparse):
    engine = make_engine([_row("두부조림", **sparse), _row("두부조림", **complete)])
    assert engine.search("두부조림", 100, "g")["kcal"] == complete["kcal"]


@pytest.mark.parametrize("kcal", [90, ""])
@pytest.mark.parametrize("name, rep, spoken", [
    ("두부조림", "두부조림", "두부조림"),
    ("조림 두부", "조림", "두부조림"),  # MFDS word order
])
def test_row_with_blanks_does_not_erase_the_model_estimate(make_engine, log_item, name, rep, spoken, kcal):
    others = [_row(f"{kind} 조림", "조림", kcal=90, protein=3, carb=12, fat=4)
              for kind in ("감자", "연근", "우엉", "고등어", "갈치")]
    engine = make_engine(others + [_row(name, rep, kcal=kcal, protein=7, carb="", fat="")])
    assert engine.search(spoken, 100, "g") is None
    assert fe.category_nutrition("버섯조림", 100, "g")["protein_g"] == 3.0  # the category itself is usable
    logged = log_item(engine, spoken, 100, "g", protein_g=8.0, carbs_g=5.0, fat_g=4.0)
    assert (logged.source, logged.protein_g, logged.carbs_g, logged.fat_g) == (None, 8.0, 5.0, 4.0)


def test_cooked_row_is_never_completed_with_dried_values(make_engine):
    nuts = {"rep": "땅콩", "data_type": RAW, "category": "견과 및 종실류"}
    engine = make_engine([
        _row("땅콩 말린것", kcal=560, protein=25, carb=20, fat=46, **nuts),
        _row("땅콩 말린것을 삶은것", kcal=400, protein=16, carb=16, fat="", **nuts),
    ])
    assert engine.search("땅콩", 100, "g") is None
    assert engine.search("땅콩 말린것", 100, "g")["fat_g"] == 46.0


# ---------- the category median is for foods no row names ----------

_SOUPS = [_row(f"{kind} 수프", "수프", kcal=kcal, protein=1, carb=6, fat=2)
          for kind, kcal in (("감자", 50), ("양파", 45), ("당근", 48), ("호박", 52), ("버섯", 47))]
_CONFLICT = [_row("검은콩수프", kcal=80, protein=7, carb=8, fat=2, basis="g"),
             _row("검은콩수프", kcal=75, protein=2, carb=3, fat=6, basis="ml")]


def test_category_median_does_not_settle_a_conflicting_recipe(make_engine, log_item):
    engine = make_engine(_SOUPS + _CONFLICT)
    assert engine.search("검은콩수프", 140, "g") is None
    assert fe.category_nutrition("검은콩수프", 140, "g") is None
    logged = log_item(engine, "검은콩수프", 140, "g", protein_g=6.0, carbs_g=9.0, fat_g=4.0)
    assert (logged.source, logged.protein_g, logged.carbs_g, logged.fat_g) == (None, 6.0, 9.0, 4.0)


def test_category_median_does_not_settle_raw_or_cooked(make_engine):
    noodles = [_row(f"{kind} 국수", "국수", kcal=80) for kind in ("잔치", "비빔", "콩", "열무", "김치")]
    raw = [_row(f"메밀국수 {state}", "메밀국수", kcal=kcal, data_type=RAW, category="곡류")
           for state, kcal in (("생것", 285), ("삶은것", 115))]
    engine = make_engine(noodles + raw)
    assert engine.search("메밀국수", 200, "g") is None
    assert fe.category_nutrition("메밀국수", 200, "g") is None
    assert fe.category_nutrition("도토리국수", 100, "g")["kcal"] == 80.0


def test_category_median_still_covers_a_food_no_row_names(make_engine):
    make_engine(_SOUPS + _CONFLICT)
    hit = fe.category_nutrition("토마토수프", 100, "g")
    assert (hit["category"], hit["protein_g"], hit["fat_g"]) == ("수프", 1.0, 2.0)


def test_category_median_does_not_replace_an_estimate_when_the_basis_differs(make_engine, log_item):
    lattes = [_row(f"커피 {kind} 라떼", "커피", kcal=90, protein=1, carb=15, fat=3, basis="ml")
              for kind in ("고구마", "녹차", "딸기", "흑임자", "민트")]
    engine = make_engine(lattes + [
        _row("커피 바닐라라떼 아이스 L", "커피", kcal=45, protein=2, carb=7, fat=1, basis="ml")])
    logged = log_item(engine, "바닐라라떼", 130, "g", protein_g=3.0, carbs_g=10.0, fat_g=2.0)
    assert (logged.source, logged.protein_g, logged.carbs_g, logged.fat_g) == (None, 3.0, 10.0, 2.0)
    by_volume = log_item(engine, "바닐라라떼", 100, "ml", protein_g=3.0, carbs_g=10.0, fat_g=2.0)
    assert (by_volume.source, by_volume.protein_g, by_volume.kcal) == ("db", 2.0, 45.0)
