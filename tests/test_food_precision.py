"""The macros of a named food are that food's own measured values, or the caller's estimate.

Each test pins one general rule of the CSV lookup on synthetic rows. The last section checks the same
rules on the shipped public catalog and reads every expected value from its rows.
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


# ---------- rows per 100 g and per 100 ml of one dish ----------

def _in_both_units(name, by_weight, by_volume):
    """The rows of one name per 100 g and per 100 ml, each given as (kcal, protein, carb, fat)."""
    return [_row(name, kcal=kcal, protein=protein, carb=carb, fat=fat, basis=basis)
            for basis, (kcal, protein, carb, fat) in (("g", by_weight), ("ml", by_volume))]


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("by_weight, by_volume", [
    # an energy-rich dish: a third less protein is only 6 % of its energy
    ((420, 20, 35, 22.2), (420, 14, 41, 22.2)),
    # the same composition, but 80 kcal less in the same volume
    ((500, 12, 48, 29), (420, 10, 40, 24.4)),
    ((160, 3.2, 35, 0.4), (115, 2.3, 25, 0.3)),
])
def test_close_energy_ratios_do_not_excuse_different_values_by_volume(make_engine, log_item, unit, by_weight, by_volume):
    engine = make_engine(_in_both_units("두부강정", by_weight, by_volume))
    assert engine.search("두부강정", 100, unit) is None
    # 120 kcal: above 150 per 100 ml the diet log takes any ml item for an implausible drink
    logged = log_item(engine, "두부강정", 100, unit, protein_g=6.0, carbs_g=15.0, fat_g=4.0)
    assert (logged.source, logged.protein_g, logged.carbs_g, logged.fat_g) == (None, 6.0, 15.0, 4.0)


@pytest.mark.parametrize("unit", ["g", "ml"])
def test_small_differences_that_make_another_composition_are_refused_too(make_engine, unit):
    # every value is within 1 g, yet more than a quarter of the energy of this thin soup is no longer fat
    engine = make_engine(_in_both_units("조개탕", (25, 1, 2.5, 1.2), (25, 1.9, 3.4, 0.4)))
    assert engine.search("조개탕", 100, unit) is None


@pytest.mark.parametrize("unit, kcal, protein", [("g", 100.0, 5.0), ("ml", 92.0, 4.6)])
def test_rows_that_agree_in_both_units_follow_the_logged_unit(make_engine, unit, kcal, protein):
    engine = make_engine(_in_both_units("조개탕", (100, 5, 14, 2.6), (92, 4.6, 13, 2.4)))
    hit = engine.search("조개탕", 100, unit)
    assert (hit["basis_unit"], hit["kcal"], hit["protein_g"]) == (unit, kcal, protein)


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("by_volume", [
    {"kcal": 40, "protein": 3, "carb": 3, "fat": 1.8},  # too thin to be the same dish
    {"kcal": 100, "protein": 14, "carb": 3, "fat": 3.5},  # as dense, but lean instead of starchy
])
def test_another_recipe_by_volume_is_still_refused(make_engine, unit, by_volume):
    engine = make_engine([_row("조개탕", kcal=100, protein=5, carb=14, fat=2.6, basis="g"),
                          _row("조개탕", basis="ml", **by_volume)])
    assert engine.search("조개탕", 100, unit) is None


@pytest.mark.parametrize("unit", ["g", "ml", "잔"])
def test_a_near_zero_drink_is_one_drink_in_both_units(make_engine, unit):
    engine = make_engine([_row("둥굴레차", kcal=4, protein=0.2, carb=0.5, fat=0, basis="g"),
                          _row("둥굴레차", kcal=0, protein=0, carb="", fat="", basis="ml")])
    assert engine.search("둥굴레차", 100, unit)["matched_name"] == "둥굴레차"


# ---------- raw ingredients: the food, its variety and its cooking state ----------

SEAFOOD = "어패류 및 기타 수산물"


def _raw(name, rep, category="채소류", **values):
    return _row(name, rep, data_type=RAW, category=category, **values)


_INGREDIENTS = [
    _raw("돌감자 수미 생것", "돌감자", "감자 및 전분류", kcal=70),
    _raw("돌감자 수미 삶은것", "돌감자", "감자 및 전분류", kcal=80),
    _raw("돌감자 자색 삶은것", "돌감자", "감자 및 전분류", kcal=82),
    _raw("돌감자 줄기 데친것", "돌감자", kcal=20),
    _raw("큰버섯(왕버섯) 생것", "큰버섯(왕버섯)", "버섯류", kcal=90),
    _raw("큰버섯(왕버섯) 구운것(팬)", "큰버섯(왕버섯)", "버섯류", kcal=95),
    _raw("둥근콩 수입산(인도산) 말린것", "둥근콩", "두류", kcal=370),
    _raw("둥근콩 수입산(인도산) 말린것을 삶은 것", "둥근콩", "두류", kcal=180),
    _raw("돼지고기 뱃살(뱃살) 구운것(팬)", "돼지고기", "육류", kcal=480),
    _raw("돼지고기 뱃살(토시살) 생것", "돼지고기", "육류", kcal=140),
    _raw("돼지고기 등심 구운것(팬)", "돼지고기", "육류", kcal=184),
    _raw("소고기 한우 등심 구운것(팬)", "소고기", "육류", kcal=400),
    _raw("은어류 은어 육 생것 대표 평균", "은어류", SEAFOOD, kcal=110),
    _raw("은어류 은어 육 생것 부산 5월", "은어류", SEAFOOD, kcal=112),
    _raw("은어류 은어 육 구운것 대표 평균", "은어류", SEAFOOD, kcal=190),
    _raw("은어류 은어 육 말린것 대표 평균", "은어류", SEAFOOD, kcal=330),
    _raw("은어류 은어 내장 생것 대표 평균", "은어류", SEAFOOD, kcal=260),
    _raw("멸류 잔멸 전체 생것 대표 평균", "멸류", SEAFOOD, kcal=100),
    _raw("멸류 잔멸 전체 말린것 대표 평균", "멸류", SEAFOOD, kcal=260),
]


@pytest.mark.parametrize("spoken, expected", [
    ("삶은 돌감자", "돌감자 수미 삶은것"),  # only varieties were measured in this state
    ("삶은돌감자", "돌감자 수미 삶은것"),
    ("왕버섯", "큰버섯(왕버섯) 생것"),  # the other name of the food
    ("구운 왕버섯", "큰버섯(왕버섯) 구운것(팬)"),  # how it was grilled
    ("군왕버섯", "큰버섯(왕버섯) 구운것(팬)"),
    ("둥근콩", "둥근콩 수입산(인도산) 말린것을 삶은 것"),  # where it was grown
    ("삶은 둥근콩", "둥근콩 수입산(인도산) 말린것을 삶은 것"),
    ("말린 둥근콩", "둥근콩 수입산(인도산) 말린것"),
    ("건둥근콩", "둥근콩 수입산(인도산) 말린것"),  # dried, as the user said: not swapped for the boiled row
    ("구운 뱃살", "돼지고기 뱃살(뱃살) 구운것(팬)"),
    ("돼지고기 등심 구운것", "돼지고기 등심 구운것(팬)"),
    ("구운 한우 등심", "소고기 한우 등심 구운것(팬)"),
    ("은어", "은어류 은어 육 생것 대표 평균"),
    ("생은어", "은어류 은어 육 생것 대표 평균"),
    ("구운 은어", "은어류 은어 육 구운것 대표 평균"),
    ("마른 은어", "은어류 은어 육 말린것 대표 평균"),
    ("말린 잔멸", "멸류 잔멸 전체 말린것 대표 평균"),
])
def test_an_ingredient_is_found_by_its_name_and_state(make_engine, spoken, expected):
    assert make_engine(_INGREDIENTS).search(spoken, 100, "g")["matched_name"] == expected


@pytest.mark.parametrize("spoken", [
    "데친 돌감자",  # only its stem was measured blanched
    "튀긴 돌감자",  # not measured: never another state
    "구운 등심",  # pork or beef
    "구운 토시살",  # measured raw only
    "찐 은어",
    "잔멸",  # sold fresh and dried whole: 100 or 260 kcal
])
def test_an_unmeasured_or_ambiguous_state_is_refused(make_engine, spoken):
    engine = make_engine(_INGREDIENTS)
    assert engine.search(spoken, 100, "g") is None
    assert fe.category_nutrition(spoken, 100, "g") is None


@pytest.mark.parametrize("grilled, expected", [
    ({"kcal": 170, "protein": 30, "carb": 0.2, "fat": 5}, 170.0),
    ({"kcal": 360, "protein": 29, "carb": 28, "fat": 14}, None),  # grilling adds no starch: it was coated
])
def test_a_coated_fish_is_not_a_plainly_grilled_one(make_engine, grilled, expected):
    engine = make_engine([
        _raw("은어류 은어 육 생것 대표 평균", "은어류", SEAFOOD, kcal=110, protein=20, carb=0.1, fat=3),
        _raw("은어류 은어 육 구운것 대표 6월", "은어류", SEAFOOD, **grilled)])
    hit = engine.search("구운 은어", 100, "g")
    assert (hit and hit["kcal"]) == expected


def test_a_group_name_does_not_pick_one_of_its_species(make_engine):
    engine = make_engine([
        _raw("장어류 갯장어 육 생것 대표 평균", "장어류", SEAFOOD, kcal=160),
        _raw("장어류 갯장어 육 생것 부산 5월", "장어류", SEAFOOD, kcal=162),
        _raw("장어류 민물장어 육 생것 대표 평균", "장어류", SEAFOOD, kcal=250),
        _raw("장어류 민물장어 육 구운것 대표 평균", "장어류", SEAFOOD, kcal=262)])
    assert engine.search("장어", 100, "g") is None
    assert engine.search("구운 장어", 100, "g") is None
    assert engine.search("민물장어", 100, "g")["kcal"] == 250.0


def test_a_shoot_is_not_the_grain_of_the_same_plant(make_engine):
    engine = make_engine([
        _raw("돌수수 찰돌수수 생것", "돌수수", "곡류", kcal=140), _raw("돌수수 순 생것", "돌수수", kcal=40),
        _raw("콩잎 잎 생것", "콩잎", kcal=90)])
    assert engine.search("돌수수", 100, "g") is None
    assert engine.search("돌수수 순", 100, "g")["kcal"] == 40.0
    assert engine.search("콩잎", 100, "g")["kcal"] == 90.0  # here the leaf is the food


def test_other_dishes_do_not_stand_for_a_plainly_cooked_ingredient(make_engine):
    # "삶은 돌감자" ends like 감자 dishes, but fries say nothing about a boiled potato
    fries = [_row(f"{kind} 돌감자", kcal=290) for kind in ("매콤", "치즈", "갈릭", "양념", "버터")]
    engine = make_engine(fries + [_INGREDIENTS[0]])
    assert engine.search("삶은돌감자", 100, "g") is None
    assert fe.category_nutrition("삶은돌감자", 100, "g") is None
    assert fe.category_nutrition("허니돌감자", 100, "g")["kcal"] == 290.0


# ---------- 생 / 날 / 군 / 건 also begin the names of other foods ----------

_GRILLED_BEEF = _raw("소 구운것", "소", "육류", kcal=250)
_DRIED_BREAD = _raw("빵 말린것", "빵", "곡류", kcal=300)


@pytest.mark.parametrize("rows, spoken, expected", [
    # 군소 is a sea hare, not grilled (군) beef (소)
    ([_raw("군소류 군소 육 데친것 대표 평균", "군소류", SEAFOOD, kcal=60), _GRILLED_BEEF], "군소",
     "군소류 군소 육 데친것 대표 평균"),
    # 건빵 is a biscuit, not dried (건) bread (빵)
    ([_row("건빵(보리)", "건빵", kcal=400), _DRIED_BREAD], "건빵", "건빵(보리)"),
    # the table knows the whole name, but has no row for it alone: still not the other food
    ([_raw("군소류 군소 육 말린것 대표 평균", "군소류", SEAFOOD, kcal=280), _GRILLED_BEEF], "군소", None),
    ([_row("건빵 보리", "건빵"), _row("건빵 별사탕", "건빵"), _DRIED_BREAD], "건빵", None),
    # no row has the whole name: the prefix is the state
    ([_DRIED_BREAD], "건빵", "빵 말린것"),
])
def test_a_weak_prefix_does_not_split_the_name_of_another_food(make_engine, rows, spoken, expected):
    hit = make_engine([*rows, _row("두부조림")]).search(spoken, 100, "g")
    assert (hit and hit["matched_name"]) == expected


@pytest.mark.parametrize("spoken, kcal", [("건둥근콩", 370.0), ("건강둥근콩", 180.0)])  # 건강: healthy, not dried
def test_only_a_dried_food_keeps_the_dried_row_of_a_vector_hit(make_engine, spoken, kcal):
    engine = make_engine(_INGREDIENTS)
    dried = engine._canonical_index.lookup_name("둥근콩 수입산(인도산) 말린것").to_document()
    engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: [(dried, 0.05)])
    assert engine.search(spoken, 100, "g")["kcal"] == kcal


# ---------- one dish name, two spellings ----------

@pytest.mark.parametrize("listed, rep, spoken", [
    ("냉이국", "냉이국", "냉잇국"), ("냉잇국", "냉잇국", "냉이국"), ("돈가스 유자", "돈가스", "유자돈까스"),
    ("주꾸미무침", "주꾸미무침", "쭈꾸미무침"), ("두부찌개", "두부찌개", "두부찌게"),
])
def test_a_spelling_variant_names_the_same_dish(make_engine, listed, rep, spoken):
    assert make_engine([_row(listed, rep, kcal=77)]).search(spoken, 100, "g")["kcal"] == 77.0


def test_a_spelling_that_could_be_two_rows_is_refused(make_engine):
    engine = make_engine([_row("오뎅무침", kcal=90), _row("어묵무침", kcal=95)])
    assert engine.search("어묵무침", 100, "g")["kcal"] == 95.0  # as written
    engine = make_engine([_row("쭈꾸미찌개", kcal=90), _row("주꾸미찌개", kcal=95)])
    assert engine.search("주꾸미찌게", 100, "g") is None


@pytest.mark.parametrize("spoken", ["쭈꾸미무침", "주꾸미무침"])
def test_two_unmeasured_spellings_do_not_look_each_other_up_forever(make_engine, spoken):
    blank = {"kcal": "", "protein": "", "carb": "", "fat": ""}
    engine = make_engine([_row("무침 쭈꾸미", "무침", **blank), _row("무침 주꾸미", "무침", **blank), _row("두부조림")])
    assert engine.search(spoken, 100, "g") is None


def test_a_refused_dish_stays_refused_under_its_other_spelling(make_engine):
    soups = [_row(f"{kind}국", kcal=30) for kind in ("감자", "호박", "버섯", "당근", "양파")]
    engine = make_engine(soups + [_row("순무국", **_LEAN), _row("순무국", **_STARCHY)])
    assert engine.search("순뭇국", 100, "g") is None
    assert fe.category_nutrition("순뭇국", 100, "g") is None


# ---------- the shipped public catalog: expected values are read from its own rows ----------

@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, rows) over the real CSV, without a vector index."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        yield fe.FoodSearchEngine(), rows
    _clear_caches()


def _measured(rows, name, basis=None):
    return [(float(r["kcal"]), float(r["protein_g"]), float(r["carb_g"]), float(r["fat_g"])) for r in rows
            if r["name"] == name and basis in (None, r["basis_unit"])
            and all(r[key] for key in ("kcal", "protein_g", "carb_g", "fat_g"))]


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("name", ["비빔밥", "짬뽕밥", "오곡밥", "칼국수 해물", "된장찌개 냉이"])
def test_catalog_dish_uses_the_row_of_the_logged_unit(catalog, name, unit):
    engine, rows = catalog
    hit = engine.search(name, 100, unit)
    assert hit["basis_unit"] == unit
    assert [_macros(hit)] == _measured(rows, name, unit)


def test_catalog_serving_is_scaled_from_the_weighed_row(catalog):
    engine, rows = catalog
    hit = engine.search("오곡밥", 1, "공기")
    (kcal, *_), = _measured(rows, "오곡밥", "g")
    assert hit["kcal"] == pytest.approx(kcal * hit["resolved_grams"] / 100, abs=0.06)


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("name", [
    "설렁탕", "갈비탕", "김치찌개", "떡볶이", "멸치볶음",
    # one composition at two densities, or two close recipes: the strict rule refuses these as well
    "쌀밥", "현미밥", "보리밥", "된장찌개", "깍두기", "감자조림", "칼국수", "주꾸미볶음"])
def test_catalog_conflicting_recipes_stay_refused(catalog, name, unit):
    engine, rows = catalog
    assert _measured(rows, name, "g") and _measured(rows, name, "ml")
    assert engine.search(name, 100, unit) is None


def test_catalog_never_answers_when_the_units_differ_by_more_than_the_strict_limit(catalog):
    engine, rows = catalog
    macros = ("protein_g", "carb_g", "fat_g")
    by_name = {}
    for row in rows:
        if any(row[key] for key in macros):
            by_name.setdefault("".join(row["name"].split()).casefold(), []).append(row)
    in_both = [named for named in by_name.values() if {r["basis_unit"] for r in named} == {"g", "ml"}]
    conflicting, answered = [], []
    for named in in_both:
        columns = [[float(r[key]) for r in named if r[key]] for key in ("kcal", *macros)]
        name = named[0]["name"]
        if fe.build_food_search_queries(name)[0] != name or (
                len(columns[0]) == len(named) and max(columns[0]) <= 10):  # an alias, or black coffee
            continue
        if any(column and max(column) - min(column) > max(1.0, max(column) * 0.15) for column in columns):
            conflicting.append(name)
            answered += [f"{name} per {unit}" for unit in ("g", "ml") if engine.search(name, 100, unit) is not None]
    assert not answered, (f"{len(answered)} answers for {len(conflicting)} conflicting names of {len(in_both)} "
                          f"in both units: " + " | ".join(answered[:20]))
    assert len(conflicting) > 100


@pytest.mark.parametrize("spoken, name", [
    ("군밤", "밤 구운것"),
    ("군고구마", "고구마 구운것"),
    ("찐 밤고구마", "고구마 분질(밤) 고구마 찐것"),
    ("삶은 소면", "국수 소면 말린것을 삶은것"),
    ("병아리콩", "병아리콩 수입산(인도산) 말린것을 삶은 것"),
    ("삶은 렌틸콩", "렌즈콩(렌틸콩) 수입산(인도산) 빨간색 말린것을 삶은 것"),
    ("구운 새송이버섯", "큰느타리버섯(새송이버섯) 구운것(팬)"),
    ("구운 삼겹살", "돼지고기 삼겹살(삼겹살) 구운것(팬)"),
    ("목살", "돼지고기 목심(목심살) 구운것(팬)"),
    ("구운닭가슴살", "닭고기 가슴(껍질 제거) 구운것(팬)"),
    ("표고버섯", "표고버섯 전체 생것"),
    ("건표고버섯", "표고버섯 전체 말린것"),
    ("아메리카노", "커피 아메리카노"),
    ("북엇국", "북어국"),
    ("뭇국", "무국"),
    ("만둣국", "만두국"),
    ("치즈돈까스", "돈가스 치즈"),
])
def test_catalog_everyday_name_finds_its_row(catalog, spoken, name):
    engine, rows = catalog
    hit = engine.search(spoken, 100, "g")
    assert hit["matched_name"] == name
    assert _macros(hit) in _measured(rows, name)


@pytest.mark.parametrize("spoken, species, state", [
    ("구운 고등어", "고등어", "구운것"), ("생연어", "연어", "생것"), ("삶은 오징어", "오징어", "삶은것"),
    ("찐 꽃게", "꽃게", "찐것"), ("구운 광어", "넙치(광어)", "구운것"), ("데친 문어", "문어", "데친것"),
    ("마른 오징어", "오징어", "말린것"), ("갈치", "갈치", "생것"), ("전복", "전복", "생것"),
])
def test_catalog_seafood_is_found_in_the_logged_state(catalog, spoken, species, state):
    engine, rows = catalog
    hit = engine.search(spoken, 100, "g")
    assert {species, state} <= set(hit["matched_name"].split())
    assert _macros(hit) in _measured(rows, hit["matched_name"])


@pytest.mark.parametrize("spoken", [
    "옥수수", "메밀", "삶은 고구마", "구운 등심", "구운 계란", "멸치", "장어", "구운 참조기",
    "쭈꾸미볶음"])  # finds 주꾸미볶음, whose g and ml rows conflict
def test_catalog_name_without_one_measured_answer_is_refused(catalog, spoken):
    assert catalog[0].search(spoken, 100, "g") is None


def test_catalog_never_answers_with_another_food_or_state(catalog):
    engine, rows = catalog
    foods = {r["rep_name"].split("(")[0] for r in rows if r["data_type"] == RAW}
    seafood = {r["name"].split()[1].split("(")[0] for r in rows if r["major_category"] == SEAFOOD
               and len(r["name"].split()) > 3 and r["name"].split()[0].endswith("류")}
    states = {"생": "생것", "삶은": "삶은것", "찐": "찐것", "구운": "구운것", "데친": "데친것", "말린": "말린것"}
    rep_of = {r["name"]: r["rep_name"].split("(")[0] for r in rows}  # the table spells some foods in two ways
    wrong, found = [], 0
    for food in sorted(foods | seafood):
        for word, state in states.items():
            hit = engine.search(f"{word} {food}", 100, "g")
            if hit is None:
                continue
            found += 1
            name = "".join(hit["matched_name"].split())
            if "".join((word + food).split()) in name:
                continue  # the dish itself: 감자 찐감자
            named = "".join(food.split()) in name or rep_of[hit["matched_name"]] == food
            if not named or state not in name or (state == "말린것" and "말린것을" in name):
                wrong.append(f"{word} {food} -> {hit['matched_name']}")
    assert not wrong, f"{len(wrong)} of {found}: " + " | ".join(wrong[:20])
    assert found > 1000
