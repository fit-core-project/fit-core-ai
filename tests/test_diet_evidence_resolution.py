"""A measured dish keeps the evidence the table and the text give for it.

The rule itself is that of test_supported_basis_choice: the g and ml rows of one name may be different recipes, and only
an estimate that bears a row out chooses it. Here: the evidence counts as well when the table lists the dish under its
category or the text writes the amount first, and a thin estimate that the table confirms is not taken for a missing one.

Invented foods on synthetic rows, through the public parser with a stubbed model. The last section reads the shipped
catalog and takes every expected value from its rows.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

DISH = "음식"
STEW = "돌버섯찌개"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name=STEW, rep="", *, kcal, protein, carb, fat, basis="g"):
    return {"name": name, "rep_name": rep or name, "data_type": DISH, "major_category": "", "basis_value": "100",
            "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb, "fat_g": fat, "embed_text": name}


def _pair(name=STEW, rep="", by_weight=None, by_volume=None):
    return [_row(name, rep, **(by_weight or RICH)), _row(name, rep, **(by_volume or THIN), basis="ml")]


RICH = {"kcal": 150, "protein": 12, "carb": 12, "fat": 6}
THIN = {"kcal": 60, "protein": 2, "carb": 9, "fat": 1.8}
# the model's numbers for 300 g / ml of either recipe, close to the row but not taken from it
LIKE_RICH, LIKE_THIN = (35.0, 37.0, 18.5), (6.3, 26.0, 5.6)
RICH_300, THIN_300 = (36.0, 36.0, 18.0), (6.0, 27.0, 5.4)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_every_row(engine, names):
    found = [(record.to_document(), 0.05) for name in dict.fromkeys(names)
             for record in engine._canonical_index.lookup(name, limit=None) if record.metadata["name"] == name]
    engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV; `indexed` adds a vector index that returns every row, in CSV order."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows, indexed=False):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for number, row in enumerate(rows, start=1):
                writer.writerow({"food_id": f"E{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if indexed:
            _index_every_row(engine, [row["name"] for row in rows])
        return engine

    yield build
    _clear_caches()


@pytest.fixture
def log(monkeypatch):
    """What the public parser logs for a text, given the model's item: (source, (protein, carbs, fat))."""
    said = {}
    llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: {"items": [said["item"]]})
    llm.with_structured_output = lambda *_args, **_kwargs: llm
    monkeypatch.setattr(dp, "get_llm", lambda *_args, **_kwargs: llm)
    monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))

    def run(engine, amount, unit, estimate, *, text=None, name=STEW):
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        said["item"] = dict(zip(("protein_g", "carbs_g", "fat_g"), estimate), food_name=name, amount=amount, unit=unit)
        (logged,) = json.loads(dp.parse_diet_log(text or f"점심에 {name} {amount}{unit} 먹었어"))["items"]
        assert (logged["food_name"], logged["amount"], logged["unit"]) == (name, amount, unit)
        return logged["source"], (logged["protein_g"], logged["carbs_g"], logged["fat_g"])

    return run


both_ways = pytest.mark.parametrize("indexed", [False, True], ids=["csv", "vector"])


# ---------- the table lists the dish under its category ----------

@both_ways
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("unit, estimate, expected", [
    ("g", LIKE_RICH, ("db", RICH_300)), ("ml", LIKE_THIN, ("db", THIN_300)),
    ("g", LIKE_THIN, (None, LIKE_THIN)), ("ml", LIKE_RICH, (None, LIKE_RICH)),  # the other recipe, weighed or poured
    ("g", (21.0, 31.5, 12.0), (None, (21.0, 31.5, 12.0))),  # between the two
])
def test_a_dish_listed_under_its_category_is_chosen_by_the_same_evidence(
        make_engine, log, indexed, reverse, unit, estimate, expected):
    rows = _pair("조림 돌배조림", "조림")
    engine = make_engine(rows[::-1] if reverse else rows, indexed)
    assert log(engine, 300, unit, estimate, name="돌배조림") == expected


@both_ways
@pytest.mark.parametrize("rows, name", [
    (_pair("무침 돌고추", "무침"), "돌고추"),  # an ingredient is not the dish made of it
    (_pair("조림 매운돌배조림", "조림"), "돌배조림"),  # another recipe
    (_pair("조림 돌배조림", "조림") + _pair("배조림 돌배조림", "배조림", THIN, RICH), "돌배조림"),  # two such dishes
    # the table has a row of the very name, which is incomplete: the other listing does not step in for it
    (_pair("조림 돌배조림", "조림") + [_row("돌배조림", kcal=150, protein=12, carb="", fat="")], "돌배조림"),
], ids=["ingredient", "other recipe", "two categories", "own row"])
def test_another_listing_is_no_evidence_for_the_dish(make_engine, log, indexed, rows, name):
    assert log(make_engine(rows, indexed), 300, "g", LIKE_RICH, name=name) == (None, LIKE_RICH)


@both_ways
@pytest.mark.parametrize("amount, unit, text", [
    (1, "그릇", None), (300, "g", "점심에 돌배조림 300g 국물 없이 먹었어"), (300, "g", "점심에 돌배조림 300g 420kcal 먹었어")])
def test_a_listed_dish_needs_a_plain_measure_too(make_engine, log, indexed, amount, unit, text):
    engine = make_engine(_pair("조림 돌배조림", "조림"), indexed)
    assert log(engine, amount, unit, LIKE_RICH, name="돌배조림", text=text) == (None, LIKE_RICH)


# Only the names of the table say how it lists a dish. What the search finds depends on the index: nothing without one
# (the rows contradict each other), one of the two rows, or a neighbour.

@pytest.mark.parametrize("found", [None, [], ["무침 돌고추"], ["조림 돌배조림"], ["무침 돌고추", "조림 돌배조림"]],
                         ids=["no index", "nothing", "a neighbour", "the dish", "both"])
@pytest.mark.parametrize("unit, estimate, expected", [
    ("g", LIKE_RICH, ("db", RICH_300)), ("ml", LIKE_THIN, ("db", THIN_300)),
    ("g", LIKE_THIN, (None, LIKE_THIN)), ("ml", LIKE_RICH, (None, LIKE_RICH))])
def test_the_evidence_does_not_depend_on_what_the_search_found(make_engine, log, found, unit, estimate, expected):
    engine = make_engine(_pair("조림 돌배조림", "조림") + _pair("무침 돌고추", "무침", THIN, RICH))
    if found is not None:
        _index_every_row(engine, found)
    assert log(engine, 300, unit, estimate, name="돌배조림") == expected


@pytest.mark.parametrize("found", [None, [], ["조림 돌배조림"]], ids=["no index", "nothing", "the dish"])
def test_a_dish_also_named_with_a_note_is_not_chosen_by_its_category(make_engine, log, found):
    """Two dishes go by the name: the one the table refuses to pick is not settled by the weaker listing."""
    engine = make_engine(_pair("조림 돌배조림", "조림") + _pair("돌배조림(간장)", "돌배조림", THIN, RICH))
    if found is not None:
        _index_every_row(engine, found)
    assert engine.listed_name("돌배조림") is None
    assert log(engine, 300, "g", LIKE_RICH, name="돌배조림") == (None, LIKE_RICH)


@both_ways
@pytest.mark.parametrize("means, expected", [
    ("돌사과찜", (None, LIKE_RICH)), ("조림 돌배조림", ("db", RICH_300))], ids=["another food", "the listing"])
def test_an_alias_decides_what_a_listed_name_means(make_engine, log, monkeypatch, indexed, means, expected):
    monkeypatch.setitem(dp.FOOD_SEARCH_ALIAS_RULES, "돌배조림", means)
    engine = make_engine(_pair("조림 돌배조림", "조림"), indexed)
    assert log(engine, 300, "g", LIKE_RICH, name="돌배조림") == expected


@pytest.mark.parametrize("name, listed", [
    ("돌배조림", "조림 돌배조림"), ("돌배 조림", "조림 돌배조림"), ("조림 돌배조림", None), ("돌배", None), ("조림", None),
    ("매운돌배조림", None), ("돌고추", None), ("", None), (None, None)])
def test_the_table_lists_only_the_very_dish(make_engine, name, listed):
    engine = make_engine(_pair("조림 돌배조림", "조림") + _pair("무침 돌고추", "무침"))
    assert engine.listed_name(name) == listed


def test_an_engine_without_the_table_leaves_the_estimate(make_engine, log):
    engine = make_engine(_pair("조림 돌배조림", "조림"))
    engine._canonical_index = None
    assert engine.listed_name("돌배조림") is None
    assert log(engine, 300, "g", LIKE_RICH, name="돌배조림") == (None, LIKE_RICH)
    double = SimpleNamespace(available=True, search=lambda *_args, **_kwargs: None)
    assert log(double, 300, "g", LIKE_RICH, name="돌배조림") == (None, LIKE_RICH)


# ---------- the amount stands before the food ----------

@both_ways
@pytest.mark.parametrize("unit, estimate, expected", [
    ("g", LIKE_RICH, ("db", RICH_300)), ("ml", LIKE_THIN, ("db", THIN_300)), ("g", LIKE_THIN, (None, LIKE_THIN))])
def test_an_amount_written_first_is_measured_as_well(make_engine, log, indexed, unit, estimate, expected):
    assert log(make_engine(_pair(), indexed), 300, unit, estimate, text=f"점심에 300{unit} {STEW} 먹었어") == expected


@pytest.mark.parametrize("text, others", [
    (f"밥 300g {STEW} 먹었어", ["밥"]),  # the weight of the rice
    (f"밥 300g {STEW} 먹었어", []),  # also when the model left the rice out
    (f"300g {STEW} 200g 먹었어", []), (f"200g 300g {STEW} 먹었어", []),  # two amounts
    (f"300g {STEW} 1그릇 먹었어", []), (f"300g {STEW} 2개 먹었어", []),
    (f"300g짜리 {STEW} 먹었어", []),  # the package
    (f"300g {STEW} 두부 빼고 먹었어", []), (f"300g {STEW} 420kcal 먹었어", []),
    (f"300g 매운 {STEW} 먹었어", []),  # more of the name than the item has
])
def test_an_amount_that_may_be_about_something_else_measures_nothing(text, others):
    items = [dp.DietParseItem(food_name=name, amount=300, unit="g") for name in (STEW, *others)]
    assert dp._mark_measured(dp.ParsedDietLog(items=items), text).items[0]._measured is None


# ---------- a thin dish ----------

CLEAR_SOUP = "돌미역국"
_CLEAR = {"by_weight": {"kcal": 14, "protein": 0.6, "carb": 1.4, "fat": 0.6},
          "by_volume": {"kcal": 9, "protein": 1, "carb": 0.9, "fat": 0.2}}
_DRINK_300 = ("db", (2.4, 27.0, 1.8))  # what a volume without any usable number is logged as


@both_ways
@pytest.mark.parametrize("estimate, expected", [
    ((3.0, 2.7, 0.6), None), ((2.7, 3.0, 0.9), None),  # as thin as the table says this soup is
    ((0.3, 0.9, 0.1), _DRINK_300),  # far below every row of it
])
def test_a_thin_estimate_the_table_confirms_is_not_replaced_by_a_drink(make_engine, log, indexed, estimate, expected):
    engine = make_engine(_pair(CLEAR_SOUP, **_CLEAR), indexed)
    assert log(engine, 300, "ml", estimate, name=CLEAR_SOUP) == (expected or (None, estimate))


def test_an_estimate_of_zero_is_still_no_data(make_engine, log):
    assert log(make_engine(_pair(CLEAR_SOUP, **_CLEAR)), 300, "ml", (0.0, 0.0, 0.0), name=CLEAR_SOUP) == _DRINK_300


@both_ways
def test_a_thin_estimate_for_a_richer_dish_is_still_implausible(make_engine, log, indexed):
    assert log(make_engine(_pair(), indexed), 300, "ml", (3.0, 2.7, 0.6)) == _DRINK_300


def test_a_thin_estimate_for_a_dish_no_row_names_is_still_implausible(make_engine, log):
    assert log(make_engine(_pair()), 300, "ml", (3.0, 2.7, 0.6), name=CLEAR_SOUP) == _DRINK_300


# ---------- the shipped catalog: every expected value is read from its rows ----------

_KEYS = ("protein_g", "carb_g", "fat_g")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, the complete g/ml row pairs of the dishes whose two rows are different recipes)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        engine, by_name = fe.FoodSearchEngine(), {}
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                by_name.setdefault("".join(row["name"].split()).casefold(), []).append(row)
        yield engine, [
            {row["basis_unit"]: row for row in rows} for rows in by_name.values()
            if sorted(row["basis_unit"] for row in rows) == ["g", "ml"] and {row["data_type"] for row in rows} == {DISH}
            and all(row[key] for row in rows for key in ("kcal", *_KEYS)) and engine.has_conflicting_bases(rows[0]["name"])]
    _clear_caches()


def _portion(row):
    return tuple(round(float(row[key]) * 3, 1) for key in _KEYS)


def _has_its_own_values(name):
    return dp._curated_table_key(name) is not None or any(
        dp.product_nutrition(name, 300, unit) is not None for unit in ("g", "ml"))


def test_catalog_an_estimate_equal_to_a_row_never_becomes_other_numbers(catalog, log):
    engine, pairs = catalog
    checked, changed = 0, []
    for pair in pairs:
        name = pair["g"]["name"]
        if _has_its_own_values(name):
            continue
        for unit, row in pair.items():
            checked += 1
            if (logged := log(engine, 300, unit, _portion(row), name=name))[1] != _portion(row):
                changed.append(f"{name} {unit}: {_portion(row)} -> {logged}")
    assert checked > 500
    assert not changed, f"{len(changed)} of {checked}: " + " | ".join(changed[:20])


@both_ways
def test_catalog_a_dish_under_its_category_follows_its_estimate(catalog, log, monkeypatch, indexed):
    engine, pairs = catalog
    monkeypatch.setattr(engine, "_vector_store", None)
    answered, wrong = 0, []
    for pair in pairs:
        listed = pair["g"]["name"]
        category, _, name = listed.partition(" ")
        if (not name or not name.endswith(category) or _has_its_own_values(name)
                or fe._name_key(name) in engine._csv_lookup().named):  # 물냉면 has a row of its own name
            continue
        if indexed:
            _index_every_row(engine, [listed])
        for unit, other in (("g", "ml"), ("ml", "g")):
            source, macros = log(engine, 300, unit, _portion(pair[unit]), name=name)
            answered += source == "db"
            if macros != _portion(pair[unit]):
                wrong.append(f"{name} {unit}: {source} {macros}")
            if engine.measured_nutrition(listed, 300, unit, dict(zip(dp._MACRO_FIELDS, _portion(pair[unit])))) and source != "db":
                wrong.append(f"{name} {unit}: its row was borne out")
            if log(engine, 300, unit, _portion(pair[other]), name=name) != (None, _portion(pair[other])):
                wrong.append(f"{name} {unit}: chosen against the estimate")
    assert answered > 0
    assert not wrong, " | ".join(wrong[:20])
