"""Published values for a dish the user measured and the model knows nothing of, logged as source "db_estimate".

Invented dishes on synthetic rows; the last section takes every expected value from the shipped catalog.
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.food import standard_estimate as se
from engines.quicklog import diet_parser as dp

MFDS, RDA = "식품의약품안전처", "농촌진흥청(국가표준식품성분표)"
SOUP = "돌버섯국"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit", "kcal",
            "protein_g", "carb_g", "fat_g", "embed_text", "source", "ref_date"]
THICK, THIN = (60, 4, 6.5, 2), (36, 1.8, 4.95, 1)  # one recipe, with more water in the second
LEAN = (60, 11, 2, 0.9)  # the energy of THICK from other macros


def _row(values=THICK, basis="g", name=SOUP, **fields):
    kcal, protein, carb, fat = values
    return {"name": name, "rep_name": name, "data_type": "음식", "major_category": "국 및 탕류", "basis_value": "100",
            "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb, "fat_g": fat, "embed_text": name,
            "source": MFDS, "ref_date": "2026-01-02", **fields}


def _numbered(rows):
    return [{"food_id": f"N{number:03d}", **row} for number, row in enumerate(rows, start=1)]


def _table(*rows):
    return se.StandardTable(_numbered(rows))


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(_numbered(rows))


BOTH = (_row(), _row(THIN, "ml"))


# ---------- the row of the measured basis, with its evidence ----------

@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("amount, unit, basis, expected", [
    (300, "g", "g", (180.0, 12.0, 19.5, 6.0)), (0.3, "kg", "g", (180.0, 12.0, 19.5, 6.0)),
    (300, "ml", "ml", (108.0, 5.4, 14.9, 3.0)), (0.3, "L", "ml", (108.0, 5.4, 14.9, 3.0)),
])
def test_a_dish_is_estimated_only_from_the_unit_it_was_measured_in(reverse, amount, unit, basis, expected):
    found = _table(*(BOTH[::-1] if reverse else BOTH)).estimate(SOUP, amount, unit)
    assert (found.basis_unit, found.amount, found.other_basis_differs) == (basis, 300.0, True)
    assert (found.kcal, found.protein_g, found.carbs_g, found.fat_g) == pytest.approx(expected, abs=0.11)


def test_the_estimate_says_where_it_is_from_and_how_far_its_variants_are():
    found = _table(_row(source=RDA), _row((90, 6, 9.75, 3), name=f"{SOUP} 들깨", rep_name=SOUP)).estimate(SOUP, 200, "g")
    assert found == se.StandardEstimate(
        food_name=SOUP, amount=200.0, kcal=120.0, protein_g=8.0, carbs_g=13.0, fat_g=4.0, publisher=RDA,
        published="2026-01-02", food_id="N001", basis_unit="g", kcal_range=(60.0, 90.0), variant_rows=2,
        other_basis_differs=False, source="db_estimate")


# ---------- no estimate ----------

@pytest.mark.parametrize("rows, unit", [((_row(),), "ml"), ((_row(THIN, "ml"),), "g"), ((_row(THIN, "ml"),), "kg")])
def test_a_weight_is_never_read_as_a_volume(rows, unit):
    assert _table(*rows).estimate(SOUP, 300, unit) is None


@pytest.mark.parametrize("amount, unit", [
    (1, "그릇"), (1, "컵"), (1, "인분"), (1, "국자"), (0.5, "근"), (20, "cm"), (300, None), (300, ""), (None, "ml"), (0, "g"),
    (-5, "g"), (float("nan"), "g")])
def test_an_amount_that_is_no_weight_or_volume_has_no_estimate(amount, unit):
    assert _table(*BOTH).estimate(SOUP, amount, unit) is None


@pytest.mark.parametrize("rows", [
    (_row(), _row()),  # two rows of one unit, even if they agree
    (_row(), _row((90, 6, 9.75, 3))),
    (_row((60, 4, "", 2)),),  # incomplete
    (_row(("", 4, 6.5, 2)),),
    (_row(), _row((36, 1.8, "", 1), "ml")),  # the other row is: it cannot be ruled out
    (_row((251, 4, 6.5, 2)),),  # kJ
    (_row((78, 4, 6.5, 2)),),  # an energy that is not that of the macros
    (_row(source="맛집 블로그"),), (_row(source=""),), (_row(source=f"{MFDS} 인용"),), (_row(ref_date=""),),  # not published
    (_row(data_type="원재료성 식품"),),  # an ingredient: raw, or cooked with nothing else
    (_row(rep_name="버섯국"),),  # one variant or product of another dish
    (_row(), _row(THIN, "ml", rep_name="버섯국")),
    (_row(), _row(THIN, "ml", major_category="음료 및 차류")),
    (_row(), _row(name=f"국 {SOUP}", rep_name="국")),  # listed a second time, under its category
    (_row(), _row(name=f"버섯전골({SOUP})")),  # also another name of a different dish
    (_row(), _row(LEAN, "ml")),  # another recipe of this name
    (_row(), _row((180, 12, 19.5, 6), name=f"{SOUP} 들깨", rep_name=SOUP)),  # a name for a range of recipes
], ids=["twice", "twice, other values", "no carbs", "no kcal", "other incomplete", "kJ", "energy", "blog", "no source",
        "quoted", "no date", "ingredient", "variant", "two families", "two categories", "listed twice",
        "alias of another", "other macros", "wide range"])
def test_a_name_or_row_in_doubt_has_no_estimate(rows):
    for ordered in (rows, rows[::-1]):
        assert _table(*ordered).estimate(SOUP, 300, "g") is None


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("share, answers", [(0.3, False), (0.45, False), (0.55, True), (1.8, True), (2.5, False)])
def test_rows_too_far_apart_leave_both_units_without_an_estimate(unit, share, answers):
    table = _table(_row(), _row(tuple(value * share for value in THICK), "ml"))
    assert (table.estimate(SOUP, 300, unit) is not None) is answers


@pytest.mark.parametrize("values, answers", [((172, 3.1, 38.9, 0.5), True), ((350, 7, 77, 1), False)])
def test_a_rice_dish_is_estimated_as_cooked_only(values, answers):
    table = _table(_row(values, name="돌버섯밥", major_category="밥류"))
    assert (table.estimate("돌버섯밥", 200, "g") is not None) is answers


@pytest.mark.parametrize("asked", ["돌버섯", "매운 돌버섯국", "돌버섯국밥", "돌버섯국(얼큰)", "돌버섯국 300g", "", None])
def test_only_the_literal_name_counts(asked):
    assert _table(*BOTH).estimate(asked, 300, "g") is None
    assert _table(*BOTH).estimate("돌버섯 국", 300, "g") is not None  # a space is no other name


@pytest.mark.parametrize("name", ["커피", "계란죽"])  # a drink category; a name the search also reads as 달걀죽
def test_a_name_of_several_foods_has_no_estimate(name):
    assert _table(_row(name=name), _row(THIN, "ml", name)).estimate(name, 300, "ml") is None


def test_a_csv_that_is_not_the_reviewed_catalog_is_refused(tmp_path):
    path = tmp_path / "foods.csv"
    _write(path, BOTH)  # a publisher's name is easily written
    with pytest.raises(ValueError):
        se.StandardTable.load(path)


# ---------- in the log ----------

UNKNOWN, ZERO, GUESS = (None, None, None), (0.0, 0.0, 0.0), (15.0, 30.0, 12.0)  # GUESS is near neither row
G_300, ML_300 = (180.0, 12.0, 19.5, 6.0), (108.0, 5.4, 14.9, 3.0)


@pytest.fixture
def log(tmp_path, monkeypatch):
    """The items of the public parser over the synthetic rows. Without `macros` the model cannot be reached."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    path = tmp_path / "foods.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def clear():
        for cached in (fe._dish_rows_by_rep, fe._dish_rows_by_suffix, fe._searchable_names, fr._food_name_vocab):
            cached.cache_clear()

    def run(text, macros=None, amount=300, unit="g", rows=BOTH, name=SOUP):
        _write(path, rows)
        clear()
        engine, table = fe.FoodSearchEngine(), _table(*rows)

        def get_llm(*_args, **_kwargs):
            if macros is None:
                raise RuntimeError("no model")
            said = {"food_name": name, "amount": amount, "unit": unit, **dict(zip(("protein_g", "carbs_g", "fat_g"), macros))}
            llm = SimpleNamespace(invoke=lambda *_a, **_k: {"items": [said]})
            llm.with_structured_output = lambda *_a, **_k: llm
            return llm
        monkeypatch.setattr(dp, "get_llm", get_llm)
        monkeypatch.setattr(dp, "resolve_llm_provider", lambda *_a, **_k: SimpleNamespace(effective_provider="stub"))
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        monkeypatch.setattr(dp, "standard_table", lambda: table)
        (item,) = json.loads(dp.parse_diet_log(text))["items"]
        return item

    yield run
    clear()


def _values(item):
    return tuple(item[key] for key in ("kcal", "protein_g", "carbs_g", "fat_g"))


@pytest.mark.parametrize("macros", [UNKNOWN, ZERO, None], ids=["null", "zero", "no model"])
@pytest.mark.parametrize("unit, expected", [("g", G_300), ("ml", ML_300)])
def test_an_unknown_dish_gets_the_published_values_as_an_estimate(log, macros, unit, expected):
    item = log(f"점심에 {SOUP} 300{unit} 먹었어", macros, unit=unit)
    assert (item["food_name"], item["amount"], item["unit"], item["source"]) == (SOUP, 300, unit, "db_estimate")
    assert _values(item) == pytest.approx(expected, abs=0.11)
    assert set(item) == set(dp.DietParseItem.model_fields) | {"reference", "nutrition_basis"}
    assert item["nutrition_basis"] == "published"
    assert item["reference"]["publisher"] == MFDS
    assert item["reference"]["published"] == "2026-01-02"
    assert item["reference"]["basis_unit"] == unit
    assert item["reference"]["recipe_known"] is False
    assert item["reference"]["food_id"].startswith("N")


@pytest.mark.parametrize("text, amount", [
    (f"점심에 300g {SOUP} 먹었어", 300), (f"{SOUP}을 300g 먹었어", 300), ("돌버섯국 약 300그램 먹었어", 300),
    (f"점심에 {SOUP} 300g 먹고 200g 더 먹었어", 500)])  # both amounts are the user's own
def test_every_way_to_write_the_measure_beside_the_name_counts(log, text, amount):
    item = log(text, UNKNOWN)
    assert (item["amount"], item["source"], item["kcal"]) == (amount, "db_estimate", amount * 0.6)


def test_the_evidence_stays_with_the_item(monkeypatch):
    monkeypatch.setattr(dp, "get_food_engine", None)
    monkeypatch.setattr(dp, "standard_table", lambda: _table(*BOTH))
    item = dp.DietParseItem(food_name=SOUP, amount=300, unit="g")
    text = f"{SOUP} 300g 먹었어"
    (item,) = dp._enrich_macros(dp._mark_measured(dp.ParsedDietLog(items=[item]), text)).items
    assert (item._reference.publisher, item._reference.food_id, item._reference.other_basis_differs) == (MFDS, "N001", True)


def test_a_share_of_the_dish_has_its_share_of_the_values(log):
    item = log(f"점심에 {SOUP} 300g 둘이서 나눠 먹었어", UNKNOWN)
    assert (item["amount"], item["source"]) == (150, "db_estimate")
    assert _values(item) == pytest.approx((90.0, 6.0, 9.8, 3.0), abs=0.11)


@pytest.mark.parametrize("macros", [GUESS, (15.0, None, None), (12.0, 19.0, 6.0)], ids=["far", "partial", "near"])
def test_an_estimate_of_the_model_is_never_replaced(log, macros):
    item = log(f"점심에 {SOUP} 300g 먹었어", macros)
    assert item["source"] != "db_estimate"
    assert _values(item)[1:] == macros


@pytest.mark.parametrize("said", [
    "300g 420kcal 먹었어", "300g 먹었어 총 420 칼로리", "300g 먹었어 단백질 20g 들었대", "300g 먹었어 라벨에 420이래",  # stated
    "생쌀로 300g 먹었어", "조리 전 300g 먹었어", "300g 먹었어 불리기 전 무게야", "300g 먹었어 쌀 무게로",  # not as eaten
    "건더기로 300g 먹었어", "300g 건더기만 먹었어", "300g 두부 추가해서 먹었어", "300g(저염) 먹었어",  # another recipe
    "먹었어", "한 그릇 먹었어", "100~300g 먹었어",  # no measure, or no single one
])
def test_what_the_text_says_beyond_a_measure_leaves_the_dish_unknown(log, said):
    item = log(f"점심에 {SOUP} {said}", UNKNOWN)
    assert item["source"] != "db_estimate", item


@pytest.mark.parametrize("before", ["매운", "솔방울식당", "구운"])
def test_a_word_the_item_leaves_out_leaves_the_dish_unknown(log, before):
    assert log(f"점심에 {before} {SOUP} 300g 먹었어", UNKNOWN)["source"] != "db_estimate"


def test_an_answer_of_the_search_comes_first(log):
    item = log(f"점심에 {SOUP} 300g 먹었어", UNKNOWN, rows=(_row(),))
    assert (item["source"], _values(item)) == ("db", G_300)


def test_a_product_label_comes_first(log, monkeypatch):
    label = {"protein_g": 9.0, "carbs_g": 8.0, "fat_g": 7.0, "kcal": 131.0}
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: label)
    item = log(f"점심에 {SOUP} 300g 먹었어", UNKNOWN)
    assert (item["source"], _values(item)) == ("db", (131.0, 9.0, 8.0, 7.0))


def test_a_catalog_that_cannot_be_read_changes_nothing(monkeypatch):
    monkeypatch.setattr(dp, "get_food_engine", None)
    monkeypatch.setattr(dp, "standard_table", lambda: None)
    item = dp.DietParseItem(food_name=SOUP, amount=300, unit="g")
    text = f"{SOUP} 300g 먹었어"
    (item,) = dp._enrich_macros(dp._mark_measured(dp.ParsedDietLog(items=[item]), text)).items
    assert (item.source, item.kcal) == (None, None)


# ---------- the shipped catalog ----------

def test_catalog_every_estimate_is_one_published_row_of_the_measured_unit():
    table, by_name = se.StandardTable.load(), {}
    with se.CATALOG.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            by_name.setdefault("".join(row["name"].split()), []).append(row)  # some are spelled with and without a space
    counts, both = {"g": 0, "ml": 0}, 0
    for name, rows in by_name.items():
        if not any(row["data_type"] == "음식" for row in rows):
            continue
        for unit in counts:
            if (found := table.estimate(name, 250, unit)) is None:
                continue
            counts[unit] += 1
            both += len(rows) == 2
            (row,) = [row for row in rows if row["basis_unit"] == unit]
            assert (found.food_id, found.publisher, found.published) == (row["food_id"], row["source"], row["ref_date"])
            assert found.publisher in se.PUBLISHERS and row["data_type"] == "음식"
            assert row["name"].split() == row["rep_name"].split()
            assert (found.protein_g, found.carbs_g, found.fat_g) == tuple(
                round(float(row[key]) * 2.5, 1) for key in ("protein_g", "carb_g", "fat_g"))
            assert found.kcal_range[0] <= float(row["kcal"]) <= found.kcal_range[1] <= found.kcal_range[0] * 2.01
    print(counts, "with rows of both units:", both)
    assert min(counts.values()) > 50 and both > 50
