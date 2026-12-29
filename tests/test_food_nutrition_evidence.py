"""Rows are evidence for a food only if they are that food; without evidence the caller's estimate stands.

Covers the median of a dish category (whose rows it may use, and for which names), a bare name whose only product
is measured as two recipes, and a label name that several products share. Synthetic rows; the last section checks
the same rules on the shipped public catalog and reads what it expects from its rows.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict

import pytest

from engines.food import curated_products
from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.food.food_units import FOOD_UNIT_GRAMS

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", *, kcal=100.0, protein=5.0, carb=11.0, fat=4.0, basis="g", data_type=DISH, category=""):
    """A CSV row per 100 g / ml; "" leaves a value blank."""
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _dishes(rep, word, count=6, **values):
    """`count` dishes "<rep> <kind><word>", such as 피자 가람치즈, 피자 노을치즈 ..."""
    return [_row(f"{rep} {kind}{word}", rep, **values)
            for kind in ("가람", "노을", "다솜", "마루", "보람", "새별", "아람", "하늘")[:count]]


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


def _category_kcal(name, unit="g"):
    found = fe.category_nutrition(name, 100, unit)
    return found and found["kcal"]


# ---------- whose rows the median of a category may use ----------

@pytest.mark.parametrize("topping, dish", [("치즈", "피자"), ("딸기", "케이크"), ("아보카도", "샌드위치")])
def test_dishes_with_a_food_on_top_are_not_that_food(make_engine, topping, dish):
    assert topping in FOOD_UNIT_GRAMS  # the portion tables know the word, so the bucket is not refused as a variant
    make_engine([*_dishes(dish, topping, kcal=270), _row(f"{dish} 큰 {topping}", dish, kcal=270),
                 _row(f"{topping} 생것", topping, data_type=RAW, kcal=35)])
    assert _category_kcal(f"냉동 {topping}") is None


def test_the_median_is_over_the_dishes_themselves(make_engine):
    toppings = _dishes("피자", "스테이크", 8, kcal=270)
    make_engine([*toppings, *_dishes("스테이크", "스테이크", 5, kcal=180)])
    found = fe.category_nutrition("들꽃 스테이크", 100, "g")
    assert (found["kcal"], found["category_rows"]) == (180.0, 5)

    make_engine([*toppings, *_dishes("스테이크", "스테이크", 4, kcal=180)])
    assert _category_kcal("들꽃 스테이크") is None  # four rows are too few, and pizzas do not fill them up


@pytest.mark.parametrize("rep, word", [("햄버거", "버거"), ("스파게티", "파스타"), ("비스킷/쿠키/크래커", "쿠키")])
def test_a_category_filed_under_another_word_is_still_used(make_engine, rep, word):
    make_engine([*_dishes(rep, word, kcal=250), _row(f"{rep} 큰 {word}", rep, kcal=250)])
    assert _category_kcal(f"들꽃 {word}") == 250.0


def test_a_pastry_filed_under_one_wider_dish_is_still_used(make_engine):
    assert "휘낭시에" in FOOD_UNIT_GRAMS
    make_engine([*_dishes("머핀", "휘낭시에", kcal=420), _row("머핀 큰 휘낭시에", "머핀", kcal=420)])
    assert _category_kcal("들꽃 휘낭시에") == 420.0


def test_a_dish_that_says_its_category_twice_counts_once(make_engine):
    make_engine(_dishes("덮밥", "덮밥", 4))
    assert _category_kcal("들꽃덮밥") is None
    make_engine(_dishes("덮밥", "덮밥", 5))
    assert fe.category_nutrition("들꽃덮밥", 100, "g")["category_rows"] == 5


@pytest.mark.parametrize("rep, tail, spoken", [
    ("아이스크림", "크림", "들꽃 크림"), ("건새우볶음", "새우볶음", "들꽃 새우볶음"), ("열무나물", "무나물", "들꽃 무나물")])
def test_the_end_of_one_dish_name_is_not_a_category(make_engine, rep, tail, spoken):
    # the word stands by itself in one row, which makes it a bucket of its own
    make_engine([*_dishes(rep, rep, kcal=190), _row(f"{rep} {tail}", rep, kcal=190)])
    assert _category_kcal(spoken) is None
    assert _category_kcal(f"들꽃 {rep}") == 190.0


def test_a_word_that_ends_many_dishes_is_a_category(make_engine):
    dishes = [_row(f"{food}볶음", kcal=130) for food in ("가지", "버섯", "감자", "호박", "어묵")]
    make_engine([*dishes, _row("볶음", kcal=130)])
    assert _category_kcal("들꽃볶음") == 130.0


def test_every_median_is_over_the_same_complete_rows(make_engine):
    complete = _dishes("덮밥", "덮밥", 5, kcal=150, protein=6, carb=22, fat=4)
    silent = [_row(f"덮밥 {kind}덮밥", "덮밥", kcal=40, protein="", carb="", fat="") for kind in "가나다라마바사아"]
    make_engine([*silent, *complete])
    found = fe.category_nutrition("들꽃덮밥", 100, "g")
    assert (found["kcal"], found["protein_g"], found["carbs_g"], found["fat_g"]) == (150.0, 6.0, 22.0, 4.0)

    make_engine([*silent, *complete[:4]])
    assert fe.category_nutrition("들꽃덮밥", 100, "g") is None  # a blank macro would replace the estimate's


# ---------- names that say the food is not the usual one ----------

@pytest.mark.parametrize("claim", ["제로", "무가당", "무설탕", "저당", "슈가프리", "저지방", "저칼로리", "고단백", "프로틴", "라이트",
                                   "zero", "Diet", "sugar-free", "low fat"])
def test_a_nutrient_claim_is_not_answered_by_the_usual_dish(make_engine, claim):
    make_engine(_dishes("에이드", "에이드", basis="ml", kcal=48, protein=0, carb=12, fat=0))
    assert _category_kcal("들꽃 에이드", "ml") == 48.0
    assert _category_kcal(f"{claim} 들꽃 에이드", "ml") is None


@pytest.mark.parametrize("name", ["스프라이트 에이드", "단팥 에이드", "highlight 에이드", "무화과 에이드"])
def test_a_name_that_only_looks_like_a_claim_is_answered(make_engine, name):
    make_engine(_dishes("에이드", "에이드", basis="ml", kcal=48, protein=0, carb=12, fat=0))
    assert _category_kcal(name, "ml") == 48.0


# ---------- one product measured as two recipes ----------

_WATERY = {"basis": "ml", "kcal": 44, "protein": 0, "carb": 11, "fat": 0}
_CREAMY = {"basis": "g", "kcal": 110, "protein": 4, "carb": 10, "fat": 6}


@pytest.mark.parametrize("full, bare", [("스무디 들꽃스무디", "들꽃스무디"), ("들꽃전(들꽃부침)", "들꽃전")])
@pytest.mark.parametrize("unit", ["g", "ml"])
def test_a_bare_name_is_refused_like_the_full_name_it_stands_for(make_engine, full, bare, unit):
    rep = full.split()[0] if " " in full else ""
    engine = make_engine([_row(full, rep, **_WATERY), _row(full, rep, **_CREAMY)])
    assert engine.search(full, 200, unit) is None
    assert engine.search(bare, 200, unit) is None
    assert fe.category_nutrition(bare, 200, unit) is None


@pytest.mark.parametrize("unit, kcal", [("g", 100.0), ("ml", 98.0)])
def test_a_bare_name_whose_bases_agree_is_answered_in_the_logged_unit(make_engine, unit, kcal):
    engine = make_engine([_row("스무디 들꽃스무디", "스무디", kcal=100),
                          _row("스무디 들꽃스무디", "스무디", kcal=98, basis="ml")])
    assert engine.search("들꽃스무디", 100, unit)["kcal"] == kcal


# ---------- one label name, several products ----------

@pytest.fixture
def labels(tmp_path, monkeypatch):
    """Load made-up label rows (name, aliases, unit, grams, kcal, protein, carbs, fat); no processed index."""
    path = tmp_path / "labels.csv"
    monkeypatch.setattr(curated_products, "_processed_index", lambda: {})
    monkeypatch.setattr(curated_products, "PRODUCTS_CSV", path)

    def load(*rows):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "aliases", "unit", "unit_grams", "kcal", "protein_g", "carbs_g", "fat_g", "confidence"])
            writer.writerows([*row, "high"] for row in rows)
        curated_products._index.cache_clear()

    yield load
    curated_products._index.cache_clear()


def _label(name, unit):
    found = curated_products.product_nutrition(name, 1, unit)
    return found and (found["matched_product"], found["kcal"])


_BAG = ("들꽃라면", "들꽃 큰사발|꽃라면", "봉지", 120, 500, 10, 80, 16)
_CUP = ("노을라면", "들꽃 큰사발|노을", "컵", 65, 290, 6, 45, 9)


@pytest.mark.parametrize("rows", [(_BAG, _CUP), (_CUP, _BAG)])
def test_an_alias_of_two_different_labels_picks_neither(labels, rows):
    labels(*rows)
    assert _label("들꽃 큰사발", "개") is None
    assert _label("오늘 들꽃 큰사발", "개") is None
    assert _label("들꽃라면", "봉지") == ("들꽃라면", 500.0)
    assert _label("노을", "컵") == ("노을라면", 290.0)


@pytest.mark.parametrize("swap", [False, True])
def test_a_label_name_is_not_taken_by_an_alias_of_another(labels, swap):
    rows = [("들꽃바", "", "개", 40, 180, 3, 24, 8), ("들꽃바 미니", "들꽃바", "개", 15, 70, 1, 9, 3)]
    labels(*(reversed(rows) if swap else rows))
    assert _label("들꽃바", "개") == ("들꽃바", 180.0)
    assert _label("들꽃바 미니", "개") == ("들꽃바 미니", 70.0)


def test_a_shared_alias_is_not_split_into_a_shorter_one(labels):
    # "큰사발" is a word of the first label, so 들꽃 + 큰사발 would read as that one
    labels(("들꽃", "들꽃 큰사발", "봉지", 120, 500, 10, 80, 16), ("노을", "들꽃 큰사발", "컵", 65, 290, 6, 45, 9))
    assert _label("들꽃 큰사발", "개") is None
    assert _label("오늘 들꽃 큰사발", "개") is None


def test_labels_that_agree_may_share_a_name(labels):
    labels(_BAG, ("새별라면", "들꽃 큰사발", *_BAG[2:]))
    assert _label("들꽃 큰사발", "봉지") == ("들꽃라면", 500.0)


# ---------- the diet log keeps its estimate where the table has no evidence ----------

@pytest.mark.parametrize("name, unit, protein, carbs, fat", [
    ("냉동 딸기", "g", 1.0, 9.0, 0.5), ("제로 들꽃 에이드", "ml", 0.0, 1.0, 0.0), ("들꽃스무디", "ml", 1.0, 11.0, 1.0)])
def test_the_estimate_stands_without_evidence(make_engine, monkeypatch, name, unit, protein, carbs, fat):
    from engines.quicklog import diet_parser as dp

    engine = make_engine([
        *_dishes("케이크", "딸기", kcal=300, carb=40, fat=13), _row("케이크 큰 딸기", "케이크", kcal=300, carb=40, fat=13),
        _row("딸기 품종 말린것", "딸기", data_type=RAW, kcal=300),
        *_dishes("에이드", "에이드", basis="ml", kcal=48, protein=0, carb=12, fat=0),
        _row("스무디 들꽃스무디", "스무디", **_WATERY), _row("스무디 들꽃스무디", "스무디", **_CREAMY)])
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
    estimate = {"protein_g": protein, "carbs_g": carbs, "fat_g": fat}
    item = dp.DietParseItem(food_name=name, amount=100, unit=unit, **estimate)
    logged = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert {key: getattr(logged, key) for key in estimate} == estimate
    assert logged.source != "db"
    assert logged.food_name == name


# ---------- the shipped public catalog ----------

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


def test_no_shipped_ingredient_is_answered_by_dishes_that_contain_it(catalog):
    _, rows = catalog
    dishes = {"".join(row["rep_name"].split()) for row in rows if row["data_type"] == DISH}
    foods = {row["rep_name"] for row in rows if row["data_type"].startswith("원재료")}.intersection(FOOD_UNIT_GRAMS)
    foods = {food for food in foods if not any(dish.endswith(food) for dish in dishes)}
    assert foods
    assert {food: kcal for food in foods if (kcal := _category_kcal(f"냉동 {food}")) is not None} == {}


def test_a_shipped_bare_name_is_answered_like_the_only_full_name_it_has(catalog):
    engine, rows = catalog
    bases, full_names = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["data_type"] == DISH and row["name"].startswith(row["rep_name"] + " "):
            # sizes and temperatures are other rows of the same bare name: 유자차 유자차 핫(HOT)
            bare = "".join(re.sub(r"\(.*|핫|아이스", " ", row["name"][len(row["rep_name"]):]).split()).casefold()
            if bare.endswith("".join(row["rep_name"].split()).casefold()):
                bases[bare].add(row["basis_unit"])
                full_names[bare].add(row["name"])
    everything = {"".join(row["name"].split()).casefold() for row in rows}
    checked = 0
    for bare, names in full_names.items():
        if len(names) > 1 or len(bases[bare]) < 2 or bare in everything:
            continue
        name, = names
        for unit in ("g", "ml"):
            checked += 1
            if engine.search(name, 100, unit) is None:
                assert engine.search(bare, 100, unit) is None, (bare, name, unit)
    assert checked


def test_no_shipped_label_name_is_shared_by_different_labels():
    curated_products._index.cache_clear()
    assert [key for key, product in curated_products._index().items() if product is None] == []
