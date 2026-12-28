"""Curated label lookup: which logged names are a shipped label, and how many label units were eaten.

Expected numbers are read from the shipped CSV (or from made-up labels), never typed in here."""
from __future__ import annotations

import csv
import unicodedata

import pytest

from engines.food import curated_products
from engines.food.curated_products import find_product, product_nutrition
from engines.food.food_units import unit_to_grams

MACROS = ("kcal", "protein_g", "carbs_g", "fat_g")

with curated_products.PRODUCTS_CSV.open(encoding="utf-8") as _handle:
    LABELS = {row["name"]: row for row in csv.DictReader(_handle)}


@pytest.fixture(autouse=True)
def curated_rows_only(monkeypatch):
    """The generated processed-food index is not shipped; a local copy must not answer instead."""
    monkeypatch.setattr(curated_products, "_processed_index", lambda: {})


def _assert_label(result, row, units=1.0):
    assert result is not None and result["matched_product"] == row["name"]
    for key in MACROS:
        assert result[key] == pytest.approx(float(row[key]) * units, abs=0.051), key


# ---------- names that are the label ----------

@pytest.mark.parametrize("name", LABELS)
def test_every_shipped_name_and_alias_is_its_own_label_however_it_is_typed(name):
    for spelling in [name, *filter(None, LABELS[name]["aliases"].split("|"))]:
        for typed in (spelling, spelling.replace(" ", ""), spelling.replace(" ", "-"), spelling.upper(),
                      f" {spelling}! ", " ".join(spelling), unicodedata.normalize("NFD", spelling)):
            product = find_product(typed)
            assert product is not None and product.name == name, typed


@pytest.mark.parametrize("typed, name", [
    ("초코-파이", "초코파이"), ("바나나맛·우유", "바나나맛우유"), ("바나나맛ㆍ우유", "바나나맛우유"),
    ("Big-Mac", "빅맥"), ("ＢＩＧ ＭＡＣ", "빅맥"), ("빅맥(세트)", "빅맥 세트"),
])
def test_punctuation_and_width_do_not_hide_a_label(typed, name):
    _assert_label(product_nutrition(typed, 1, None), LABELS[name])


@pytest.mark.parametrize("typed, name", [
    ("신라면(농심)", "신라면"), ("[농심] 신라면", "신라면"), ("㈜농심 신라면", "신라면"),
    ("삼양식품 불닭볶음면", "불닭볶음면"), ("삼양 불닭", "불닭볶음면"), ("빙그레 바나나우유", "바나나맛우유"),
    ("CJ제일제당 햇반", "햇반"), ("맥도날드 Big Mac", "빅맥"), ("맥도날드 빅맥 세트", "빅맥 세트"),
    # makers the CSV aliases do not spell
    ("농심 육개장 사발면", "육개장 사발면"), ("롯데칠성 핫식스", "핫식스"), ("동아오츠카 포카리", "포카리스웨트"),
])
def test_the_brand_of_the_label_may_be_written_with_it(typed, name):
    _assert_label(product_nutrition(typed, 1, "개"), LABELS[name])


@pytest.mark.parametrize("typed, name", [
    ("편의점 바나나우유", "바나나맛우유"), ("편의점바나나우유", "바나나맛우유"), ("편의점 햇반", "햇반"),
    ("GS25 참치마요 삼각김밥", "참치마요 삼각김밥"), ("GS25 삼각김밥 참치마요", "참치마요 삼각김밥"),
    ("CU 신라면", "신라면"), ("야식 신라면", "신라면"), ("시원한 포카리스웨트", "포카리스웨트"),
    ("신라면 봉지", "신라면"), ("캔 핫식스", "핫식스"), ("빅맥 단품", "빅맥"), ("오리지널 빼빼로", "빼빼로"),
    ("씨유 신라면", "신라면"), ("GS편의점 신라면", "신라면"),
    # a chain sells the maker's product once the maker is named
    ("CU 빙그레 바나나우유", "바나나맛우유"), ("쿠팡 CJ 즉석밥", "햇반"),
    # everyday spellings of the maker
    ("맥날 빅맥세트", "빅맥 세트"), ("맥도널드 빅맥", "빅맥"),
    # two names of the same label, or its own words in another order
    ("햇반 즉석밥", "햇반"), ("컵라면 육개장 사발면", "육개장 사발면"), ("매운맛 진라면", "진라면"),
    ("에너지드링크 핫식스", "핫식스"),
])
def test_words_that_do_not_change_the_product_are_ignored(typed, name):
    _assert_label(product_nutrition(typed, 1, "개"), LABELS[name])


# ---------- names that are another product ----------

@pytest.mark.parametrize("typed", [
    # another flavour / recipe / size of the line
    "까르보 불닭볶음면", "까르보불닭볶음면", "치즈 불닭", "아몬드 빼빼로", "누드빼빼로", "바나나 초코파이", "딸기 메로나",
    "저지방 바나나우유", "흑미 햇반", "현미 즉석밥", "더블 빅맥", "제로 핫식스", "매콤 참치마요 삼각김밥", "미니 초코파이",
    "신라면 블랙", "신라면 컵", "신라면(컵)", "신라면 건면", "핫식스 제로",
    # another maker's product of the same kind
    "롯데 초코파이", "서울우유 바나나우유", "매일 바나나우유", "오뚜기 즉석밥", "오뚜기 육개장 사발면", "이마트 즉석밥",
    # another product whose name only ends with a category word the label also answers to
    "신라면 컵라면", "진라면 컵라면", "김치 사발면", "새우탕 사발면", "농심 컵라면",
    # two foods, a count or a multi-pack in the name
    "신라면+계란", "신라면, 햇반", "신라면, 봉봉", "허니버터칩, 해태 봉봉", "사발면 신라면", "신라면 2개", "신라면 120g x 5", "12개입 초코파이", "1+1 신라면", "초코파이 1,200g",
    "", "   ", "!!", "편의점",
])
def test_another_variant_maker_or_food_is_not_given_the_label(typed):
    assert find_product(typed) is None
    assert product_nutrition(typed, 1, "개") is None


def test_a_long_run_of_known_words_is_decided_quickly():
    assert find_product("롯데마트" * 400 + "x빼빼로") is None


# ---------- how many label units ----------

def _glass(name, unit):
    return unit_to_grams(name, unit) / float(LABELS[name]["unit_grams"])


@pytest.mark.parametrize("typed, amount, unit, name, units", [
    ("신라면", None, None, "신라면", 1), ("신라면", 2, "봉", "신라면", 2), ("신라면", 0.5, "봉지", "신라면", 0.5),
    ("햇반", 1, "인분", "햇반", 1), ("초코파이", 3, "", "초코파이", 3), ("빼빼로", 1, "봉지", "빼빼로", 1),
    # weight / volume, in any spelling
    ("신라면", 60, "g", "신라면", 0.5), ("햇반", 0.42, "kg", "햇반", 2), ("바나나맛우유", 120, "㎖", "바나나맛우유", 0.5),
    ("포카리스웨트", 1, "리터", "포카리스웨트", 2), ("포카리스웨트", 1.5, "L", "포카리스웨트", 3),
    ("메로나", 75, "ml", "메로나", 1),
    # a bare number no one counts packages in
    ("바나나맛우유", 240, None, "바나나맛우유", 1), ("신라면", 120, "", "신라면", 1), ("햇반", 210, "", "햇반", 1),
    # the size of the package written in the name
    ("1.5L 포카리스웨트", 1, "병", "포카리스웨트", 3), ("포카리스웨트 1.5리터짜리", 1, "병", "포카리스웨트", 3),
    ("500ml포카리스웨트", 2, "병", "포카리스웨트", 2), ("햇반(210g)", 2, "개", "햇반", 2), ("300g 햇반", 1, "개", "햇반", 300 / 210),
    ("포카리스웨트 340ml", 1, "캔", "포카리스웨트", 340 / 500),
    ("500미리 포카리스웨트", 1, "병", "포카리스웨트", 1), ("1.5리터포카리스웨트", 1, "병", "포카리스웨트", 3),
    ("900ml 바나나맛우유", 1, "잔", "바나나맛우유", _glass("바나나맛우유", "잔")),
    # ... is not counted again when the eaten amount is itself a weight
    ("햇반 210g", 210, "g", "햇반", 1), ("포카리스웨트 1.5L", 500, "ml", "포카리스웨트", 1), ("햇반 210g", 210, None, "햇반", 1),
    # a glass is not the bottle, a can is not the bottle
    ("포카리스웨트", 1, "잔", "포카리스웨트", _glass("포카리스웨트", "잔")),
    ("포카리스웨트 1.5L", 1, "컵", "포카리스웨트", _glass("포카리스웨트", "컵")),
    ("포카리스웨트", 1, "캔", "포카리스웨트", _glass("포카리스웨트", "캔")),
    # "1세트" of the burger is the set, once
    ("빅맥", 2, "세트", "빅맥 세트", 2), ("빅맥 세트", 1, "세트", "빅맥 세트", 1), ("빅맥 세트", 1, "개", "빅맥 세트", 1),
    ("신라면", 0, "봉지", "신라면", 0),
])
def test_the_eaten_amount_is_counted_once(typed, amount, unit, name, units):
    _assert_label(product_nutrition(typed, amount, unit), LABELS[name], units)


@pytest.mark.parametrize("typed, amount, unit", [
    ("빅맥 세트", 500, "g"), ("빅맥 세트", 500, None), ("빅맥 세트 500g", 1, "개"),  # the set row has no real weight
    ("신라면", 550, "ml"), ("신라면 550ml", 1, "개"),  # the water, not the noodles
    ("신라면", 1, "컵"), ("불닭볶음면", 1, "컵"),  # the cup version is another label
    ("포카리스웨트", 1, "봉지"),  # the powder
    ("신라면", 1, "세트"), ("초코파이", 1, "세트"), ("초코파이", 1, "박스"), ("메로나", 1, "조각"),
    ("햇반 210g 300g", 1, "개"),
    ("핫식스", 60, "mg"),  # its caffeine
    ("햇반 210g", None, "g"),  # a unit without a number is not 1 g
    ("신라면", float("nan"), "봉지"), ("신라면", float("inf"), "g"), ("신라면", -1, "봉지"),
])
def test_an_amount_the_label_cannot_measure_is_left_to_the_other_lookups(typed, amount, unit):
    assert product_nutrition(typed, amount, unit) is None


# ---------- the same rules on labels that are not shipped ----------

@pytest.fixture
def made_up_labels(tmp_path, monkeypatch):
    path = tmp_path / "labels.csv"
    path.write_text(
        "name,aliases,unit,unit_grams,kcal,protein_g,carbs_g,fat_g,macro_basis,confidence,source\n"
        "별콩칩,가람 별콩칩|콩과자,봉지,50,250,5,30,12,label,high,x\n"
        "별콩칩 세트,,세트,1,700,10,90,30,label,high,x\n"
        "달빛소다,,캔,200,80,0,20,0,label,high,x\n", encoding="utf-8")
    monkeypatch.setattr(curated_products, "PRODUCTS_CSV", path)
    curated_products._index.cache_clear()
    yield
    curated_products._index.cache_clear()


def test_rules_follow_the_table_not_the_shipped_products(made_up_labels):
    def kcal(*args):
        result = product_nutrition(*args)
        return None if result is None else result["kcal"]

    assert kcal("가람식품 별콩칩", 2, "봉") == 500.0
    assert kcal("가람 콩과자", 1, "개") == 250.0
    assert kcal("가람 별콩칩 세트", 1, "개") == kcal("별콩칩", 1, "세트") == 700.0
    assert kcal("별콩칩 세트", 300, "g") is None
    assert kcal("별콩칩 100g", 1, "봉지") == 500.0
    assert kcal("달빛소다", 0.5, "l") == 200.0
    for other in ("나래 별콩칩", "매운 별콩칩", "나래 콩과자", "이마트 콩과자", "별콩칩 매운맛", "가람 달빛소다"):
        assert kcal(other, 1, "개") is None, other


# ---------- the generated index shares the amount rules ----------

def _indexed(**kw):
    base = dict(key="p", name="p", kcal_100=50.0, protein_100=1.0, carbs_100=10.0, fat_100=1.0, unit_g=500.0,
                package_sizes=(500.0,), n_rows=1, category_lv3="음료류", serving_g=0.0)
    return curated_products.IndexedProduct(**{**base, **kw})


def test_indexed_products_read_weights_the_same_way(monkeypatch):
    rows = {"달숲음료": _indexed(key="달숲음료", name="달숲음료"),
            "달숲스낵": _indexed(key="달숲스낵", name="달숲스낵", kcal_100=500.0, unit_g=84.0, package_sizes=(84.0,),
                             category_lv3="과자류·빵류 또는 떡류"),
            "달숲믹스": _indexed(key="달숲믹스", name="달숲믹스", kcal_100=400.0, unit_g=234.0)}
    monkeypatch.setattr(curated_products, "_processed_index", lambda: rows)
    assert product_nutrition("달숲음료", 1.5, "L")["kcal"] == 750.0
    assert product_nutrition("달숲스낵", 84, None)["kcal"] == 420.0
    assert product_nutrition("달숲스낵", 2, None)["kcal"] == 840.0
    assert product_nutrition("달숲믹스", 24, "g")["kcal"] == 96.0
    assert product_nutrition("달숲믹스", 200, "ml") is None  # the made drink, not 200 g of powder
    assert product_nutrition("달숲믹스", 1, "리터") is None
