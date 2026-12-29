"""Fresh produce is not the juice, cake or ice cream that shares its words (synthetic product index)."""
from __future__ import annotations

import csv

import pytest

from engines.food import curated_products as cp

SNACK, DRINK, DAIRY = "과자류·빵류 또는 떡류", "음료류", "유가공품류"
ICE, PACK, PICKLE = "빙과류", "농산가공식품류", "절임류 또는 조림류"


def _row(name, category, kcal, maker="가나식품", unit_g=100.0, **extra):
    return cp.IndexedProduct(key=cp._norm_key(name), name=name, kcal_100=kcal, protein_100=1.0, carbs_100=kcal / 4,
                             fat_100=0.0, unit_g=unit_g, package_sizes=(unit_g,), n_rows=1, maker_root=maker,
                             category_lv3=category, **extra)


@pytest.fixture
def use_index(monkeypatch):
    def install(*rows):
        index = {row.key: row for row in rows}
        monkeypatch.setattr(cp, "_processed_index", lambda: index)
        cp._family_rows.cache_clear()
    yield install
    cp._family_rows.cache_clear()


def _no_product(name, unit="개"):
    assert cp.find_processed_product(name) is None
    assert cp.find_processed_product(name, allow_single_line=False) is None
    assert cp.product_nutrition(name, 1, unit) is None
    assert cp.product_nutrition(name, 150, "g") is None
    assert cp.product_family_density(name) is None


# --- a describing word in front of produce, and a product that adds a form to it ---

@pytest.mark.parametrize("name, product", [
    ("유기농 당근", _row("유기농 당근주스", DRINK, 31)),
    ("유기농당근", _row("유기농 당근주스", DRINK, 31)),
    ("미니당근", _row("미니 당근케이크", SNACK, 278)),
    ("당근 스틱", _row("바바 당근 스틱", SNACK, 358)),
    ("햇사과", _row("햇사과주스", DRINK, 59)),
    ("신선한 사과", _row("신선한 사과즙", DRINK, 64)),
    ("잘익은 망고", _row("잘익은 망고젤리", SNACK, 330)),
    ("필리핀산 바나나", _row("필리핀산 바나나칩", SNACK, 520)),
    ("이마트사과", _row("이마트 사과파이", SNACK, 380)),
    ("샐러리", _row("샐러리아 그릭요거트", DAIRY, 97)),
])
def test_described_produce_is_not_the_product_that_adds_a_form(use_index, name, product):
    use_index(product)
    _no_product(name)


# --- the product has exactly the name of the produce ---

@pytest.mark.parametrize("name, product", [
    ("골드키위", _row("골드키위", DRINK, 54)),  # the energy of the fruit does not make a drink the fruit
    ("납작복숭아", _row("납작복숭아", DRINK, 44)),
    ("제주 감귤", _row("제주감귤", DRINK, 49)),
    ("구운 고구마", _row("구운 고구마", SNACK, 394)),
    ("냉동 망고", _row("냉동망고", ICE, 140)),
    ("냉동 망고", _row("냉동망고", PACK, 320)),  # a pack, but dried or sugared
    ("냉동 망고", _row("냉동망고", "", 65)),  # nothing says what it is
])
def test_an_exact_name_does_not_make_a_product_the_produce(use_index, name, product):
    use_index(product)
    _no_product(name)


@pytest.mark.parametrize("name", ["사과", "사과맛", "사과향", "apple", "사과 반쪽", "깎은 사과", "사과(주스)"])
def test_bare_produce_and_its_bare_flavour_have_no_namesake_density(use_index, name):
    use_index(_row("사과", ICE, 65.5), _row("사과맛젤리", SNACK, 330), _row("사과맛캔디", SNACK, 390))
    _no_product(name)


def test_family_median_keeps_only_the_packs_of_the_produce(use_index):
    use_index(_row("감자칩", SNACK, 550), _row("감자스낵", SNACK, 520), _row("감자떡", SNACK, 210),
              _row("세척감자", PACK, 70), _row("깐감자", PACK, 78), _row("감자플레이크", PACK, 360))
    family = cp.product_family_density("감자")
    assert family["rows"] == 2
    assert family["kcal_100"] == pytest.approx(74)


@pytest.mark.parametrize("category, kcal", [(SNACK, 354), (DRINK, 45)])
def test_a_sweet_or_a_drink_named_after_a_nut_is_not_the_nut(use_index, category, kcal):
    use_index(_row("땅콩", category, kcal))
    _no_product("땅콩")


def test_a_few_contained_rows_are_checked_too(use_index):
    use_index(_row("우리집 특별한 미니당근 케이크", SNACK, 278))
    assert cp.product_family_density("미니 당근") is None


def test_a_washed_or_frozen_pack_of_the_produce_is_still_found(use_index):
    use_index(_row("냉동 망고", PACK, 65), _row("세척당근", PACK, 41))
    assert cp.find_processed_product("냉동 망고").name == "냉동 망고"
    assert cp.product_nutrition("냉동 망고", 200, "g")["kcal"] == pytest.approx(130)
    assert cp.product_family_density("세척 당근")["kcal_100"] == pytest.approx(41)


# --- explicit drinks, forms, brands and packaged food keep their rows ---

@pytest.mark.parametrize("name, category, kcal", [
    ("당근주스", DRINK, 36), ("유기농 당근주스", DRINK, 31), ("배즙", DRINK, 46), ("갈아만든배", DRINK, 48),
    ("딸기우유", DAIRY, 75), ("당근케이크", SNACK, 370), ("사과맛젤리", SNACK, 330), ("바나나킥", SNACK, 420),
    ("감자스틱", SNACK, 500), ("고구마스틱", SNACK, 510),  # nobody eats a raw tuber in sticks
    ("꿀땅콩", SNACK, 540), ("구운 아몬드", SNACK, 610),  # honey-coated, and roasted nuts sold as a snack
    ("썬키스트 오렌지", DRINK, 40),("델몬트 망고", DRINK, 45), ("불가리스 사과", DAIRY, 97),
])
def test_named_products_still_resolve(use_index, name, category, kcal):
    use_index(_row(name, category, kcal))
    assert cp.find_processed_product(name).name == name
    assert cp.product_nutrition(name, 100, "g")["kcal"] == pytest.approx(kcal)
    assert cp.product_family_density(name)["kcal_100"] == pytest.approx(kcal)


def test_brand_flavour_spelling_still_resolves(use_index):
    use_index(_row("불가리스 사과", DAIRY, 97), _row("사과", ICE, 65))
    assert cp.find_processed_product("불가리스 사과맛").name == "불가리스 사과"


@pytest.mark.parametrize("name", ["건망고", "말린 망고"])
def test_dried_fruit_asks_for_the_dried_product(use_index, name):
    use_index(_row(name, PACK, 320))
    assert cp.product_family_density(name)["kcal_100"] == pytest.approx(320)


def test_a_brand_that_looks_like_an_adjective_is_told_by_its_maker(use_index):
    line = [_row(f"자연은 {fruit}", DRINK, 40, maker="웅진식품") for fruit in ("토마토", "알로에", "제주감귤")]
    use_index(*line)
    assert cp.find_processed_product("자연은 토마토").name == "자연은 토마토"
    # the same labels from as many makers: the word only describes
    use_index(*[_row(p.name, DRINK, 40, maker=maker) for p, maker in zip(line, ("가식품", "나식품", "다식품"))])
    assert cp.find_processed_product("자연은 토마토") is None


@pytest.mark.parametrize("amount, unit, found", [
    (1, "병", True), (1, "잔", True), (200, "ml", True), (1, "개", False), (1, "컵", False), (1, "캔", False),
    (200, "g", False),
])
def test_a_drink_unit_says_the_produce_name_is_a_drink(use_index, amount, unit, found):
    use_index(_row("골드키위", DRINK, 51, unit_g=200.0))
    assert (cp.product_nutrition("골드키위", amount, unit) is not None) is found


def test_a_drink_unit_does_not_open_other_products(use_index):
    use_index(_row("골드키위", ICE, 120))
    assert cp.product_nutrition("골드키위", 1, "잔") is None


# --- the rule comes from the catalog, not from a list of fruits ---

@pytest.fixture
def invented_catalog(tmp_path, monkeypatch):
    path = tmp_path / "foods.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "rep_name", "data_type", "major_category", "kcal"])
        writer.writerows([
            ["별나래 생것", "별나래(달나래)", "원재료성", "과일류", "50"],
            ["별나래 은하별 생것", "별나래(달나래)", "원재료성", "과일류", "60"],
            ["별나래즙 착즙", "별나래즙", "원재료성", "과일류", "45"],
            ["별국수 삶은것", "별국수", "원재료성", "감자 및 전분류", "120"],
        ])
    monkeypatch.setattr(cp, "GENERIC_FOOD_CSV", path)


@pytest.mark.parametrize("name", ["별나래", "달나래", "은하별", "유기농 별나래", "은하별 별나래", "별나래 스틱"])
def test_catalog_names_aliases_and_varieties_are_guarded(use_index, invented_catalog, name):
    use_index(_row(name, SNACK, 400), _row(f"{name}주스", DRINK, 50))
    _no_product(name)
    use_index(_row(name, PACK, 58))
    assert cp.product_family_density(name)["kcal_100"] == pytest.approx(58)


@pytest.mark.parametrize("name", ["별나래즙", "별국수", "무지개 별나래"])
def test_juice_starch_and_unknown_words_are_not_plain_produce(use_index, invented_catalog, name):
    use_index(_row(name, DRINK, 45))
    assert cp.find_processed_product(name).name == name


def test_without_a_catalog_nothing_is_guarded(use_index, tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "GENERIC_FOOD_CSV", tmp_path / "missing.csv")
    use_index(_row("골드키위", DRINK, 51))
    assert cp.find_processed_product("골드키위") is not None
