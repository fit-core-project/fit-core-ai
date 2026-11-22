"""Rules for receipt / sharing quantities, piece and cup weights, specific dish rows, category
fallback head nouns and packaged-product keys (cup spelling, powder sticks, shortened names)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from engines.food import curated_products
from engines.food.food_engine import _is_head_noun_bucket
from engines.food.food_query_normalization import analyze_food_query_for_search
from engines.food.food_reranker import (
    FoodSearchCandidate,
    _promote_specific_dish_row,
    build_food_candidate_dedupe_key,
)
from engines.food.food_units import FOOD_UNIT_GRAMS, resolve_portion_grams
from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import DietParseItem, ParsedDietLog


# ---------- piece weights from MFDS multi-count dish rows ----------

def test_mfds_piece_weight_for_a_fried_snack():
    assert resolve_portion_grams("치즈볼", 3, "개") == pytest.approx(84.9)
    assert resolve_portion_grams("닭다리튀김", 2, "개") == pytest.approx(164.0)  # "(1조각)" 82 g


def test_mfds_piece_weights_skip_rows_naming_another_cut():
    from engines.food.food_units import MFDS_PIECE_GRAMS
    # 닭튀김 multi-count rows are all wings / tenders / fillets, not a piece of fried chicken
    assert "닭튀김" not in MFDS_PIECE_GRAMS
    spec = importlib.util.spec_from_file_location(
        "build_piece_weights", Path(__file__).resolve().parents[1] / "scripts" / "build_piece_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._CUT_RE.search("봉 (5조각)") and not module._CUT_RE.search("쫀득고구마호떡 (3개입)")


def test_mfds_piece_weights_never_override_hand_values_or_shadow_a_suffix_entry():
    assert resolve_portion_grams("도넛", 1, "개") == 60.0  # hand-set 개 wins
    assert resolve_portion_grams("새우튀김", 2, "개") == 50.0
    assert resolve_portion_grams("마늘빵", 3, "조각") == pytest.approx(105.0)  # 빵 조각 still applies
    assert "마늘빵" not in FOOD_UNIT_GRAMS


# ---------- 컵 of a solid food ----------

def test_cup_of_a_cup_served_snack_is_one_serving():
    assert resolve_portion_grams("감자튀김", 0.5, "컵") == pytest.approx(60.0)
    assert resolve_portion_grams("감자튀김", 1, "컵") == pytest.approx(120.0)


def test_cup_of_a_drink_or_a_handful_food_keeps_its_cup_weight():
    assert resolve_portion_grams("우유", 1, "컵") == 200.0
    assert resolve_portion_grams("아몬드", 1, "컵") == 200.0  # 25 g handful serving is not a cup
    assert resolve_portion_grams("블루베리", 1, "컵") == 150.0  # explicit 컵 entry


# ---------- receipt / order list then the eater's portion ----------

def test_ordered_amounts_are_replaced_by_the_eaten_ones_after_the_marker():
    text = "회식 영수증 / 비빔국수 3그릇 / 소주 2병 / 나는 국수 1그릇이랑 소주 반병"
    items = [DietParseItem(food_name="비빔국수", amount=3, unit="그릇"),
             DietParseItem(food_name="소주", amount=2, unit="병"),
             DietParseItem(food_name="비빔국수", amount=1, unit="그릇"),
             DietParseItem(food_name="소주", amount=0.5, unit="병")]
    out = diet_parser._reconcile_amounts_with_text(ParsedDietLog(items=items), text).items
    assert [(i.food_name, i.amount, i.unit) for i in out] == [("비빔국수", 1, "그릇"), ("소주", 0.5, "병")]


def test_the_same_food_eaten_twice_after_the_marker_is_kept():
    text = "나는 아침에 우유 한 잔, 자기 전에 우유 한 잔 더"
    items = [DietParseItem(food_name="우유", amount=1, unit="잔"),
             DietParseItem(food_name="우유", amount=1, unit="잔")]
    out = diet_parser._reconcile_amounts_with_text(ParsedDietLog(items=items), text).items
    assert len(out) == 2


@pytest.mark.parametrize("text, names", [
    ("아침 우유 1잔 마시고 자기 전에 나는 우유 1잔 더", ["우유", "우유"]),
    ("커피 1잔 마시고 오후에 내가 또 커피 1잔", ["커피", "커피"]),
    ("점심 국수 1그릇 먹었고 저녁에 나는 잔치국수 1그릇", ["국수", "잔치국수"]),
    ("라면 1개 먹고 밤에 내가 컵라면 1개 또 먹음", ["라면", "컵라면"]),
    ("아침 사과 1개, 점심 김치찌개 1인분, 저녁 저는 사과 1개", ["사과", "김치찌개", "사과"]),
    ("아침에 김밥 1줄 먹고 저녁엔 내가 김밥 1줄 또 먹음", ["김밥", "김밥"]),
    ("오전에 커피 1잔, 오후엔 내가 아이스커피 1잔 사옴", ["커피", "아이스커피"]),
])
def test_separate_eating_events_after_a_marker_keep_every_mention(text, names):
    items = [DietParseItem(food_name=n, amount=1, unit="잔") for n in names]
    out = diet_parser._reconcile_amounts_with_text(ParsedDietLog(items=items), text).items
    assert [i.food_name for i in out] == names


def test_a_marker_without_an_order_cue_is_not_a_receipt():
    items = [DietParseItem(food_name="김밥", amount=2, unit="줄"),
             DietParseItem(food_name="김밥", amount=1, unit="줄")]
    out = diet_parser._reconcile_amounts_with_text(ParsedDietLog(items=items), "김밥 2줄 싸왔고 나는 김밥 1줄").items
    assert len(out) == 2


def test_without_a_marker_amounts_follow_the_text_as_before():
    items = [DietParseItem(food_name="계란", amount=200, unit="g")]
    out = diet_parser._reconcile_amounts_with_text(ParsedDietLog(items=items), "계란 2개").items
    assert (out[0].amount, out[0].unit) == (2, "개")


# ---------- sharing scope ----------

def _share(items, text):
    return [i.kcal for i in diet_parser._apply_portion_context(ParsedDietLog(items=items), text).items]


def test_share_phrase_after_a_topic_noun_divides_only_that_item():
    items = [DietParseItem(food_name="떡볶이", amount=1, unit="인분", kcal=600.0),
             DietParseItem(food_name="소주", amount=1, unit="병", kcal=400.0)]
    assert _share(items, "떡볶이 1인분, 소주 1병 (소주는 넷이 나눠 마심)") == [600.0, pytest.approx(100.0)]


def test_share_topic_for_the_food_divides_every_non_drink_item():
    items = [DietParseItem(food_name="골뱅이무침", amount=1, unit="접시", kcal=600.0),
             DietParseItem(food_name="노가리", amount=1, unit="접시", kcal=300.0),
             DietParseItem(food_name="맥주", amount=1, unit="잔", kcal=200.0)]
    assert _share(items, "골뱅이무침, 노가리, 맥주 1잔 / 안주는 셋이서") == [
        pytest.approx(200.0), pytest.approx(100.0), 200.0]


@pytest.mark.parametrize("text", ["삼겹살 3인분, 공기밥 1공기, 소주 2병, 안주는 셋이서 나눠 먹음",
                                  "삼겹살 3인분, 공기밥 1공기, 소주 2병, 음식은 셋이서 나눠 먹음"])
def test_share_topic_for_the_food_keeps_personal_portions_whole(text):
    items = [DietParseItem(food_name="삼겹살", amount=3, unit="인분", kcal=1500.0),
             DietParseItem(food_name="공기밥", amount=1, unit="공기", kcal=300.0),
             DietParseItem(food_name="소주", amount=2, unit="병", kcal=800.0)]
    assert _share(items, text) == [pytest.approx(500.0), 300.0, 800.0]


def test_share_phrase_in_parentheses_divides_the_item_before_it():
    items = [DietParseItem(food_name="짜장면", amount=1, unit="그릇", kcal=800.0),
             DietParseItem(food_name="탕수육", amount=1, unit="인분", kcal=900.0)]
    assert _share(items, "짜장면 1그릇 / 탕수육 1인분 (둘이서 나눠 먹음)") == [800.0, pytest.approx(450.0)]


def test_unscoped_share_phrase_keeps_the_whole_log_rule():
    items = [DietParseItem(food_name="족발", amount=1, unit="인분", kcal=1200.0),
             DietParseItem(food_name="막국수", amount=1, unit="인분", kcal=600.0)]
    assert _share(items, "족발이랑 막국수 셋이서 먹음") == [pytest.approx(400.0), pytest.approx(200.0)]


# ---------- specific dish row over the bare head row ----------

def _row(name, rep, kcal, data_type="음식", basis="g"):
    doc = SimpleNamespace(metadata={"food_id": name, "name": name, "rep_name": rep, "data_type": data_type,
                                    "kcal": kcal, "basis_unit": basis}, page_content=name)
    return FoodSearchCandidate(document=doc, vector_score=0.2, source_query="q", source_query_index=0,
                               original_rank=0, dedupe_key=build_food_candidate_dedupe_key(doc))


def _top_name(query, rows):
    out = _promote_specific_dish_row(analyze_food_query_for_search(query), rows)
    return out[0].document.metadata["name"]


def test_specific_dish_row_under_its_head_is_promoted_over_the_bare_head_row():
    rows = [_row("찌개", "찌개", 40.0), _row("찌개 부대찌개", "찌개", 120.0)]
    assert _top_name("부대찌개", rows) == "찌개 부대찌개"


def test_specific_row_is_not_promoted_when_density_is_close_or_it_is_an_ingredient():
    close = [_row("찌개", "찌개", 100.0), _row("찌개 부대찌개", "찌개", 120.0)]
    assert _top_name("부대찌개", close) == "찌개"
    raw = [_row("옥수수", "옥수수", 100.0), _row("옥수수 찰옥수수 말린것", "옥수수", 350.0, data_type="원재료성 식품")]
    assert _top_name("찰옥수수", raw) == "옥수수"


# ---------- category fallback head noun ----------

def _rows(reps):
    return [{"rep_name": rep} for rep in reps]


def test_variant_word_bucket_of_one_dish_family_is_not_a_category():
    assert not _is_head_noun_bucket("골드", _rows(["피자"] * 9 + ["라떼"]))


def test_dish_word_bucket_is_a_category_even_under_one_rep():
    assert _is_head_noun_bucket("파스타", _rows(["스파게티"] * 9 + ["피자"]))  # serving-table dish word
    assert _is_head_noun_bucket("볶음", _rows(["제육볶음", "김치볶음", "오징어볶음"]))


# ---------- packaged-product keys and powders ----------

def _product(**kw):
    base = dict(key="p", name="p", kcal_100=100.0, protein_100=1.0, carbs_100=10.0, fat_100=1.0,
                unit_g=100.0, package_sizes=(), n_rows=1, category_lv3="", serving_g=0.0)
    base.update(kw)
    return curated_products.IndexedProduct(**base)


@pytest.fixture
def fake_index(monkeypatch):
    def install(rows):
        index = {p.key: p for p in rows}
        monkeypatch.setattr(curated_products, "_processed_index", lambda: index)
        curated_products._family_rows.cache_clear()
    yield install
    curated_products._family_rows.cache_clear()


def _builder():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_product_index.py"
    spec = importlib.util.spec_from_file_location("build_product_index", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_english_package_word_has_one_key_spelling_on_query_and_index_side():
    assert curated_products._norm_key("새우탕Cup 매운맛") == "새우탕컵매운맛"
    assert curated_products._norm_key("새우탕 컵") == "새우탕컵"
    assert _builder().normalise_name("새우탕Cup매운맛") == "새우탕컵매운맛"


def test_builder_keeps_only_real_powders_among_dense_drink_rows():
    builder = _builder()
    assert builder.is_entry_error(215.0, "음료류", "100ml")  # per-package energy typed per 100 ml
    assert not builder.is_entry_error(420.0, "음료류", "100g")  # coffee-mix powder
    assert builder.is_entry_error(277.0, "음료류", "100g")  # 유자청 / concentrate base
    assert not builder.is_entry_error(55.0, "음료류", "100g")  # ready-to-drink on a g basis
    assert builder.is_entry_error(950.0, "과자류·빵류 또는 떡류", "100g")


def test_builder_never_medians_a_powder_with_ready_to_drink_rows():
    builder = _builder()
    tea = {"category_lv3": "음료류", "kcal_100": 50.0}
    powder = {"category_lv3": "음료류", "kcal_100": 330.0}
    assert builder.single_basis([tea, powder]) == [tea]  # tie: the ready-to-drink reading
    assert builder.single_basis([tea, powder, dict(powder)]) == [powder, powder]
    snack = {"category_lv3": "과자류·빵류 또는 떡류", "kcal_100": 500.0}
    assert builder.single_basis([snack, dict(snack)]) == [snack, snack]


def test_powder_drink_row_counts_sticks_and_is_not_a_made_drink():
    powder = _product(key="커피믹스", kcal_100=420.0, unit_g=234.0, package_sizes=(234.0,), category_lv3="음료류")
    assert curated_products._indexed_grams(powder, "커피믹스", 2.0, "봉") == pytest.approx(24.0)
    assert curated_products._indexed_grams(powder, "커피믹스", 1.0, "병") is None
    assert curated_products._indexed_grams(powder, "커피믹스", 1.0, "잔") is None
    ready = _product(key="두유", kcal_100=60.0, unit_g=190.0, package_sizes=(190.0,), category_lv3="음료류")
    assert curated_products._indexed_grams(ready, "두유", 1.0, "개") == 190.0


def test_line_sold_ready_to_drink_and_as_powder_guesses_the_ready_row(fake_index):
    fake_index([
        _product(key="쿨쉐이크초코", kcal_100=380.0, unit_g=150.0, category_lv3="음료류", maker_root="가"),
        _product(key="쿨쉐이크바닐라맛", kcal_100=80.0, unit_g=250.0, category_lv3="특수영양식품", maker_root="가"),
        _product(key="쿨쉐이크딸기우유", kcal_100=82.0, unit_g=250.0, category_lv3="특수영양식품", maker_root="가"),
    ])
    hit = curated_products.find_processed_product("쿨쉐이크")
    assert hit is not None and hit.kcal_100 < 100


def test_shortened_product_name_uses_its_few_containing_rows_and_powder_stick(fake_index):
    fake_index([_product(key="maxim실버라인커피믹스", kcal_100=420.0, unit_g=234.0, category_lv3="음료류")])
    family = curated_products.product_family_density("실버라인")
    assert family is not None and family["kcal_100"] == 420.0 and family["unit_g"] == 12.0
    # the leading brand word may be spelled differently from the label ("맥심" vs "Maxim")
    assert curated_products.product_family_density("맥심 실버라인") is not None


def test_few_containing_rows_of_different_categories_are_not_a_family(fake_index):
    fake_index([_product(key="maxim실버라인커피믹스", kcal_100=420.0, category_lv3="음료류"),
                _product(key="오리온실버라인쿠키", kcal_100=480.0, category_lv3="과자류·빵류 또는 떡류")])
    assert curated_products.product_family_density("실버라인") is None
