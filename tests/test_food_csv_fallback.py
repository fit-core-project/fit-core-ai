"""FoodSearchEngine without a usable vector index: whole-name matching on food_db_clean.csv.

Synthetic rows only. Each test pins a naming rule of the MFDS table, never a dataset case.
"""
from __future__ import annotations

import csv
import sys
import types
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr

RAW = "원재료성 식품"
DISH = "음식"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "sugar_g", "fiber_g", "sodium_mg", "embed_text"]


def _row(name, rep="", data_type=DISH, category="", *, kcal=100.0, protein=5.0, carb=10.0, fat=3.0, basis="g"):
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        for number, row in enumerate(rows, start=1):
            writer.writerow({"food_id": f"F{number:03d}", **row})


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fr._food_name_vocab.cache_clear()


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """Build an engine over a synthetic CSV (rows=None: no CSV file). No vector index by default."""
    monkeypatch.setenv("AI_EMBEDDING_DEVICE", "cpu")
    csv_path = tmp_path / "food_db_clean.csv"
    monkeypatch.setattr(fe, "FOOD_CSV_PATH", csv_path)
    monkeypatch.setattr(fr, "_FOOD_DB_CSV_PATH", csv_path)
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "missing_index")

    def build(rows):
        if rows is not None:
            _write_csv(csv_path, rows)
        _clear_caches()
        return fe.FoodSearchEngine()

    yield build
    _clear_caches()


def _install_vector_store(tmp_path, monkeypatch, *, count=3, open_error=None, search=None):
    index_dir = tmp_path / "food_chroma_db"
    index_dir.mkdir()
    (index_dir / "chroma.sqlite3").write_bytes(b"synthetic")

    class _Chroma:
        def __init__(self, **_kwargs):
            if open_error is not None:
                raise open_error
            self._collection = SimpleNamespace(count=lambda: count)

        def similarity_search_with_score(self, query, k, **_kwargs):
            return search(query)

    module = types.ModuleType("langchain_chroma")
    module.Chroma = _Chroma
    monkeypatch.setitem(sys.modules, "langchain_chroma", module)
    monkeypatch.setattr(fe, "build_embeddings", lambda: object())
    monkeypatch.setattr(fe, "FOOD_DB_DIR", index_dir)


# ---------- availability ----------

def test_engine_is_unavailable_when_index_and_csv_are_both_missing(make_engine):
    engine = make_engine(None)
    assert engine.available is False
    assert engine.search("김치찌개", 100, "g") is None


@pytest.mark.parametrize("rows", [[], [_row("김치찌개", kcal="", protein="", carb="", fat="")]])
def test_csv_without_a_usable_row_is_not_a_database(make_engine, rows):
    assert make_engine(rows).available is False


def test_csv_alone_is_enough_and_never_loads_the_embedding_model(make_engine, monkeypatch):
    loads = []
    monkeypatch.setattr(fe, "build_embeddings", lambda: loads.append(1))
    engine = make_engine([_row("김치찌개", kcal=60, protein=4, carb=5, fat=2.5)])

    hit = engine.search("김치찌개", 200, "g")

    assert engine.available is True
    assert loads == []
    assert (hit["kcal"], hit["protein_g"], hit["carbs_g"], hit["fat_g"]) == (120.0, 8.0, 10.0, 5.0)
    assert (hit["source"], hit["matched_name"], hit["resolved_grams"]) == ("db", "김치찌개", 200.0)


def test_global_engine_uses_the_csv(make_engine, monkeypatch):
    make_engine([_row("김치찌개")])
    monkeypatch.setattr(fe, "_engine_instance", None)
    assert fe.get_food_engine().search("김치찌개", 100, "g")["matched_name"] == "김치찌개"


@pytest.mark.parametrize("broken", [{"count": 0}, {"open_error": RuntimeError("corrupt index")}])
def test_empty_or_broken_vector_index_falls_back_to_the_csv(make_engine, tmp_path, monkeypatch, broken):
    _install_vector_store(tmp_path, monkeypatch, **broken)
    engine = make_engine([_row("김치찌개")])
    assert engine.available is True
    assert engine.search("김치찌개", 100, "g")["matched_name"] == "김치찌개"


def test_empty_index_directory_falls_back_to_the_csv(make_engine, tmp_path, monkeypatch):
    (tmp_path / "empty_index").mkdir()
    monkeypatch.setattr(fe, "FOOD_DB_DIR", tmp_path / "empty_index")
    assert make_engine([_row("김치찌개")]).search("김치찌개", 100, "g") is not None


def test_broken_vector_index_without_csv_is_unavailable(make_engine, tmp_path, monkeypatch):
    _install_vector_store(tmp_path, monkeypatch, open_error=RuntimeError("corrupt index"))
    engine = make_engine(None)
    assert engine.available is False
    assert engine.search("김치찌개", 100, "g") is None


def test_vector_search_error_falls_back_per_query(make_engine, tmp_path, monkeypatch):
    def fail(_query):
        raise RuntimeError("index went away")

    _install_vector_store(tmp_path, monkeypatch, search=fail)
    engine = make_engine([_row("김치찌개")])
    assert engine.search("김치찌개", 100, "g")["matched_name"] == "김치찌개"
    assert engine.search("알수없는음식", 100, "g") is None


def test_healthy_vector_index_still_answers(make_engine, tmp_path, monkeypatch):
    doc = SimpleNamespace(page_content="흑임자죽", metadata={
        "food_id": "V1", "name": "흑임자죽", "kcal": 80.0, "protein_g": 2.0, "carb_g": 12.0, "fat_g": 2.0,
        "basis_value": 100.0, "basis_unit": "g"})
    _install_vector_store(tmp_path, monkeypatch, search=lambda _query: [(doc, 0.05)])
    hit = make_engine([_row("김치찌개")]).search("흑임자죽", 100, "g")
    assert (hit["matched_name"], hit["similarity"]) == ("흑임자죽", 0.95)


# ---------- names that identify a row ----------

_NAMED_ROWS = [
    _row("달걀 생것", "달걀", RAW, "난류", kcal=136),
    _row("달걀 삶은것", "달걀", RAW, "난류", kcal=145),
    _row("달걀찜", category="찜류", kcal=90),
    _row("감자 생것", "감자", RAW, "감자 및 전분류", kcal=70),
    _row("감자 삶은것", "감자", RAW, "감자 및 전분류", kcal=75),
    _row("해물 스파게티", "스파게티", kcal=130),
    _row("돈가스 고구마", "돈가스", kcal=270),
    _row("떡볶이 치즈떡볶이", "떡볶이", kcal=180),
    _row("햄버거 불고기버거", "햄버거", kcal=240),
    _row("닭튀김 후라이드 치킨", "닭튀김", kcal=290),
    _row("커피 바닐라라떼 아이스 L", "커피", kcal=65, basis="ml"),
    _row("완자전 소고기(동그랑땡/육원전)", "완자전", kcal=210),
    _row("귤 한라봉 생것", "귤", RAW, "과일류", kcal=45),
    _row("바나나 생것", "바나나", RAW, "과일류", kcal=84),
    _row("사과 부사 생것", "사과", RAW, "과일류", kcal=53),
    _row("사과 아오리 생것", "사과", RAW, "과일류", kcal=50),
]


@pytest.mark.parametrize("query, expected", [
    ("돈가스 고구마", "돈가스 고구마"),                      # exact
    ("해물스파게티", "해물 스파게티"),                       # spacing only
    ("삶은 계란", "달걀 삶은것"),                            # alias rule
    ("계란찜", "달걀찜"),                                    # 계란 = 달걀
    ("삶은 감자", "감자 삶은것"),                            # state word first
    ("고구마돈가스", "돈가스 고구마"),                       # MFDS word order
    ("계란", "달걀 생것"),                                   # plain row, raw one first
    ("바나나 1개", "바나나 생것"),                           # trailing quantity
    ("치즈떡볶이", "떡볶이 치즈떡볶이"),                     # dish under its category
    ("불고기버거", "햄버거 불고기버거"),
    ("후라이드치킨", "닭튀김 후라이드 치킨"),
    ("바닐라라떼", "커피 바닐라라떼 아이스 L"),              # size words
    ("사과", "사과 부사 생것"),                              # varieties of one fruit agree
    ("한라봉", "귤 한라봉 생것"),                            # variety name
    ("동그랑땡", "완자전 소고기(동그랑땡/육원전)"),          # listed synonym
])
def test_whole_names_and_unambiguous_aliases_match(make_engine, query, expected):
    assert make_engine(_NAMED_ROWS).search(query, 100, "g")["matched_name"] == expected


@pytest.mark.parametrize("query, expected", [
    ("천도복숭아", "복숭아 천도 생것"),
    ("천도 복숭아", "복숭아 천도 생것"),
    ("생 천도복숭아", "복숭아 천도 생것"),                   # with the state named too
    ("천도복숭아 생것", "복숭아 천도 생것"),
    ("골드키위", "키위 골드 생것"),                          # a colour or grade tells the kinds apart
    ("그린키위", "키위 그린 생것"),
    ("아오리사과", "사과 아오리 껍질 포함 생것"),            # peel and seeds are no variety
    ("캠벨얼리포도", "포도 캠벨얼리 껍질+씨포함 생것"),
])
def test_variety_said_before_the_fruit_is_its_row(make_engine, query, expected):
    engine = make_engine([
        _row("복숭아 백도 생것", "복숭아", RAW, "과일류", kcal=49, protein=0.6, carb=13.1, fat=0),
        _row("복숭아 천도 생것", "복숭아", RAW, "과일류", kcal=39, protein=0.8, carb=9.4, fat=0.2),
        _row("키위 골드 생것", "키위", RAW, "과일류", kcal=54, protein=0.8, carb=13.7, fat=0.3),
        _row("키위 그린 생것", "키위", RAW, "과일류", kcal=66, protein=0.9, carb=16.1, fat=0.6),
        _row("사과 아오리 껍질 포함 생것", "사과", RAW, "과일류", kcal=49, protein=0.3, carb=13.4, fat=0),
        _row("포도 캠벨얼리 껍질+씨포함 생것", "포도", RAW, "과일류", kcal=58, protein=0.7, carb=15, fat=0.1),
    ])
    assert engine.search(query, 100, "g")["matched_name"] == expected


def test_variety_first_name_scales_every_macro_to_the_measured_weight(make_engine):
    engine = make_engine([_row("복숭아 천도 생것", "복숭아", RAW, "과일류", kcal=39, protein=0.8, carb=9.4, fat=0.2)])
    hit = engine.search("천도복숭아", 150, "g")
    assert (hit["kcal"], hit["protein_g"], hit["carbs_g"], hit["fat_g"]) == (58.5, 1.2, 14.1, 0.3)


@pytest.mark.parametrize("query, rows", [
    ("순무", [_row("무 순 생것", "무", RAW, "채소류")]),                      # shoots of another plant
    ("뿌리더덕", [_row("더덕 뿌리 생것", "더덕", RAW, "채소류")]),            # a part is no variety
    ("개량종딸기", [_row("딸기 개량종 말린것", "딸기", RAW, "과일류")]),      # measured dried only
    ("천도복숭아", [_row("복숭아 천도 생것", "복숭아", RAW, "과일류"),        # a food of its own, measured dried
                    _row("천도복숭아 말린것", "천도복숭아", RAW, "과일류", kcal=250)]),
    ("아오리사과", [_row("사과 아오리 껍질제거 생것", "사과", RAW, "과일류"),  # its rows contradict each other
                    _row("사과 아오리 껍질 포함 생것", "사과", RAW, "과일류", protein=20, carb=2, fat=1)]),
])
def test_variety_first_name_is_refused_without_a_row_of_that_very_food(make_engine, query, rows):
    assert make_engine(rows).search(query, 100, "g") is None


def test_a_row_of_the_very_name_beats_the_variety_of_another_food(make_engine):
    engine = make_engine([
        _row("복숭아 천도 생것", "복숭아", RAW, "과일류", kcal=50),
        _row("천도복숭아 생것", "천도복숭아", RAW, "과일류", kcal=40),
    ])
    assert engine.search("천도복숭아", 100, "g")["matched_name"] == "천도복숭아 생것"


def test_exact_name_wins_wherever_it_is_in_the_csv(make_engine):
    rows = [_row(f"떡볶이 {kind}", "떡볶이", kcal=160) for kind in ("궁중", "로제", "짜장", "해물", "국물")]
    engine = make_engine(rows + [_row("떡볶이", kcal=150)])
    assert engine.search("떡볶이", 100, "g")["matched_name"] == "떡볶이"


def test_same_name_in_g_and_ml_follows_the_logged_unit(make_engine):
    engine = make_engine([_row("식혜", kcal=45, basis="g"), _row("식혜", kcal=47, basis="ml")])
    assert engine.search("식혜", 100, "g")["kcal"] == 45.0
    assert engine.search("식혜", 100, "ml")["kcal"] == 47.0


def test_row_without_nutrition_does_not_hide_a_filled_one(make_engine):
    blank = _row("미역국", kcal="", protein="", carb="", fat="")
    assert make_engine([blank, _row("미역국", kcal=20)]).search("미역국", 100, "g")["kcal"] == 20.0


def test_cooked_row_stands_for_a_bare_pulse_name(make_engine):
    engine = make_engine([
        _row("병아리콩 말린것", "병아리콩", RAW, "두류", kcal=370),
        _row("병아리콩 말린것을 삶은 것", "병아리콩", RAW, "두류", kcal=160),
    ])
    assert engine.search("병아리콩", 100, "g")["kcal"] == 160.0
    assert engine.search("병아리콩 말린것", 100, "g")["kcal"] == 370.0


def test_portion_rules_are_shared_with_the_vector_path(make_engine):
    engine = make_engine([_row("차조밥", category="밥류", kcal=150), _row("김치찌개", kcal=60)])
    assert engine.search("차조밥", 1, "공기")["resolved_grams"] == 210.0
    serving = engine.search("김치찌개")
    assert (serving["resolved_amount"], serving["resolved_unit"], serving["kcal"]) == (1.0, "인분", 240.0)


# ---------- rows that only look like the food ----------

@pytest.mark.parametrize("query, row", [
    ("콜라", _row("케이크 쇼콜라 케이크", "케이크")),
    ("치킨", _row("햄버거 치킨", "햄버거")),
    ("소주", _row("소금", data_type=RAW)),
    ("고구마", _row("돈가스 고구마", "돈가스")),
    ("된장", _row("찌개 된장", "찌개")),
    ("오렌지", _row("주스 오렌지", "주스", basis="ml")),
    ("두부면", _row("두부")),
    ("순대국밥", _row("순대")),
    ("닭가슴살", _row("샐러드 닭가슴살", "샐러드")),
    ("딸기우유", _row("아이스크림 딸기우유", "아이스크림")),
    ("홍시", _row("아이스 홍시")),
    ("돼지고기", _row("김치찌개(돼지고기)", "김치찌개")),
    ("돼지고기", _row("불고기(돼지고기)", "불고기")),
    ("참치", _row("김치찌개(참치)", "김치찌개")),
    ("삶은 달걀", _row("달걀 생것", "달걀", RAW, "난류")),
    ("고추", _row("고추 말린것", "고추", RAW, "채소류")),
    ("", _row("김치찌개")),
])
def test_partial_or_modifier_matches_are_refused(make_engine, query, row):
    engine = make_engine([row])
    assert engine.available is True
    assert engine.search(query, 100, "g") is None


def test_bare_name_is_refused_when_its_rows_disagree(make_engine):
    engine = make_engine([
        _row("국수 생것", "국수", RAW, "곡류", kcal=280),
        _row("국수 삶은것", "국수", RAW, "곡류", kcal=120),
    ])
    assert engine.search("국수", 100, "g") is None
    assert engine.search("삶은 국수", 100, "g")["matched_name"] == "국수 삶은것"


def test_synonym_claimed_by_two_dishes_is_refused(make_engine):
    alone = make_engine([_row("개피떡(바람떡)", "개피떡")])
    assert alone.search("바람떡", 100, "g")["matched_name"] == "개피떡(바람떡)"
    shared = make_engine([_row("개피떡(바람떡)", "개피떡"), _row("꿀떡(바람떡)", "꿀떡")])
    assert shared.search("바람떡", 100, "g") is None


def test_diet_log_keeps_the_model_estimate_for_foods_the_csv_does_not_name(make_engine, monkeypatch):
    from engines.quicklog import diet_parser as dp

    engine = make_engine([_row("김치찌개", kcal=60, protein=4, carb=5, fat=2.5), _row("케이크 쇼콜라 케이크", "케이크")])
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
    estimate = {"amount": 100, "unit": "g", "protein_g": 1.0, "carbs_g": 20.0, "fat_g": 1.0}
    known, unknown = dp._enrich_macros(dp.ParsedDietLog(items=[
        dp.DietParseItem(food_name="김치찌개", **estimate), dp.DietParseItem(food_name="쇼콜라", **estimate)])).items

    assert (known.source, known.protein_g, known.kcal) == ("db", 4.0, 60.0)
    assert (unknown.source, unknown.protein_g, unknown.carbs_g, unknown.fat_g) == (None, 1.0, 20.0, 1.0)


@pytest.mark.parametrize("unit", ["g", "ml"])
def test_conflicting_recipe_densities_are_not_interchangeable(make_engine, unit):
    engine = make_engine([
        _row("검은콩수프", kcal=80, fat=2, protein=7, carb=8, basis="g"),
        _row("검은콩수프", kcal=75, fat=6, protein=2, carb=3, basis="ml"),
    ])
    assert engine.search("검은콩수프", 140, unit) is None


def test_an_alias_in_different_units_cannot_overwrite_measured_macros(monkeypatch):
    from engines.quicklog import diet_parser as dp

    hit = dict(matched_name="커피 바닐라라떼 아이스 L", basis_unit="ml", protein_g=2,
               carbs_g=7, fat_g=1, kcal=45)
    monkeypatch.setattr(dp, "get_food_engine", lambda: SimpleNamespace(available=True, search=lambda *_args: hit))
    monkeypatch.setattr(dp, "product_nutrition", lambda *_: None)
    monkeypatch.setattr(dp, "category_nutrition", lambda *_: None)
    item = dp.DietParseItem(food_name="바닐라라떼", amount=130, unit="g", protein_g=3, carbs_g=10, fat_g=2, kcal=70)
    result = dp._enrich_macros_by_name(dp.ParsedDietLog(items=[item])).items[0]
    assert (result.source, result.protein_g, result.kcal) == (None, 3, 70)
    matched = dp._enrich_macros_by_name(dp.ParsedDietLog(items=[item.model_copy(update={"unit": "ml"})])).items[0]
    assert (matched.source, matched.protein_g, matched.kcal) == ("db", 2, 45)
