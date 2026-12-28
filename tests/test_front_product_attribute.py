"""A product descriptor said before a multiword product name is the one the table writes after it.

무가당 하늘솔 콩바 is the row 하늘솔 콩바 무가당: the same whole words, one of them moved. It is neither the sibling
하늘솔 콩바 가당 nor any row with a word more or less. Where the other order may name another food (딸기 식빵 우유 is a
milk), binds a preparation or a negation to another word, or fits several rows, the caller's estimate stands.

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


def _row(name, rep="콩바", *, kcal=400.0, protein=8.0, carb=60.0, fat=14.0, basis="g", data_type=DISH, category=""):
    return {"name": name, "rep_name": rep, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _other_recipe(name, rep="콩바", **changes):
    return _row(name, rep, **{"kcal": 520, "protein": 30, "carb": 30, "fat": 31, **changes})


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
    """An engine over a synthetic CSV. `nearest` are the vector hits; without any it matches CSV names only."""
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
                writer.writerow({"food_id": f"F{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        if nearest:
            engine._vector_store = _index_of(engine, *nearest)
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


_SIBLING = _other_recipe("하늘솔 콩바 가당")
_ASKED = _row("하늘솔 콩바 무가당")


# ---------- the same words in another order are the same product ----------

@pytest.mark.parametrize("indexed", [True, False], ids=["vector", "csv"])
@pytest.mark.parametrize("spoken, name", [
    ("무가당 하늘솔 콩바", "하늘솔 콩바 무가당"),
    ("하늘솔 무가당 콩바", "하늘솔 콩바 무가당"),
    ("하늘솔 콩바 무가당", "무가당 하늘솔 콩바"),  # the table says it first
    ("고단백 하늘솔 콩바", "하늘솔 콩바 고단백"),
    ("검은콩 하늘솔 콩바", "콩바 하늘솔 검은콩"),  # the table starts with the category
    ("무가당 하늘솔 콩바", "콩바 하늘솔 콩바 무가당"),  # and may repeat it
    ("설탕 없는 하늘솔 콩바", "하늘솔 콩바 설탕 없는"),  # a descriptor of two words
    ("안 매운 하늘솔 콩바", "하늘솔 콩바 안 매운"),
    ("제로 하늘솔 콩바", "하늘솔 콩바 제로"),
    ("무가당 하늘솔 콩바", "하늘솔 콩바 무가당 (L)"),
    ("무가당 하늘솔 콩바 2개", "하늘솔 콩바 무가당"),
    ("LIGHT 하늘솔 콩바", "하늘솔 콩바 light"),
    ("소세지 하늘솔 콩바", "하늘솔 콩바 소시지"),  # a listed spelling
])
def test_a_moved_descriptor_finds_its_own_row(make_engine, spoken, name, indexed):
    # the index knows the sibling only: the right row must not depend on the retrieval
    engine = make_engine([_SIBLING, _row(name)], *([_SIBLING["name"]] if indexed else []))
    hit = engine.search(spoken, 50, "g")
    assert (_name(hit), hit and hit["protein_g"], hit and hit["kcal"]) == (name, 4.0, 200.0)


def test_a_closer_sibling_does_not_win_when_both_were_retrieved(make_engine):
    engine = make_engine([_SIBLING, _ASKED], _SIBLING["name"], _ASKED["name"])
    assert _name(engine.search("무가당 하늘솔 콩바", 100, "g")) == _ASKED["name"]
    assert _name(engine.search("가당 하늘솔 콩바", 100, "g")) == _SIBLING["name"]


def test_a_category_the_user_leaves_out_is_not_needed(make_engine):
    engine = make_engine([_other_recipe("커피 하늘솔 라떼 가당", "커피"), _row("커피 하늘솔 라떼 무가당", "커피")])
    assert _name(engine.search("하늘솔 라떼 무가당", 100, "ml")) == "커피 하늘솔 라떼 무가당"  # as before
    assert _name(engine.search("무가당 하늘솔 라떼", 100, "ml")) == "커피 하늘솔 라떼 무가당"


# ---------- units ----------

@pytest.mark.parametrize("indexed", [True, False], ids=["vector", "csv"])
@pytest.mark.parametrize("unit", ["g", "ml"])
def test_a_sibling_in_the_logged_unit_is_still_a_sibling(make_engine, unit, indexed):
    other = "ml" if unit == "g" else "g"
    engine = make_engine([{**_SIBLING, "basis_unit": unit}, {**_ASKED, "basis_unit": other}],
                         *([_SIBLING["name"]] if indexed else []))
    hit = engine.search("무가당 하늘솔 콩바", 50, unit)
    assert (_name(hit), hit and hit["protein_g"]) == (_ASKED["name"], 4.0)


@pytest.mark.parametrize("indexed", [True, False], ids=["vector", "csv"])
@pytest.mark.parametrize("unit", ["g", "ml"])
def test_the_row_of_the_logged_unit_answers_unless_the_two_are_different_recipes(make_engine, unit, indexed):
    nearest = [_SIBLING["name"]] if indexed else []
    alike = [_SIBLING, _ASKED, _row(_ASKED["name"], kcal=404, protein=8.2, basis="ml")]
    hit = make_engine(alike, *nearest).search("무가당 하늘솔 콩바", 100, unit)
    assert (_name(hit), hit and hit["basis_unit"]) == (_ASKED["name"], unit)
    unlike = [_SIBLING, _ASKED, _other_recipe(_ASKED["name"], basis="ml")]
    assert make_engine(unlike, *nearest).search("무가당 하늘솔 콩바", 100, unit) is None


# ---------- the wrong sibling, when the product is missing ----------

@pytest.mark.parametrize("spoken, sibling", [
    ("무가당 하늘솔 콩바", "하늘솔 콩바 가당"),  # one is written inside the other
    ("가당 하늘솔 콩바", "하늘솔 콩바 무가당"),
    ("하늘솔 콩바 무가당", "하늘솔 콩바 가당"),
    ("하늘솔 무가당 콩바", "하늘솔 가당 콩바"),
    ("저단백 하늘솔 콩바", "하늘솔 콩바 고단백"),
    ("검은콩 하늘솔 콩바", "하늘솔 콩바 아몬드"),
    ("검은콩 하늘솔 콩바", "콩바 하늘솔 아몬드"),
    ("무가당 하늘솔 콩바 2개", "하늘솔 콩바 가당"),
    ("설탕 없는 하늘솔 콩바", "하늘솔 콩바 설탕"),  # what one has, the other denies
    ("설탕 하늘솔 콩바", "하늘솔 콩바 설탕 없는"),
    ("제로 슈거 하늘솔 콩바", "하늘솔 콩바 슈거"),
    ("안 매운 하늘솔 콩바", "하늘솔 콩바 매운"),
])
@pytest.mark.parametrize("basis, amount, unit", [("g", 50, "g"), ("ml", 50, "ml"), ("g", 1, "개"), ("g", None, None)])
def test_a_sibling_does_not_answer_for_a_missing_product(make_engine, spoken, sibling, basis, amount, unit):
    engine = make_engine([_other_recipe(sibling, basis=basis)], sibling)
    assert _name(engine.search(spoken, amount, unit)) is None


def test_the_row_that_names_no_descriptor_may_answer(make_engine):
    engine = make_engine([_SIBLING, _row("하늘솔 콩바"), _row("하늘솔 콩바 아몬드")],
                         _SIBLING["name"], "하늘솔 콩바 아몬드", "하늘솔 콩바")
    assert _name(engine.search("무가당 하늘솔 콩바", 100, "g")) == "하늘솔 콩바"


def test_the_log_keeps_the_whole_estimate_or_takes_the_whole_row(make_engine, monkeypatch):
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)

    def log(engine):
        monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
        item = dp.DietParseItem(food_name="무가당 하늘솔 콩바", amount=50, unit="g",
                                protein_g=5.0, carbs_g=20.0, fat_g=3.0)
        done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
        return done.source, done.protein_g, done.carbs_g, done.fat_g

    assert log(make_engine([_SIBLING], _SIBLING["name"])) == (None, 5.0, 20.0, 3.0)
    assert log(make_engine([_SIBLING, _ASKED], _SIBLING["name"])) == ("db", 4.0, 30.0, 7.0)


# ---------- ambiguous rows ----------

@pytest.mark.parametrize("indexed", [True, False], ids=["vector", "csv"])
@pytest.mark.parametrize("rows", [
    [_row("하늘솔 콩바 무가당"), _other_recipe("하늘솔 콩바 무가당")],  # one name, two recipes
    [_row("하늘솔 콩바 무가당"), _other_recipe("하늘솔 무가당 콩바")],  # two names of the same words
    [_row("콩바 하늘솔 무가당", "콩바"), _other_recipe("콩바 하늘솔 무가당", "하늘솔")],  # two categories
], ids=["recipes", "names", "categories"])
def test_words_that_fit_several_products_decide_nothing(make_engine, rows, indexed):
    engine = make_engine(rows, *(dict.fromkeys(row["name"] for row in rows) if indexed else []))
    assert _name(engine.search("무가당 하늘솔 콩바", 100, "g")) is None


def test_one_row_has_one_vote_among_conflicting_ones(make_engine):
    """커피 하늘솔 커피 무가당 is the same words with and without its category."""
    rows = [_row("커피 하늘솔 커피 무가당", "커피"), _other_recipe("커피 하늘솔 커피 무가당", "커피")]
    assert make_engine(rows).search("무가당 하늘솔 커피", 100, "g") is None
    assert make_engine(rows[::-1]).search("무가당 하늘솔 커피", 100, "g") is None
    assert _name(make_engine(rows[:1]).search("무가당 하늘솔 커피", 100, "g")) == rows[0]["name"]


def test_the_order_the_user_said_wins_over_the_other_one(make_engine):
    engine = make_engine([_other_recipe("하늘솔 무가당 콩바"), _ASKED], "하늘솔 무가당 콩바", _ASKED["name"])
    assert _name(engine.search("하늘솔 콩바 무가당", 100, "g")) == _ASKED["name"]
    assert _name(engine.search("하늘솔 무가당 콩바", 100, "g")) == "하늘솔 무가당 콩바"


def test_a_row_without_all_macros_is_not_logged_over_the_estimate(make_engine):
    rows = [_SIBLING, {**_ASKED, "carb_g": ""}]
    for nearest in ([], [_SIBLING["name"]]):
        assert make_engine(rows, *nearest).search("무가당 하늘솔 콩바", 100, "g") is None


def test_the_median_of_other_dishes_does_not_settle_conflicting_rows(make_engine):
    others = [_row(f"{word} 콩바") for word in ("바다", "나무", "구름", "노을", "이슬", "파도")]
    make_engine([*others, _ASKED])
    assert fe.category_nutrition("고소한 별빛 콩바", 100, "g") is not None  # a name the table does not have
    make_engine([*others, _ASKED, _other_recipe(_ASKED["name"])])
    assert fe.category_nutrition("무가당 하늘솔 콩바", 100, "g") is None


# ---------- words that do not make the same product ----------

@pytest.mark.parametrize("spoken, name, rep", [
    ("무가당 하늘솔 콩바", "하늘솔 콩바 가당", "콩바"),
    ("무가당 하늘솔 콩바", "하늘솔 콩바무가당", "콩바"),  # whole words only
    ("무가당 하늘솔 콩바", "하늘솔 콩바 무가당 아몬드", "콩바"),  # a word more
    ("무가당 하늘솔 콩바 아몬드", "하늘솔 콩바 무가당", "콩바"),  # a word less
    ("무가당 하늘솔 콩바", "하늘솔 콩바 무가당(아몬드)", "콩바"),  # the row is a product the user did not name
    ("무가당 하늘솔 콩바(검은콩)", "하늘솔 콩바 무가당", "콩바"),
    ("무가당 하늘솔 콩바(ICED)", "하늘솔 콩바 무가당(HOT)", "콩바"),
    ("핫 하늘솔 콩바 무가당", "하늘솔 콩바 무가당 아이스", "콩바"),
    ("딸기 식빵 우유", "우유 딸기 식빵", "식빵"),  # a milk, not a bread
    ("식빵 딸기 우유", "우유 딸기 식빵", "우유"),  # a bread by the order of the table, a milk by that of speech
    ("하늘솔 콩바 제로 카페인", "하늘솔 카페인 콩바 제로", "콩바"),  # what there is none of
    ("제로 카페인 하늘솔 콩바", "카페인 하늘솔 콩바 제로", "콩바"),
    ("치즈 없는 하늘솔 햄", "치즈 하늘솔 햄 없는", "햄"),
    ("치즈 없는 하늘솔 햄 콩바", "하늘솔 치즈 콩바 햄 없는", "콩바"),
    ("햄 추가 하늘솔 치즈", "햄 하늘솔 치즈 추가", "치즈"),
    ("안 매운 하늘솔 콩바 달콤한", "매운 하늘솔 콩바 안 달콤한", "콩바"),
    ("구운 치즈 하늘솔 콩바", "치즈 하늘솔 구운 콩바", "콩바"),  # what was prepared
    ("하늘솔 구운 콩바", "하늘솔 튀긴 콩바", "콩바"),
    ("설탕 10% 하늘솔 카카오 70%", "설탕 70% 하늘솔 카카오 10%", "카카오"),
])
def test_other_words_or_another_meaning_are_not_matched(make_engine, spoken, name, rep):
    assert _name(make_engine([_row(name, rep)]).search(spoken, 100, "g")) is None


def test_an_ingredient_is_not_matched_by_moved_words(make_engine):
    engine = make_engine([_row("돌감자 하늘솔 왕알 구운것", "돌감자", data_type=RAW, category="감자 및 전분류"),
                          _row("돌감자 하늘솔 왕알 생것", "돌감자", data_type=RAW, category="감자 및 전분류")])
    assert _name(engine.search("왕알 돌감자 하늘솔", 100, "g")) is None


# ---------- what stays as it was ----------

@pytest.mark.parametrize("spoken, name", [
    ("하늘솔 콩바", "하늘솔 콩바 가당"),  # no descriptor was said
    ("하늘솔 콩바 가당", "하늘솔 콩바 가당"),
    ("하늘솔 콩바 L", "하늘솔 콩바 가당"),  # a size is no product
    ("구운 하늘솔 콩바", "하늘솔 콩바 가당"),
    ("수입산 하늘솔 콩바", "하늘솔 콩바 가당"),
    ("촉촉한 하늘솔 통밀콩바", "하늘솔 통밀 콩바"),  # another spacing
    ("쇠고기 하늘솔 콩바", "하늘솔 콩바 소고기"),  # spellings and names of one thing
    ("계란 하늘솔 콩바", "하늘솔 콩바 달걀"),
    ("무가당 하늘솔 콩바(아몬드)", "하늘솔 콩바 아몬드"),  # its word is told in the note
    ("촉촉한 콩바", "콩바 가당"),  # one word in common is no product name
])
def test_a_near_row_without_a_contradicting_descriptor_still_answers(make_engine, spoken, name):
    assert _name(make_engine([_row(name)], name).search(spoken, 100, "g")) == name


def test_a_search_reads_no_whole_table(make_engine):
    engine = make_engine([_SIBLING, _ASKED, *(_row(f"구름{i} 콩바 담백") for i in range(50))])
    assert engine.search("무가당 하늘솔 콩바", 100, "g")  # builds the lookup once

    class Unscanned(dict):
        def __iter__(self):
            raise AssertionError("a search went through every row")
        keys = values = items = __iter__

    lookup, index = engine._csv_lookup(), engine._canonical_index
    for owner in (lookup, index):
        for attribute, table in list(vars(owner).items()):
            if isinstance(table, dict):
                setattr(owner, attribute, Unscanned(table))
    assert _name(engine.search("무가당 하늘솔 콩바", 100, "g")) == _ASKED["name"]
    assert engine.search("담백 하늘솔 콩바", 100, "g") is None


# ---------- the shipped catalog ----------

@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, [(name, rep_name)] of the dishes of three or more words) over the real CSV."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            names = dict.fromkeys((row["name"], row["rep_name"]) for row in csv.DictReader(handle)
                                  if row["data_type"] == DISH and "(" not in row["name"])
        yield fe.FoodSearchEngine(), [(name, rep) for name, rep in names if len(set(name.split())) >= 3]
    _clear_caches()


def _bag(name, *without):
    """The words of a name, each once: a category may be repeated or, in front, left out."""
    words = re.split(r"[\s/,&·ㆍ+]+", re.sub(r"\([^()]*\)", " ", name).casefold())
    return {fe._spelling_key(word) for word in words if word}.difference(without)


def test_catalog_names_with_the_last_word_first_find_their_own_words_or_nothing(catalog):
    engine, names = catalog
    found, wrong = Counter(), []
    for name, rep in names:
        words = name.split()
        spoken = " ".join([words[-1], *words[:-1]])
        hit = engine.search(spoken, 100, "g")
        in_order = engine.search(name, 100, "g")  # None: blank macros or conflicting rows
        found["asked" if in_order else "unanswerable", hit is not None] += 1
        if hit is None or fe._name_key(hit["matched_name"]) == fe._name_key(spoken):
            continue  # the name of another row but for its spaces: 메추리알 돼지고기 장조림, 메추리알 돼지고기장조림
        if _bag(hit["matched_name"], *_bag(rep)) != _bag(spoken, *_bag(rep)):
            wrong.append(f"{spoken} -> {hit['matched_name']}")
    assert wrong == []
    assert found["asked", True] > 300, found


def test_catalog_row_with_another_descriptor_does_not_answer(catalog, monkeypatch):
    """The worst retrieval: the index returns only the row whose last word the user did not say."""
    engine, names = catalog
    asked, wrong = 0, []
    for name, rep in names[::13]:
        *shared, last = name.split()
        said = fe._telling_words(" ".join(shared))
        if len(set(said)) < 2 or last in rep or not fe._telling_words(last) or fe._tells(said, *fe._telling_words(last)[:1]):
            continue  # a size or state, the category again, or a word that is said anyway (스프, 수프)
        asked += 1
        monkeypatch.setattr(engine, "_vector_store", _index_of(engine, name))
        hit = _name(engine.search(f"별빛맛 {' '.join(shared)}", 100, "g"))
        if hit is not None and not _bag(hit, *_bag(rep)) <= _bag(" ".join(shared)):
            wrong.append(f"별빛맛 {' '.join(shared)} -> {hit}")
    assert wrong == []
    assert asked > 50


def test_catalog_names_in_their_own_order_are_not_changed(catalog, monkeypatch):
    engine, names = catalog

    def answers():
        return [_name(engine.search(name, 100, "g")) for name, _ in names[::11]]
    now = answers()
    monkeypatch.setattr(engine._csv_lookup(), "by_words", {})  # without the moved words
    assert now == answers()
