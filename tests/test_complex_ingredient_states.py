"""An ingredient row whose name cannot be taken apart still tells the state it was measured in.

"토란대 줄기 말린것을 데친것" was dried and then blanched, "오징어류 오징어 육 조미하여 구운것 대표 평균" was
seasoned and then grilled. Such a row answers for the state it ended in and for no other one. A row that names
no plain state (얼린것, 분말화한것, 훈제) says nothing the query could contradict and is judged as before.
Invented foods on synthetic rows, then every such row of the shipped catalog.
"""
from __future__ import annotations

import csv
import re
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr
from engines.quicklog import diet_parser as dp

RAW = "원재료성 식품"
DISH = "음식"
SEAFOOD = "어패류 및 기타 수산물"
SEAWEED = "해조류"
STATES = ("생", "삶은", "구운", "찐", "볶은", "튀긴", "말린", "데친")
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", category="", *, kcal=20.0, protein=1.0, carb=4.0, fat=0.1, basis="g", data_type=DISH):
    return {"name": name, "rep_name": rep or name, "data_type": data_type, "major_category": category,
            "basis_value": "100", "basis_unit": basis, "kcal": kcal, "protein_g": protein, "carb_g": carb,
            "fat_g": fat, "embed_text": name}


def _raw(name, rep, category="채소류", **values):
    return _row(name, rep, category, data_type=RAW, **values)


def _clear_caches():
    fe._dish_rows_by_rep.cache_clear()
    fe._dish_rows_by_suffix.cache_clear()
    fe._searchable_names.cache_clear()
    fr._food_name_vocab.cache_clear()


def _index_of(engine, *names):
    """A vector index that returns these rows for every query, the closest one first."""
    found = [(engine._canonical_index.lookup_name(name).to_document(), 0.05 + rank / 100)
             for rank, name in enumerate(names)]
    return SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    """An engine over a synthetic CSV and a vector index that returns `nearest` (default: the first row)."""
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
                writer.writerow({"food_id": f"X{number:03d}", **row})
        _clear_caches()
        engine = fe.FoodSearchEngine()
        engine._vector_store = _index_of(engine, *(nearest or [rows[0]["name"]]))
        return engine

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


# ---------- the only row found: it answers for the state it ended in ----------

_BLANCHED = _raw("돌토란 줄기 말린것을 데친것", "돌토란")
_COMPLEX = [  # (row, the food as it is spoken, the state the row ended in)
    (_BLANCHED, "돌토란", "데친"),
    (_raw("둥근나물 산나물 삶아서 말린것을 데친것", "둥근나물"), "둥근나물", "데친"),
    (_raw("둥근나물 삶아서 말린것", "둥근나물"), "둥근나물", "말린"),
    (_raw("둥근꽃 얼린것을 삶은것", "둥근꽃"), "둥근꽃", "삶은"),
    (_raw("왕밤 삶은것에 소금을 가한것", "왕밤", "견과 및 종실류"), "왕밤", "삶은"),  # salted, but still boiled
    (_raw("둥근콩 가루를 볶은것", "둥근콩", "두류"), "둥근콩", "볶은"),
    (_raw("은어류 은어 육 조미하여 구운것 대표 평균", "은어류", SEAFOOD), "은어", "구운"),
    (_raw("은어류 은어 육 조미한것을 구운것 대표 평균", "은어류", SEAFOOD), "은어", "구운"),
    (_raw("은어류 은어 육 반정도 말린것을 구운것 포항 3월", "은어류", SEAFOOD), "은어", "구운"),
    (_raw("은어류 은어 육 말린것을 볶은것 대표 평균", "은어류", SEAFOOD), "은어", "볶은"),
    (_raw("은어류 은어 육 조미하여 말린것(포) 대표 평균", "은어류", SEAFOOD), "은어", "말린"),
    (_raw("은어류 은어 양식,육 구운것 수입 평균", "은어류", SEAFOOD), "은어", "구운"),  # plain, but farmed
    (_raw("은어류 은어 양식,전체 튀긴것(튀김옷, 수분많은 반죽) 수입 평균", "은어류", SEAFOOD), "은어", "튀긴"),
    (_raw("물파래류 물파래 전체 생것 완도 평균", "물파래류", SEAWEED), "물파래", "생"),
    (_raw("물파래류 물파래 전체 말린것 대표 평균", "물파래류", SEAWEED), "물파래", "말린"),
]


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("row, food, ended_in", _COMPLEX, ids=[row["name"] for row, *_ in _COMPLEX])
def test_a_complex_row_answers_for_the_state_it_ended_in_only(make_engine, row, food, ended_in, state):
    engine = make_engine([row])
    expected = row["name"] if state == ended_in else None
    for spoken in (f"{state} {food}", f"{food}({state} 것)"):
        assert _name(engine.search(spoken, 100, "g")) == expected, spoken
    # the reranker, not the state, may refuse this form: "왕밤 삶은것" is cut out of the word 삶은것에
    assert state == ended_in or engine.search(f"{food} {state}것", 100, "g") is None


@pytest.mark.parametrize("spoken, row, food_fits", [
    ("건물파래", "물파래류 물파래 전체 생것 완도 평균", False),  # one syllable written onto the food
    ("생물파래", "물파래류 물파래 전체 말린것 대표 평균", False),
    ("건물파래", "물파래류 물파래 전체 말린것 대표 평균", True),
    ("생물파래", "물파래류 물파래 전체 생것 완도 평균", True),
    ("날물파래", "물파래류 날물파래 전체 말린것 대표 평균", True),  # the name of another food, not a raw 물파래
])
def test_a_state_written_onto_a_food_of_complex_rows_only(make_engine, spoken, row, food_fits):
    rows = [_raw(name, "물파래류", SEAWEED) for name in dict.fromkeys((row, "물파래류 물파래 전체 구운것 대표 평균"))]
    assert _name(make_engine(rows, row).search(spoken, 100, "g")) == (row if food_fits else None)


def test_the_last_state_of_the_query_counts(make_engine):
    raw = _raw("은어류 은어 양식,육 생것 대표 평균", "은어류", SEAFOOD)
    assert _name(make_engine([raw]).search("생 은어 구운것", 100, "g")) is None  # fresh fish, grilled


@pytest.mark.parametrize("state, expected", [("불린", True), ("말린", False), ("생", False), ("삶은", False)])
def test_a_soaked_row_is_not_the_dried_food_any_more(make_engine, state, expected):
    row = _raw("무오가리 뿌리 말린것을 불린것", "무오가리")  # 49 kcal per 100 g in the table, 282 while it was dry
    assert (_name(make_engine([row]).search(f"{state} 무오가리", 100, "g")) == row["name"]) is expected


# ---------- the right row is there, behind a closer one ----------

@pytest.mark.parametrize("spoken, closer, right", [
    ("마른 물파래", "물파래류 물파래 전체 생것 완도 평균", "물파래류 물파래 전체 말린것 대표 평균"),
    ("생 물파래", "물파래류 물파래 전체 말린것 대표 평균", "물파래류 물파래 전체 생것 완도 평균"),
    ("구운 은어", "은어류 은어 육 조미하여 말린것 대표 평균", "은어류 은어 육 조미하여 구운것 대표 평균"),
    ("말린 은어", "은어류 은어 육 조미하여 구운것 대표 평균", "은어류 은어 육 조미하여 말린것 대표 평균"),
    ("생 은어", "은어류 은어 육 조미하여 구운것 대표 평균", "은어류 은어 육 생것 대표 평균"),  # a plain row
])
@pytest.mark.parametrize("found", ["both", "closer only"])
def test_the_row_in_the_stated_state_is_used_instead(make_engine, spoken, closer, right, found):
    rows = [_raw(name, name.split()[0], SEAWEED if "파래" in name else SEAFOOD) for name in (closer, right)]
    engine = make_engine(rows, *((closer, right) if found == "both" else (closer,)))
    plain = right == "은어류 은어 육 생것 대표 평균"  # only a plain row is found by its name in the CSV
    assert _name(engine.search(spoken, 100, "g")) == (right if found == "both" or plain else None)


@pytest.mark.parametrize("unit", ["g", "ml"])
def test_conflicting_units_are_not_settled_by_a_complex_row(make_engine, unit):
    engine = make_engine([
        _BLANCHED,
        _raw("돌토란 구운것", "돌토란", kcal=130, protein=4, carb=27, fat=0.5, basis="g"),
        _raw("돌토란 구운것", "돌토란", kcal=60, protein=8, carb=5, fat=0.9, basis="ml")])
    assert engine.search("구운 돌토란", 100, unit) is None


# ---------- opposing cases: nothing to contradict ----------

@pytest.mark.parametrize("spoken", [
    "돌토란 줄기 말린것을 데친것",  # the exact name
    "돌토란 말린것을 데친것", "말린것을 데친 돌토란", "말린 것을 데친 돌토란", "말린 돌토란 데친것",
    "데친 말린 돌토란", "말린 데친 돌토란", "데친돌토란", "돌토란(데친것)",
    "돌토란", "돌토란 줄기",  # no state named
])
def test_a_query_that_names_the_row_or_no_state_keeps_it(make_engine, spoken):
    assert _name(make_engine([_BLANCHED]).search(spoken, 100, "g")) == _BLANCHED["name"]


@pytest.mark.parametrize("name, rep, category, spoken", [
    ("산딸 얼린것", "산딸", "과일류", "생 산딸"),  # frozen raw
    ("둥근버섯 분말화한것", "둥근버섯", "버섯류", "말린 둥근버섯"),  # ground from the dried one
    ("은어류 은어 전체 전자레인지로 가열한것 수입 평균", "은어류", SEAFOOD, "구운 은어"),
])
def test_a_row_that_names_no_plain_state_is_judged_as_before(make_engine, name, rep, category, spoken):
    assert _name(make_engine([_raw(name, rep, category)]).search(spoken, 100, "g")) == name


@pytest.mark.parametrize("dish, spoken", [
    ("은어 말린것을 볶은것", "구운 은어"),  # a prepared dish: its name is a recipe, not a measured state
    ("은어구이 양념하여 구운것", "말린 은어구이"),
])
def test_a_dish_keeps_its_recipe(make_engine, dish, spoken):
    assert _name(make_engine([_row(dish)]).search(spoken, 100, "g")) == dish


@pytest.mark.parametrize("spoken, sibling, expected", [
    ("삶은 둥근나물", True, "둥근나물 삶아서 말린것을 삶은것"),  # the dried row stands for its cooked sibling
    ("삶은 둥근나물", False, None),
    ("구운 둥근나물", True, None),
    ("말린 둥근나물", True, "둥근나물 삶아서 말린것"),
])
def test_a_dried_row_still_leads_to_its_cooked_sibling(make_engine, spoken, sibling, expected):
    rows = [_raw("둥근나물 삶아서 말린것", "둥근나물", kcal=270), _raw("둥근나물 삶아서 말린것을 삶은것", "둥근나물")]
    engine = make_engine(rows if sibling else rows[:1], rows[0]["name"])
    assert _name(engine.search(spoken, 100, "g")) == expected


@pytest.mark.parametrize("name, expected", [
    ("데친 돌토란", ("db", 2.0, 8.0, 0.2)),
    ("구운 돌토란", (None, 6.0, 18.0, 0.8)),
])
def test_the_log_keeps_its_estimate_over_a_row_in_another_state(make_engine, monkeypatch, name, expected):
    engine = make_engine([_BLANCHED])
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)
    item = dp.DietParseItem(food_name=name, amount=200, unit="g", protein_g=6.0, carbs_g=18.0, fat_g=0.8)
    done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
    assert (done.source, done.protein_g, done.carbs_g, done.fat_g) == expected


# ---------- the shipped catalog ----------

def _state_words(name):
    """[(state, particle)] of a row name, read word by word: 말린것을 데친것 -> (말린, 을), (데친, "")."""
    words = re.sub(r"\([^()]*\)", " ", name).replace(" 것", "것").split()
    split = [word.partition("것") for word in words]
    return [(state, particle) for state, thing, particle in split if thing and state in STATES]


def _ended_in(name):
    """What was done to "…것을" is over; "…것에 소금을 가한것" is still that."""
    return {state for state, particle in _state_words(name) if particle != "을"}


def _spoken_food(row):
    words = re.sub(r"\([^()]*\)", " ", row["name"]).split()
    return words[1] if words[0].endswith("류") and len(words) > 3 else words[0]


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, the raw-ingredient rows whose names the engine cannot take apart) over the real CSV."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["data_type"] == RAW]
        yield fe.FoodSearchEngine(), [row for row in rows if fe._parse_ingredient(row) is None]
    _clear_caches()


def _search_among(engine, monkeypatch, spoken, *names):
    monkeypatch.setattr(engine, "_vector_store", _index_of(engine, *names))
    return _name(engine.search(spoken, 100, "g"))


@pytest.mark.parametrize("spoken, found", [
    ("구운 토란대", "토란대 줄기 말린것을 데친것"),
    ("생 연어", "연어류 연어 양식,육 구운것 수입 평균"),
    ("생 연어", "연어류 연어 육 조미한것을 구운것 대표 평균"),
    ("찐 장어", "장어류 뱀장어 육 조미하여 구운것 대표 평균"),
    ("생 멸치", "멸치 전체 쪄서 말린것 대표 7월"),
    ("구운 새우", "새우류 새우 육 말린것을 볶은것 대표 평균"),
    ("말린 미역", "미역류 미역 전체 생것 완도 평균"),
    ("생 김", "김류 김 전체 말린것 여수 평균"),
    ("말린 무말랭이", "무말랭이 뿌리 말린것을 불린것"),
    ("생 땅콩", "땅콩 삶은것에 소금을 가한것"),
])
def test_catalog_natural_names_never_get_a_row_in_another_state(catalog, monkeypatch, spoken, found):
    hit = _search_among(catalog[0], monkeypatch, spoken, found)
    assert hit is None or spoken.split()[0] in _ended_in(hit), hit


@pytest.mark.parametrize("spoken", ["건미역", "마른미역", "마른 미역", "건조 미역", "미역(건)"])
def test_catalog_dried_seaweed_is_not_the_raw_one(catalog, monkeypatch, spoken):
    raw, dried = "미역류 미역 전체 생것 완도 평균", "미역류 미역 전체 말린것 완도 평균"
    assert _search_among(catalog[0], monkeypatch, spoken, raw) is None
    assert _search_among(catalog[0], monkeypatch, spoken, raw, dried) == dried


@pytest.mark.parametrize("spoken, found", [
    ("데친 토란대", "토란대 줄기 말린것을 데친것"),
    ("구운 연어", "연어류 연어 양식,육 구운것 수입 평균"),
    ("구운 장어", "장어류 뱀장어 육 조미하여 구운것 대표 평균"),
    ("말린 멸치", "멸치 전체 쪄서 말린것 대표 7월"),
    ("볶은 새우", "새우류 새우 육 말린것을 볶은것 대표 평균"),
    ("말린것을 볶은 새우", "새우류 새우 육 말린것을 볶은것 대표 평균"),
    ("말린 고사리", "고사리 삶아서 말린것"),
    ("마른 미역", "미역류 미역 전체 말린것 완도 평균"),
    ("삶은 땅콩", "땅콩 삶은것에 소금을 가한것"),
    ("말린 크랜베리", "크랜베리 말린것에 당류를 가한것"),
])
def test_catalog_natural_names_keep_the_row_in_their_state(catalog, monkeypatch, spoken, found):
    assert _search_among(catalog[0], monkeypatch, spoken, found) == found


def test_catalog_every_complex_row_answers_for_its_own_state_only(catalog, monkeypatch):
    """The worst retrieval: only that row was found. Its exact name and its own state must still reach it."""
    engine, rows = catalog
    telling = [row["name"] for row in rows if _state_words(row["name"])]
    food_of = {row["name"]: _spoken_food(row) for row in rows}
    wrong, lost, kept = [], [], 0
    for name in telling:
        if _search_among(engine, monkeypatch, name, name) != name:
            lost.append(name)
        for state in STATES:
            hit = _search_among(engine, monkeypatch, f"{state} {food_of[name]}", name)
            if state in _ended_in(name):
                kept += hit == name
                if hit != name:
                    lost.append(f"{state} {food_of[name]}: {name} -> {hit}")
            elif hit is not None and state not in _ended_in(hit):
                wrong.append(f"{state} {food_of[name]} -> {hit}")
    assert not wrong, f"{len(wrong)} of {len(telling)} rows x {len(STATES)}: " + " | ".join(wrong[:15])
    assert not lost, f"{len(lost)}: " + " | ".join(lost[:15])
    assert kept > 500
