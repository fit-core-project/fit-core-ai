"""A food logged with a cooking state is that food in that state, however the state is written.

Synthetic rows (invented foods in the naming pattern of the MFDS table) pin the rules one by one. The last
section measures the same rules over every ingredient of the shipped catalog; it derives its queries and
expected rows from the table itself.
"""
from __future__ import annotations

import csv
import re
from types import SimpleNamespace

import pytest

from engines.food import food_engine as fe
from engines.food import food_reranker as fr

RAW = "원재료성 식품"
DISH = "음식"
SEAFOOD = "어패류 및 기타 수산물"
_COLUMNS = ["food_id", "name", "rep_name", "data_type", "major_category", "basis_value", "basis_unit",
            "kcal", "protein_g", "carb_g", "fat_g", "embed_text"]


def _row(name, rep="", category="", *, kcal=100.0, protein=5.0, carb=10.0, fat=3.0, basis="g", data_type=DISH):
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
                writer.writerow({"food_id": f"S{number:03d}", **row})
        _clear_caches()
        return fe.FoodSearchEngine()

    yield build
    _clear_caches()


def _name(hit):
    return hit and hit["matched_name"]


_FOODS = [
    _raw("꿩알 생것", "꿩알", "난류", kcal=146, protein=12.8, carb=1.7, fat=9),
    _raw("꿩알 삶은것", "꿩알", "난류", kcal=155, protein=12.5, carb=1.7, fat=10.1),
    _raw("꿩알 난백 삶은것", "꿩알", "난류", kcal=50, protein=11.4, carb=0, fat=0.1),
    _raw("꿩고기 구운것", "꿩고기", "육류", kcal=247, protein=27.8, carb=2.8, fat=12.6),
    _raw("꿩고기 가슴(껍질 제거) 구운것(팬)", "꿩고기", "육류", kcal=164, protein=35.5, carb=0, fat=1.5),
    _raw("꿩고기 가슴(껍질 제거) 생것", "꿩고기", "육류", kcal=106, protein=23, carb=0, fat=1),
    _raw("돌감자 수미 생것", "돌감자", "감자 및 전분류", kcal=70, protein=1.9, carb=16, fat=0),
    _raw("돌감자 수미 구운것", "돌감자", "감자 및 전분류", kcal=85, protein=2.3, carb=19.4, fat=0.1),
    _raw("돌감자 자색 구운것", "돌감자", "감자 및 전분류", kcal=90, protein=2.4, carb=20.5, fat=0.1),
    _raw("둥근버섯(왕버섯) 생것", "둥근버섯(왕버섯)", "버섯류", kcal=22, protein=2.7, carb=7.4, fat=0.4),
    _raw("둥근버섯(왕버섯) 말린것", "둥근버섯(왕버섯)", "버섯류", kcal=180, protein=21, carb=63, fat=2.5),
    _raw("산귤 풋귤+노지 생것", "산귤", "과일류", kcal=20, protein=0.5, carb=5, fat=0.1),
    _raw("산귤 완숙 생것", "산귤", "과일류", kcal=60, protein=0.8, carb=15, fat=0.1),
    _raw("생강 생것", "생강", kcal=40, protein=1, carb=9, fat=0.2),
    _raw("생강 말린것", "생강", kcal=330, protein=8, carb=74, fat=4),
    _raw("둥근콩 말린것", "둥근콩", "두류", kcal=370, protein=20, carb=62, fat=6),
    _raw("둥근콩 말린것을 삶은 것", "둥근콩", "두류", kcal=160, protein=9, carb=27, fat=2.6),
    _raw("문어류 주꾸미 육 생것 대표 평균", "문어류", SEAFOOD, kcal=52, protein=11, carb=0.5, fat=0.5),
    _raw("은어류 은어 육 구운것 대표 평균", "은어류", SEAFOOD, kcal=190, protein=30, carb=0.2, fat=7),
    _raw("은어류 강은어 육 구운것 대표 평균", "은어류", SEAFOOD, kcal=260, protein=25, carb=0.2, fat=17),
]


# ---------- the same food and state, written differently ----------

@pytest.mark.parametrize("spoken, expected", [
    ("꿩알(삶은것)", "꿩알 삶은것"),
    ("꿩알 (삶은 것)", "꿩알 삶은것"),
    ("꿩알(삶은)", "꿩알 삶은것"),
    ("꿩알(삶은것, 100g)", "꿩알 삶은것"),
    ("삶은 꿩알(삶은것)", "꿩알 삶은것"),  # said twice
    ("꿩알 삶은거", "꿩알 삶은것"),  # 거 is the spoken 것
    ("꿩알 삶은 거", "꿩알 삶은것"),
    ("둥근버섯(건)", "둥근버섯(왕버섯) 말린것"),
    ("건조 둥근버섯", "둥근버섯(왕버섯) 말린것"),
    ("왕버섯(말린 것)", "둥근버섯(왕버섯) 말린것"),
    ("둥근콩(건)", "둥근콩 말린것"),
    ("생강(말린것)", "생강 말린것"),  # 생강 is a food, not a raw 강
    ("돌감자 수미(구운것)", "돌감자 수미 구운것"),
    ("은어(구운것)", "은어류 은어 육 구운것 대표 평균"),
    ("생 쭈꾸미", "문어류 주꾸미 육 생것 대표 평균"),  # the bare 쭈꾸미 is already found
    ("쭈꾸미(생것)", "문어류 주꾸미 육 생것 대표 평균"),
])
def test_a_state_is_understood_however_it_is_written(make_engine, spoken, expected):
    assert _name(make_engine(_FOODS).search(spoken, 100, "g")) == expected


# ---------- words in parentheses are part of the name ----------

@pytest.mark.parametrize("spoken, expected", [
    ("삶은 꿩알(난백)", "꿩알 난백 삶은것"),  # a part: 0.1 g of fat, not 10.1
    ("꿩알(난백, 삶은것)", "꿩알 난백 삶은것"),
    ("구운 꿩고기(가슴)", "꿩고기 가슴(껍질 제거) 구운것(팬)"),  # a cut
    ("구운 가슴(꿩고기)", "꿩고기 가슴(껍질 제거) 구운것(팬)"),
    ("구운 꿩고기 가슴(껍질 제거)", "꿩고기 가슴(껍질 제거) 구운것(팬)"),
    ("구운 돌감자(자색)", "돌감자 자색 구운것"),  # a variety
    ("구운 돌감자(자색, 오븐)", "돌감자 자색 구운것"),
    ("생 산귤(완숙)", "산귤 완숙 생것"),  # ripeness, where the table measured it
    ("생 산귤(노지)", "산귤 풋귤+노지 생것"),
    ("구운 은어(강은어)", "은어류 강은어 육 구운것 대표 평균"),  # a kind of it with a name of its own
    ("말린 둥근버섯(왕버섯)", "둥근버섯(왕버섯) 말린것"),  # its other name
    ("말린 왕버섯(둥근버섯)", "둥근버섯(왕버섯) 말린것"),
])
def test_a_qualifier_in_parentheses_selects_its_own_row(make_engine, spoken, expected):
    assert _name(make_engine(_FOODS).search(spoken, 100, "g")) == expected


@pytest.mark.parametrize("spoken", [
    "삶은 꿩알(난황)",  # another part, not measured
    "꿩알(노른자, 삶은것)",
    "구운 꿩고기(날개)",  # another cut
    "구운 꿩고기 가슴(껍질 포함)",
    "구운 꿩고기(오리고기)",  # another species
    "구운 은어(바다은어)",
    "생 문어(주꾸미)",
    "구운 돌감자(버터)",  # a recipe
    "구운 꿩고기(양념)",
    "구운 꿩고기(매운맛)",  # a flavour
    "구운 꿩고기(산골농장)",  # a brand
    "말린 둥근버섯(튀김)",
])
def test_a_qualifier_the_table_did_not_measure_is_not_ignored(make_engine, spoken):
    engine = make_engine(_FOODS)
    assert _name(engine.search(spoken, 100, "g")) is None
    assert fe.category_nutrition(spoken, 100, "g") is None


@pytest.mark.parametrize("spoken", ["삶은 꿩알(구운것)", "꿩알(삶은것)(생것)", "꿩알 삶은것(생)", "생둥근버섯(말린것)"])
def test_two_different_states_are_not_one_measured_food(make_engine, spoken):
    assert _name(make_engine(_FOODS).search(spoken, 100, "g")) is None


@pytest.mark.parametrize("spoken, expected", [
    ("삶은 꿩알(2개)", "꿩알 삶은것"),
    ("삶은 꿩알(반숙)", "꿩알 삶은것"),
    ("구운 은어(국내산)", "은어류 은어 육 구운것 대표 평균"),
    ("구운 꿩고기(오븐)", "꿩고기 구운것"),
])
def test_amount_origin_and_heat_source_do_not_change_the_food(make_engine, spoken, expected):
    assert _name(make_engine(_FOODS).search(spoken, 100, "g")) == expected


@pytest.mark.parametrize("spoken", ["튀긴 돌감자", "돌감자(튀긴것)", "찐 꿩알", "꿩알(찐 것)", "구운 둥근콩", "생 은어"])
def test_an_unmeasured_state_is_refused_however_it_is_written(make_engine, spoken):
    assert _name(make_engine(_FOODS).search(spoken, 100, "g")) is None


@pytest.mark.parametrize("unit", ["g", "ml"])
@pytest.mark.parametrize("spoken", ["둥근면 삶은것", "삶은 둥근면", "둥근면(삶은 것)", "둥근면 삶은거"])
def test_conflicting_units_stay_refused_in_every_form(make_engine, spoken, unit):
    engine = make_engine([
        _raw("둥근면 삶은것", "둥근면", "곡류", kcal=130, protein=4, carb=27, fat=0.5, basis="g"),
        _raw("둥근면 삶은것", "둥근면", "곡류", kcal=80, protein=8, carb=8, fat=1.8, basis="ml")])
    assert engine.search(spoken, 100, unit) is None


def test_a_refused_qualifier_leaves_the_model_estimate(make_engine, monkeypatch):
    from engines.quicklog import diet_parser as dp

    engine = make_engine(_FOODS)
    monkeypatch.setattr(dp, "get_food_engine", lambda: engine)
    monkeypatch.setattr(dp, "product_nutrition", lambda *_args, **_kwargs: None)

    def log(name):
        item = dp.DietParseItem(food_name=name, amount=100, unit="g", protein_g=16.0, carbs_g=1.0, fat_g=30.0)
        done = dp._enrich_macros(dp.ParsedDietLog(items=[item])).items[0]
        return done.source, done.protein_g, done.carbs_g, done.fat_g

    assert log("삶은 꿩알(난황)") == (None, 16.0, 1.0, 30.0)
    assert log("삶은 꿩알(난백)") == ("db", 11.4, 0.0, 0.1)


# ---------- with a vector index: a near neighbour in another state ----------

def _nearest(engine, *names):
    """Give the engine a vector index that returns these rows, the closest one first."""
    found = [(engine._canonical_index.lookup_name(name).to_document(), 0.05 + rank / 100)
             for rank, name in enumerate(names)]
    engine._vector_store = SimpleNamespace(similarity_search_with_score=lambda *_args, **_kwargs: found)
    return engine


_RAW_MUSHROOM, _DRIED_MUSHROOM = "둥근버섯(왕버섯) 생것", "둥근버섯(왕버섯) 말린것"


@pytest.mark.parametrize("spoken", ["건둥근버섯", "말린둥근버섯", "말린 둥근버섯", "둥근버섯(건)", "둥근버섯 말린거"])
@pytest.mark.parametrize("neighbours", [
    (_RAW_MUSHROOM, _DRIED_MUSHROOM),
    (_RAW_MUSHROOM,),  # the dried row was not retrieved, but the CSV names it
])
def test_the_nearest_vector_does_not_replace_the_stated_state(make_engine, spoken, neighbours):
    hit = _nearest(make_engine(_FOODS), *neighbours).search(spoken, 100, "g")
    assert (hit["matched_name"], hit["kcal"]) == (_DRIED_MUSHROOM, 180.0)


@pytest.mark.parametrize("spoken, neighbours", [
    ("튀긴 돌감자", ("돌감자 수미 생것", "돌감자 수미 구운것")),
    ("찐꿩알", ("꿩알 생것", "꿩알 삶은것")),
    ("구운 둥근콩", ("둥근콩 말린것",)),  # neither dried nor boiled
])
def test_a_state_no_row_measured_is_refused_with_a_vector_index_too(make_engine, spoken, neighbours):
    assert _name(_nearest(make_engine(_FOODS), *neighbours).search(spoken, 100, "g")) is None


@pytest.mark.parametrize("spoken, neighbours, expected", [
    ("삶은 둥근콩", ("둥근콩 말린것",), "둥근콩 말린것을 삶은 것"),  # its cooked sibling is boiled
    ("구운 돌감자", ("돌감자 자색 구운것", "돌감자 수미 구운것"), "돌감자 자색 구운것"),  # already in that state
    ("둥근버섯", (_RAW_MUSHROOM, _DRIED_MUSHROOM), _RAW_MUSHROOM),  # no state named
    ("생강", ("생강 생것", "생강 말린것"), "생강 생것"),
    ("생선구이", ("은어류 은어 육 구운것 대표 평균",), "은어류 은어 육 구운것 대표 평균"),  # 생선: fish, not a raw 선구이
    ("튀긴 돌감자", ("돌감자 튀김", "돌감자 수미 생것"), "돌감자 튀김"),  # a dish row has no state to contradict
    ("말린 둥근버섯볶음", ("둥근버섯(왕버섯) 볶은것",), "둥근버섯(왕버섯) 볶은것"),  # a dish made of the dried one
])
def test_vector_hits_that_fit_the_stated_state_are_kept(make_engine, spoken, neighbours, expected):
    engine = make_engine([*_FOODS, _row("돌감자 튀김", "돌감자튀김", kcal=300),
                          _raw("둥근버섯(왕버섯) 볶은것", "둥근버섯(왕버섯)", "버섯류", kcal=60)])
    assert _name(_nearest(engine, *neighbours).search(spoken, 100, "g")) == expected


# ---------- the shipped catalog ----------

_STATE_WORDS = ("생", "삶은", "찐", "구운", "데친", "말린", "볶은", "튀긴")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """(engine, raw-ingredient rows) over the real CSV, without a vector index."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AI_EMBEDDING_DEVICE", "cpu")
        patch.setattr(fe, "FOOD_DB_DIR", tmp_path_factory.mktemp("catalog") / "missing_index")
        _clear_caches()
        with fe.FOOD_CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["data_type"] == RAW]
        yield fe.FoodSearchEngine(), rows
    _clear_caches()


@pytest.fixture(scope="module")
def answered(catalog):
    """{(food, state): row name} for every "<state> <food>" of the catalog that a raw row answers."""
    engine, rows = catalog
    raw_names = {row["name"] for row in rows}
    foods = {row["rep_name"].split("(")[0].strip() for row in rows} | {
        row["name"].split()[1].split("(")[0] for row in rows
        if row["major_category"] == SEAFOOD and len(row["name"].split()) > 3 and row["name"].split()[0].endswith("류")}
    hits = {(food, state): _name(engine.search(f"{state} {food}", 100, "g"))
            for food in sorted(foods) for state in _STATE_WORDS}
    return {asked: name for asked, name in hits.items() if name in raw_names}


@pytest.mark.parametrize("form", ["{food}({state}것)", "{food} ({state} 것)", "{food}({state})", "{food} {state}거"])
def test_catalog_state_is_found_in_every_written_form(catalog, answered, form):
    engine, _ = catalog
    missed = []
    for (food, state), name in answered.items():
        spoken = form.format(food=food, state=state)
        if _name(engine.search(spoken, 100, "g")) != name:
            missed.append(spoken)
    assert not missed, f"{len(missed)} of {len(answered)} missed: " + " | ".join(missed[:15])


@pytest.mark.parametrize("note", ["양념", "치즈맛", "튀김옷", "무침"])
def test_catalog_recipe_or_flavour_is_never_the_plain_food(catalog, answered, note):
    engine, _ = catalog
    # a few rows were measured in batter: 새우 튀긴것(튀김옷, 수분많은 반죽)
    wrong = [f"{state} {food}({note}) -> {hit}" for food, state in answered
             if (hit := _name(engine.search(f"{state} {food}({note})", 100, "g"))) is not None
             and note not in re.split(r"[\s(),]+", hit)]
    assert not wrong, f"{len(wrong)} of {len(answered)}: " + " | ".join(wrong[:15])


def test_catalog_variety_or_part_in_parentheses_is_never_another_one(catalog):
    engine, rows = catalog
    wrong, found, asked = [], 0, set()
    for row in rows:
        match = re.fullmatch(rf"([^\s()]+) ([^\s()]+) ({'|'.join(_STATE_WORDS)})것", row["name"])
        if match and row["rep_name"] == match[1]:
            asked.add(match.groups())
    for food, kind, state in sorted(asked):
        hit = _name(engine.search(f"{state} {food}({kind})", 100, "g"))
        found += hit is not None
        if hit is not None and not set(kind.split("+")) <= set(re.split(r"[\s()+]+", hit)):
            wrong.append(f"{state} {food}({kind}) -> {hit}")
    assert not wrong, f"{len(wrong)} wrong, {found} found of {len(asked)}: " + " | ".join(wrong[:15])
    assert found > 0.9 * len(asked), f"{found} of {len(asked)}"


def test_catalog_vector_neighbour_never_changes_the_stated_state(catalog, monkeypatch):
    engine, rows = catalog
    by_food = {}
    for row in rows:
        match = re.fullmatch(rf"([^\s()]+)(?: [^\s()]+)? ({'|'.join(_STATE_WORDS)})것", row["name"])
        if match and row["rep_name"] == match[1]:
            by_food.setdefault(match[1], {}).setdefault(match[2], row["name"])
    wrong, asked, measured_in_state, found = [], 0, 0, 0
    for food, measured in sorted(by_food.items()):
        for state in _STATE_WORDS:
            # the worst retrieval: every other state is nearer than the stated one
            others = [name for other, name in measured.items() if other != state]
            if not others:
                continue
            asked += 1
            measured_in_state += state in measured
            nearest = [(engine._canonical_index.lookup_name(name).to_document(), 0.1 + rank / 100)
                       for rank, name in enumerate(others + [measured[s] for s in measured if s == state])]
            with monkeypatch.context() as patch:
                patch.setattr(engine, "_vector_store", SimpleNamespace(
                    similarity_search_with_score=lambda *_args, nearest=nearest, **_kwargs: nearest))
                hit = _name(engine.search(f"{state}{food}", 100, "g"))
            found += hit is not None and state in measured
            if hit in others:
                wrong.append(f"{state}{food} -> {hit}")
    assert not wrong, f"{len(wrong)} of {asked}: " + " | ".join(wrong[:15])
    assert asked > 2000 and found > 0.95 * measured_in_state, (asked, found, measured_in_state)


def test_catalog_dried_is_also_written_geonjo(catalog, answered):
    engine, _ = catalog
    dried = {food: name for (food, state), name in answered.items() if state == "말린"}
    missed = [food for food, name in dried.items()
              for spoken in (f"건조 {food}", f"{food}(건조)") if _name(engine.search(spoken, 100, "g")) != name]
    assert len(dried) > 100 and not missed, f"{len(missed)} of {len(dried)}: " + " | ".join(missed[:15])


@pytest.mark.parametrize("spoken, name", [
    ("삶은 메추리알(난백)", "메추리알 난백 삶은것"),
    ("삶은 계란(난황)", "달걀 난황 삶은것"),
    ("계란(삶은 것)", "달걀 삶은것"),
    ("닭가슴살(삶은것)", "닭고기 가슴(껍질 제거) 삶은것"),
    ("구운 닭고기(날개)", "닭고기 날개 구운것(오븐)"),
    ("구운 소고기(한우 등심)", "소고기 한우 등심 구운것(팬)"),
    ("구운 등심(돼지고기)", "돼지고기 등심 구운것(팬)"),  # 구운 등심 alone is pork or beef
    ("찐 고구마(밤고구마)", "고구마 분질(밤) 고구마 찐것"),
    ("구운 새송이버섯(큰느타리버섯)", "큰느타리버섯(새송이버섯) 구운것(팬)"),
    ("생 고추(청양)", "고추 청양고추 생것"),
])
def test_catalog_qualified_name_finds_its_own_row(catalog, spoken, name):
    engine, rows = catalog
    hit = engine.search(spoken, 100, "g")
    assert hit["matched_name"] == name
    (row,) = [row for row in rows if row["name"] == name]
    assert (hit["kcal"], hit["protein_g"], hit["fat_g"]) == tuple(float(row[k]) for k in ("kcal", "protein_g", "fat_g"))


@pytest.mark.parametrize("spoken", [
    "삶은 계란(흰자)",  # the table says 난백; the whole egg is not an answer
    "구운 닭고기(양념)", "구운 닭가슴살(훈제)", "구운 닭가슴살(껍질 포함)",
    "찐 고구마(줄기)", "데친 시금치(무침)", "구운 고등어(간장양념)", "말린 고사리(삶아서)",
    "반건조 오징어", "말린 오징어(반건조)",  # semi-dried
    "삶은 고구마(찐것)",
])
def test_catalog_neighbour_of_a_qualified_name_is_refused(catalog, spoken):
    assert _name(catalog[0].search(spoken, 100, "g")) is None
