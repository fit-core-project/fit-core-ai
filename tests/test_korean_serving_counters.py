"""Measured portions and Korean serving counters: the written amount survives, and no weight is borrowed from another food.

Every expected weight is one the tables already had, or arithmetic on what the user wrote. No LLM, no index, no network.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.food.food_units import portion_confidence, resolve_portion_grams, serving_grams, unit_to_grams
from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import (
    LLMDietItem, LLMDietLog, _deterministic_diet_parse, _normalize_number_words, _portion_grams)


def _logged(text):
    return [(item.food_name, item.amount, item.unit) for item in _deterministic_diet_parse(text).items]


def _grams(text):
    item, = _deterministic_diet_parse(text).items
    return _portion_grams(item.food_name, item.amount, item.unit)


# ---------- measured portions in the text ----------

@pytest.mark.parametrize("text, expected", [
    ("닭가슴살 1,000g", ("닭가슴살", 1000, "g")),  # was one 100 g piece
    ("닭가슴살 1,200 g 먹음", ("닭가슴살", 1200, "g")),
    ("우유 1,000ml 마셨어", ("우유", 1000, "ml")),
    ("닭가슴살 백 그램", ("닭가슴살", 100, "g")),
    ("닭가슴살 이백그램 먹었어", ("닭가슴살", 200, "g")),
    ("고구마 백오십 그램", ("고구마", 150, "g")),
    ("우유 오백 ml", ("우유", 500, "ml")),
    ("고구마 팔십 그램", ("고구마", 80, "g")),
    ("고구마 천이백 그램", ("고구마", 1200, "g")),
])
def test_a_written_weight_or_volume_is_kept(text, expected):
    assert _logged(text) == [expected]


@pytest.mark.parametrize("text, amount, grams", [
    ("삼겹살 한 근", 1, 600), ("삼겹살 반 근 먹었어", 0.5, 300), ("삼겹살 한 근 반", 1.5, 900), ("삼겹살 2근", 2, 1200),
])
def test_a_geun_of_meat_is_its_weight(text, amount, grams):
    assert _logged(text) == [("삼겹살", amount, "근")]
    assert _grams(text) == grams


@pytest.mark.parametrize("text", ["피자 1/2 근데 맛없었어", "피자 2 근처에서 먹음", "피자 2 근육통"])
def test_a_word_that_begins_with_geun_is_no_weight(text):
    assert all(unit != "근" for _, _, unit in _logged(text))
    assert _normalize_number_words(text) == text


@pytest.mark.parametrize("text", [
    "닭가슴살 1,김밥 200g", "사과 1,계란 2개", "1,200kcal 먹었어", "피자 1,2조각", "백미 먹었어", "이십 분 걷고 사과 먹음",
    "약과 12개 중 3분의 1은 내가 먹었어", "피자 3분의 1 먹음", "계란 한두 개", "만두 서너 개",
])
def test_what_is_no_written_measure_is_left_as_it_is(text):
    # a comma between two foods, a share without a unit, "one or two": nothing is settled here
    assert _normalize_number_words(text) == text


# ---------- parts and counts of a serving ----------

@pytest.mark.parametrize("text, amount, unit, grams", [
    ("밥 3분의 1공기", 0.333, "공기", 70), ("밥 3분의 2 공기 먹었어", 0.667, "공기", 140), ("두부 4분의 1모", 0.25, "모", 75),
    ("밥 ½공기", 0.5, "공기", 105), ("밥 1½공기", 1.5, "공기", 315), ("두부 ¼모", 0.25, "모", 75),
    ("두부 반의반 모", 0.25, "모", 75), ("두부 반의 반 모", 0.25, "모", 75),
])
def test_a_written_fraction_of_a_serving_is_that_part(text, amount, unit, grams):
    assert _logged(text) == [(text.split()[0], amount, unit)]
    assert _grams(text) == pytest.approx(grams, abs=0.1)


@pytest.mark.parametrize("word, number", [
    ("열한", 11), ("열두", 12), ("열 두", 12), ("열세", 13), ("열네", 14), ("열다섯", 15), ("열여섯", 16), ("열일곱", 17),
    ("열여덟", 18), ("열아홉", 19), ("스무", 20), ("스물한", 21), ("스물다섯", 25), ("서른", 30), ("서른두", 32),
    ("열", 10), ("열댓", 12), ("다섯", 5),
])
def test_native_numbers_above_ten_are_counts(word, number):
    assert _logged(f"만두 {word} 개 먹었어") == [("만두", number, "개")]
    assert _logged(f"만두 한 {word} 개") == [("만두", number, "개")]  # 한 = about
    assert _grams(f"만두 {word} 개") == 30 * number


@pytest.mark.parametrize("text, expected, grams", [
    ("순두부찌개 한 뚝배기", ("순두부찌개", 1, "뚝배기"), 400), ("갈비탕 반 뚝배기", ("갈비탕", 0.5, "뚝배기"), 350),
    ("꽃게탕 한 냄비", ("꽃게탕", 1, "냄비"), 2800), ("라면 1냄비", ("라면", 1, "냄비"), 550),
    ("초밥 12피스", ("초밥", 12, "피스"), 360), ("연어초밥 열 피스", ("연어초밥", 10, "피스"), 300),
    ("닭가슴살 두 덩이", ("닭가슴살", 2, "덩이"), 200),
])
def test_a_counter_the_tables_weigh_is_read_in_the_text(text, expected, grams):
    assert _logged(text) == [expected]
    assert _grams(text) == grams


# ---------- through the whole parser, with and without an LLM ----------

@pytest.fixture
def parse(monkeypatch):
    def run(text, answer=None):
        def get_llm(*_args, **_kwargs):
            if answer is None:
                raise RuntimeError("stub: LLM unavailable")
            name, amount, unit = answer
            log = LLMDietLog(items=[LLMDietItem.model_validate({
                "food_name": name, "eaten": True, "amount": amount, "unit": unit,
                "protein_g": 10.0, "carbs_g": 20.0, "fat_g": 5.0})])
            llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: log)
            llm.with_structured_output = lambda *_args, **_kwargs: llm
            return llm

        monkeypatch.setattr(diet_parser, "get_llm", get_llm)
        item, = json.loads(diet_parser.parse_diet_log(text))["items"]
        return item["food_name"], pytest.approx(item["amount"], abs=0.001), item["unit"]

    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))
    return run


@pytest.mark.parametrize("text, expected, misread", [
    ("닭가슴살 1,000g 먹었어", ("닭가슴살", 1000, "g"), (1, "g")),
    ("닭가슴살 이백 그램 먹었어", ("닭가슴살", 200, "g"), (100, "g")),
    ("만두 열두 개 먹었어", ("만두", 12, "개"), (2, "개")),
    ("밥 3분의 1공기 먹었어", ("밥", 0.333, "공기"), None),  # a third of a bowl, not a third of that third
    ("밥 1½공기 먹었어", ("밥", 1.5, "공기"), None),
    ("두부 반의반 모 먹었어", ("두부", 0.25, "모"), None),
    ("삼겹살 한 근 먹었어", ("삼겹살", 1, "근"), None),
    ("갈비탕 한 뚝배기 먹었어", ("갈비탕", 1, "뚝배기"), None),
])
def test_the_whole_parser_logs_the_written_amount(parse, text, expected, misread):
    assert parse(text) == expected
    assert parse(text, expected) == expected
    if misread:
        assert parse(text, (expected[0], *misread)) == expected  # the text decides, not the model


# ---------- unit weights ----------

@pytest.mark.parametrize("food", ["국수", "라면", "막걸리", "떡국", "이름없는음식"])
def test_a_sabal_is_a_bowl_unless_the_food_has_its_own(food):
    own = 300.0 if food == "막걸리" else resolve_portion_grams(food, 1, "그릇")
    assert resolve_portion_grams(food, 2, "사발") == 2 * own == _portion_grams(food, 2, "사발")


@pytest.mark.parametrize("food", ["라면", "과자", "이름없는음식"])
def test_a_bong_is_a_bongji_for_every_caller(food):
    for probe in (lambda unit: resolve_portion_grams(food, 1, unit), lambda unit: unit_to_grams(food, unit),
                  lambda unit: portion_confidence(food, 1, unit)):
        assert probe("봉") == probe("봉지")


@pytest.mark.parametrize("food", ["견과", "견과류", "모둠견과류", "하루견과", "믹스넛", "캐슈넛"])
def test_a_handful_of_nuts_weighs_the_same_for_every_nut(food):
    assert resolve_portion_grams(food, 1, "줌") == resolve_portion_grams("아몬드", 1, "줌") == 25.0


def test_mixed_nuts_have_the_serving_of_nuts():
    assert serving_grams("견과류") == serving_grams("견과") == 25.0
    assert serving_grams("견과바") is None


def test_a_strip_of_bacon_is_a_slice_not_a_roll_of_gimbap():
    assert resolve_portion_grams("베이컨", 3, "줄") == resolve_portion_grams("베이컨", 3, "장") == 60.0
    assert resolve_portion_grams("참치김밥", 1, "줄") == 230.0


@pytest.mark.parametrize("food", ["밥", "차조밥", "수수밥", "김치볶음밥", "비빔밥", "잡채밥"])
def test_a_gonggi_is_one_rice_bowl_before_a_row_is_matched_too(food):
    assert resolve_portion_grams(food, 1, "공기") == 210.0
    assert resolve_portion_grams(food, 0.5, "공기") == 105.0


def test_other_vessels_keep_the_serving_of_the_dish():
    assert resolve_portion_grams("비빔밥", 1, "그릇") == 450.0
    assert resolve_portion_grams("순대국밥", 1, "공기") == 700.0
    assert resolve_portion_grams("미역국", 1, "공기") == 350.0
