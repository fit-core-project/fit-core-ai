"""A body or blood reading is no food (public `parse_diet_log`, synthetic logs only).

Every food search is off and no model is called: the LLM is either down or answers with an empty untyped result, so
the regex fallback reads the log alone. Reports must log nothing, and a report next to a meal must not change it.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietLog


@pytest.fixture(params=["llm-down", "llm-empty"])
def parse(request, monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))

    def get_llm(*_args, **_kwargs):
        if request.param == "llm-down":
            raise RuntimeError("stub: LLM unavailable")
        llm = SimpleNamespace(invoke=lambda *_a, **_k: {"items": []})
        llm.with_structured_output = lambda *_a, **_k: llm
        return llm

    monkeypatch.setattr(diet_parser, "get_llm", get_llm)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


def _portions(out):
    return [(i["food_name"], i["amount"], i["unit"]) for i in out]


# ---------- a report alone ----------

REPORTS = {
    # body weight, then a percentage / muscle / fat
    "weight-fat": "체중 68.3kg 체지방률 21.4%",
    "weight-fat-muscle": "몸무게 81kg 체지방 17% 골격근량 38.2kg",
    "commas": "오늘 아침 공복 체중 59.7kg, 체지방률 24.1%, 근육량 22.8kg",
    "slashes": "인바디 결과 체중 77kg / 체지방률 19.5% / 골격근량 36kg",
    "lines": "체중: 70.2kg\n체지방률: 20.1%\n골격근량(kg): 33.5",
    "bare-numbers": "체중 74 체지방 19 근육량 35",
    "unnamed-values": "체중 71kg / 18.6% / 33.9kg",
    "value-first": "72kg 체중 18% 체지방",
    "spelled-out": "몸무게 63 킬로 체지방률 26 퍼센트",
    "rates-and-constituents": "체중 80kg 수분율 55% 단백질 11.9kg 무기질 4.1kg",
    "indices": "체중 62kg 기초대사량 1,420kcal BMI 21.9 내장지방 레벨 6",
    "english": "body weight 72kg body fat 18% muscle mass 34kg",
    # what is said about the reading
    "came-out": "체중 64kg 체지방률은 23%로 나왔어",
    "weight-came-out": "체중 64.5kg 나왔어",
    "trend": "체중 90kg 체지방률 31% 감소 추세",
    "from-to": "체중 75kg에서 73.5kg로 줄었고 체지방률 2% 빠졌어",
    "arrow": "체중 75.1kg → 73.8kg, 체지방률 20% → 18%",
    "no-value": "체중 69kg 체지방률이랑 근육량 둘 다 늘었어",
    "verdict-alone": "체중 61kg, 체지방률 22%, 정상",
    "in-brackets": "체중 72.4kg(-1.2kg) 체지방률 18%(표준)",
    # blood
    "blood": "몸무게 73kg 공복혈당 104 혈압 118/76",
    "blood-spaced": "체중 73kg 아침 공복 혈당 104 나옴",
    "pressure-spoken": "몸무게 70kg 혈압 120에 80",
    "lipids": "체중 66kg 총 콜레스테롤 187 mg/dL LDL 콜레스테롤 101 중성지방 92mg/dL",
    "any-analyte": "체중 58kg 크레아티닌 0.8 mg/dL 페리틴 81 ng/mL",
    "without-weight": "공복 혈당 98, 당화혈색소 5.4%",
    "with-workout": "벤치프레스 70kg 5회 3세트, 체중 78kg 체지방률 16%",
}


@pytest.mark.parametrize("text", REPORTS.values(), ids=list(REPORTS))
def test_a_body_or_blood_report_is_no_food(parse, text):
    assert _portions(parse(text)) == []


@pytest.mark.parametrize("weight", ["체중 {}kg", "몸무게 {} kg", "체중은 {}키로", "{}kg 체중"])
@pytest.mark.parametrize("metric", ["체지방률 {}%", "근육량 {}kg", "골격근량은 {}킬로", "체지방 {} %", "혈당 {}", "혈당이 {}mg/dL"])
@pytest.mark.parametrize("joined", [" ", ", ", "\n", " / ", " 그리고 "])
def test_no_spelling_of_the_report_leaves_a_food(parse, weight, metric, joined):
    assert _portions(parse(weight.format(67.5) + joined + metric.format(23.4))) == []


# ---------- a report next to a meal ----------

MEALS = {  # a log without a report, and what it logs today
    "grams": ("닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    "kilograms": ("닭가슴살 1.2kg 먹었어", [("닭가슴살", 1.2, "kg")]),
    "unknown-meat-kg": ("토종흑염소 2kg 먹었어", [("토종흑염소", 2, "kg")]),
    "two-foods": ("고구마 2개랑 두부 1모 먹었어", [("고구마", 2, "개"), ("두부", 1, "모")]),
    "unknown-food": ("고사리파이 먹었어", [("고사리파이", None, None)]),
    "percentage": ("카카오 85% 초콜릿 먹었어", [("카카오 초콜릿", None, None)]),
    "percentage-of-a-constituent": ("단백질 80% 크래커 먹었어", [("단백질 크래커", None, None)]),
    "protein-grams": ("단백질 30g 먹었어", [("단백질", 30, "g")]),
    "count-first": ("300ml 식혜 마셨어", [("식혜", 300, "ml")]),
}
EVERY_MEAL = pytest.mark.parametrize("meal, eaten", MEALS.values(), ids=list(MEALS))


@EVERY_MEAL
def test_a_meal_alone_is_read_as_before(parse, meal, eaten):
    assert _portions(parse(meal)) == eaten


@EVERY_MEAL
@pytest.mark.parametrize("log", [
    "체중 68.3kg 체지방률 21.4% {}", "체중 68.3kg, 체지방률 21.4%, {}", "몸무게 68kg 골격근량 31kg\n{}",
    "공복 혈당 101 나왔고 {}", "체지방률 21%로 조금 줄어서 {}", "체중 68kg 근육량 30kg 측정 후 {}",
    "{} 그리고 체중 68.3kg 체지방률 21.4%", "{}. 체지방률 21.4% 근육량 30kg 나왔어", "{} 혈압 121/79",
])
def test_a_report_does_not_change_the_meal_next_to_it(parse, meal, eaten, log):
    assert _portions(parse(log.format(meal))) == eaten


@pytest.mark.parametrize("text, eaten", [
    ("닭가슴살 1.2kg 먹고 공복 혈당 101 나왔어", [("닭가슴살", 1.2, "kg")]),
    ("벤치프레스 70kg 5회, 체중 78kg 체지방률 16%, 두부 1모 먹었어", [("두부", 1, "모")]),
    ("체중 78kg 체지방률 16% 스쿼트 90kg 하고 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("체중 78kg 체지방률 16% 5키로 뛰고 닭가슴살 200g 먹었어", [("닭가슴살", 200, "g")]),
    ("체중 78kg 닭가슴살 200g 체지방률 16%", [("닭가슴살", 200, "g")]),       # no verb: the quantity says it is food
    ("체중 78kg 체지방률 16% 점심 고사리파이", [("고사리파이", None, None)]),    # no verb: the meal word does
    ("체중 78kg 체지방률 16%\n고사리파이", [("고사리파이", None, None)]),       # a line of its own
    ("몸무게 78kg 고사리파이", [("고사리파이", None, None)]),
    ("체지방률 16% 고사리파이, 두부 1모 먹었어", [("고사리파이", None, None), ("두부", 1, "모")]),
])
def test_food_between_readings_is_kept(parse, text, eaten):
    assert _portions(parse(text)) == eaten


@pytest.mark.parametrize("text, eaten", [
    ("혈당 관리 도시락 먹었어", "혈당 관리 도시락"),       # the metric describes the food
    ("콜레스테롤 약 1알 먹었어", "콜레스테롤 약"),         # a count is no reading
    ("근육 2배 쿠키 먹었어", None),
])
def test_a_food_named_after_a_metric_is_not_lost(parse, text, eaten):
    out = parse(text)
    assert len(out) == 1
    assert eaten is None or out[0]["food_name"] == eaten


def test_a_quantity_behind_a_lookalike_is_no_reading(parse):
    # 전체 중, not 체중: which food the 200 g belong to is another question, but they were eaten
    out = _portions(parse("닭가슴살 500g 전체중 200g 먹었어"))
    assert ("닭가슴살", 500, "g") in out
    assert (200, "g") in [(amount, unit) for _name, amount, unit in out]


def test_a_metric_that_was_not_measured_is_no_food(parse):
    assert _portions(parse("닭가슴살 200g 먹었어 몸무게는 안 쟀어")) == [("닭가슴살", 200, "g")]


# ---------- counterexamples found by reading the rules, not from any log ----------

@pytest.mark.parametrize("text", [
    "키 175cm 체중 72kg 체지방률 18%", "나이 34세, 키 168cm, 몸무게 59kg", "체중 70kg 체수분 40.2L 체지방 12kg",
    "체중 72kg, 골격근량은 그대로", "골격근량은 그대로", "체중 72kg, 체지방률 목표 근접",            # the metric is the subject
    "체지방률 18% 근육량 34kg 둘 다 좋음", "몸무게 72.5 찍음", "어제보다 체중 1kg 늘었다", "샤워 후 체중 71kg",
    "혈당 98, AST 22, ALT 31", "혈압 128 / 84 맥박 72회", "공복혈당: 98 mg/dL (정상)", "식후 2시간 혈당 142",
    "오늘 인바디 쟀는데 체중 72.3 체지방 17.9 골격근 35.2 나왔다", "체중 72.4kg입니다 체지방률은 18%입니다",
    "혈압 118/76 모두 정상", "체중 72kg, 체지방률과 근육량은 둘 다 그대로", "체지방률 18% 근육량 34kg 둘다 좋음",
])
def test_more_reports_that_are_no_food(parse, text):
    assert _portions(parse(text)) == []


@pytest.mark.parametrize("text, eaten", [
    ("체지방 18 / 200g 닭가슴살 먹었어", [("닭가슴살", 200, "g")]),          # the slash is no range
    ("혈압 118/76 고사리파이 두 조각", [("고사리파이", 2, "조각")]),          # no verb, a spelled-out count
    ("혈당 110 통닭 먹었어", [("통닭", None, None)]),                       # 통, 도, 회 begin a food here
    ("혈당 110 도토리묵 먹었어", [("도토리묵", None, None)]),
    ("혈당 110 점심에 두부 1모 먹었어", [("두부", 1, "모")]),
    ("체온 37.8도 두부 1모 먹었어", [("두부", 1, "모")]),
    ("혈당 재니 130 나와서 두부 1모 먹었어", [("두부", 1, "모")]),
    ("체중 잰 후 두부 1모 먹었어", [("두부", 1, "모")]),
    ("체중 1kg당 단백질 2g 먹었어", [("단백질", 2, "g")]),
    ("중성지방 높다고 해서 오메가3 2알 먹었어", [("오메가3", 2, "알")]),
    ("두부 1모 먹고 72kg 체중 18% 체지방", [("두부", 1, "모")]),
    ("체지방률 18% 두부 먹었어 2모", [("두부", 2, "모")]),                    # the count follows the verb
    ("체중 72kg, WPI 30g 먹었어", [("WPI", 30, "g")]), ("혈당 98, 두유 2팩", [("두유", 2, "팩")]),
    ("몸무게 70kg 200g 닭가슴살 먹었어", [("닭가슴살", 200, "g")]),
    ("체중 72kg 체지방률 18%\n- 닭가슴살 200g\n- 고구마 1개", [("닭가슴살", 200, "g"), ("고구마", 1, "개")]),
])
def test_more_meals_next_to_a_reading(parse, text, eaten):
    assert _portions(parse(text)) == eaten


def test_the_kilogram_before_a_metric_belongs_to_the_food_in_front_of_it(parse):
    # "조절하려고" stays in the name and food_units decides whether "1kg" is read before another word: neither is about
    # the metric. The food must not be cut together with it.
    assert [name.split()[0] for name, _amount, _unit in _portions(parse("닭가슴살 1kg 체중 조절하려고 먹었어"))] == ["닭가슴살"]
    assert _portions(parse("닭가슴살 1kg, 체중 71kg 체지방률 18%")) == [("닭가슴살", 1, "kg")]


def test_a_strict_empty_answer_of_the_llm_stays_empty(monkeypatch, parse):
    llm = SimpleNamespace(invoke=lambda *_a, **_k: LLMDietLog(items=[]))
    llm.with_structured_output = lambda *_a, **_k: llm
    monkeypatch.setattr(diet_parser, "get_llm", lambda *_a, **_k: llm)
    assert parse("체중 68kg 체지방률 21%") == []


@pytest.mark.parametrize("text", [
    "체중 " + "공복 " * 400 + "72kg", "체지방률 18% " * 200, "가" * 2000 + "체중 72kg", "혈당 " * 400 + "닭가슴살 먹었어",
], ids=["words", "readings", "long-word", "names"])
def test_a_long_report_is_read_in_reasonable_time(parse, text):
    began = time.perf_counter()
    parse(text)
    assert time.perf_counter() - began < 3.0
