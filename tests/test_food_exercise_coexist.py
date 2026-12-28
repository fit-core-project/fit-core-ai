"""A workout and a meal in one clause (public `parse_diet_log`, synthetic logs only).

Every food search is off and the LLM is a stub. Without an LLM the workout must not take the meal with it, and what it
was measured in must not become a portion. With an LLM the regex reading of the log corrects its amounts, so the same
two mistakes either leave a wrong amount as it is or overwrite a right one.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
CHICKEN = (31.0, 0.0, 3.6)
CHICKEN_200 = [("닭가슴살", 200, "g")]


def _item(name, amount, unit, macros):
    return {"food_name": name, "amount": amount, "unit": unit, **dict(zip(MACRO_KEYS, macros))}


def _portions(out):
    return [(i["food_name"], i["amount"], i["unit"]) for i in out]


@pytest.fixture
def no_food_search(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture(params=["llm-down", "llm-empty"])
def fallback(request, monkeypatch, no_food_search):
    def get_llm(*_args, **_kwargs):
        if request.param == "llm-down":
            raise RuntimeError("stub: LLM unavailable")
        llm = SimpleNamespace(invoke=lambda *_a, **_k: {"items": []})
        llm.with_structured_output = lambda *_a, **_k: llm
        return llm

    monkeypatch.setattr(diet_parser, "get_llm", get_llm)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


@pytest.fixture(params=[True, False], ids=["typed", "legacy"])
def model(request, monkeypatch, no_food_search):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, *llm_items):
        answer = (LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **item}) for item in llm_items])
                  if request.param else {"items": [dict(item) for item in llm_items]})
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


# ---------- the meal survives the workout ----------

MEALS = {  # a log without a workout, and what it logs today
    "grams": ("닭가슴살 200g 먹었어", CHICKEN_200),
    "unknown-meat-kg": ("토종흑염소 2kg 먹었어", [("토종흑염소", 2, "kg")]),
    "two-foods": ("고구마 2개랑 두부 1모 먹었어", [("고구마", 2, "개"), ("두부", 1, "모")]),
    "unknown-food": ("고사리파이 먹었어", [("고사리파이", None, None)]),
    "unknown-food-in-a-list": ("고사리파이 2개랑 두부 1모 먹었어", [("고사리파이", 2, "개"), ("두부", 1, "모")]),
    "count-first": ("300ml 식혜 마셨어", [("식혜", 300, "ml")]),
    "ends-like-a-verb": ("망고 1개 먹었어", [("망고", 1, "개")]),
}
EVERY_MEAL = pytest.mark.parametrize("meal, eaten", MEALS.values(), ids=list(MEALS))


@EVERY_MEAL
def test_a_meal_alone_is_read_as_before(fallback, meal, eaten):
    assert _portions(fallback(meal)) == eaten


@EVERY_MEAL
@pytest.mark.parametrize("log", [
    "5km 뛰고 {}", "5KM 뛰고 {}", "30분 달리고 나서 {}", "1만보 걷고 집에 와서 {}", "수영 1000m 후 {}",
    "벤치프레스 60kg 10회 3세트 후 {}", "인클라인 벤치 60kg 후 {}", "스쿼트 5회 100kg 끝내고 {}", "100kg 스쿼트 5회 했고 {}",
    "1시간 뛰고 {}", "러닝 1시간 후 {}", "1시간 반 걷고 {}",  # the parser cuts the "1시" out of it before
    "턱걸이 10개 5세트 마치고 {}", "힙힌지 80kg 후 {}", "힙힌지 8kg 10회 후 {}", "한강 5키로 뛰고 {}",
    "스쿼트 100kg 5회\n{}", "스쿼트 100kg 5회. {}", "스쿼트 100kg 5회 / {}",
    "{}. 5km 뛰었어", "{}\n벤치프레스 60kg 10회 3세트", "{} 그리고 30분 뛰었어", "{} / 5km 러닝",
])
def test_a_workout_does_not_change_the_meal_next_to_it(fallback, log, meal, eaten):
    assert _portions(fallback(log.format(meal))) == eaten


@pytest.mark.parametrize("text, eaten", [
    ("30분 뛰었는데 배고파서 치킨 1마리 먹었어", [("치킨", 1, "마리")]),
    ("5km 뛰면서 이온음료 500ml 마셨어", [("이온음료", 500, "ml")]),
    ("닭가슴살 200g 30분 뛰었어", CHICKEN_200),                                   # no verb: the amount says it is food
    ("닭가슴살 200g 벤치프레스 60kg 10회 3세트", CHICKEN_200),
    ("200g 닭가슴살 5km 뛰었어", CHICKEN_200),
    ("닭가슴살 200g 먹은 뒤 5km 뛰었어", CHICKEN_200),
    ("고사리파이 2개 먹은 뒤 벤치 60kg 했어", [("고사리파이", 2, "개")]),
    ("고사리파이 2개 먹은 뒤 5km 뛰었어", [("고사리파이", 2, "개")]),
    ("고사리파이 먹은 뒤 5km 뛰었어", [("고사리파이", None, None)]),
    ("토종흑염소 2kg 먹은 후 5km 뛰었어", [("토종흑염소", 2, "kg")]),
    ("두유 마신 뒤 30분 걸었어", [("두유", None, None)]),
    ("고사리파이 먹고 힙힌지 80kg 했어", [("고사리파이", None, None)]),
    ("출근 전에 5km 뛰고 닭가슴살 200g 먹었어", CHICKEN_200),
    ("푸쉬업 50개 하고 닭가슴살 200g 먹었어", CHICKEN_200),
    ("회덮밥 1그릇 먹고 계단 20층 올랐어", [("회덮밥", 1, "그릇")]),
    ("5km 뛰고 콜라 말고 닭가슴살 200g 먹었어", CHICKEN_200),
    ("5km 뛰고 바나나 1개 먹고 벤치 60kg 10회 하고 닭가슴살 200g 먹었어", [("바나나", 1, "개"), *CHICKEN_200]),
    ("닭가슴살 먹은 뒤 5km 뛰고 고구마 2개 먹었어", [("고구마", 2, "개"), ("닭가슴살", None, None)]),
    ("5km 뛰고 바나나랑 두부 1모 먹었어", [("바나나", None, None), ("두부", 1, "모")]),  # known food, its verb is in the next part
    ("5km 뛰고 김치찌개랑 두부 1모 먹었어", [("김치찌개", None, None), ("두부", 1, "모")]),
    ("이온음료 500ml 마시면서 30분 뛰었어", [("이온음료", 500, "ml")]),
    ("5km 뛰고 고사리파이 먹으면서 10분 걸었어", [("고사리파이", None, None)]),
    ("벤치 60 하고 닭가슴살 200g 먹었어", CHICKEN_200),
    ("오늘 5km 뛰었고 점심에 김밥 2줄, 저녁에 벤치 60kg 10회 하고 닭가슴살 200g 먹었어", [("김밥", 2, "줄"), *CHICKEN_200]),
    ("70kg 닭가슴살 200g 먹었어", CHICKEN_200),                                  # a bare body weight
    ("체중 72kg 체지방률 18% 5km 뛰고 닭가슴살 200g 먹었어", CHICKEN_200),
    ("닭가슴살 200g 먹고 5km 뛰었어, 체중 72kg 체지방률 18%", CHICKEN_200),
])
def test_food_around_a_workout_is_kept(fallback, text, eaten):
    assert _portions(fallback(text)) == eaten


@pytest.mark.parametrize("text, eaten", [
    ("밥 1공기 먹고 30분 뒤에 바나나 1개 먹었어", [("밥", 1, "공기"), ("바나나", 1, "개")]),
    ("16시간 공복 후 닭가슴살 200g 먹었어", CHICKEN_200),
    ("닭가슴살 200g 3시간 전에 먹었어", CHICKEN_200),
    ("3분카레 1개 먹었어", [("카레", 1, "개")]),
    ("두부 1모 30분 끓여서 먹었어", [("두부", 1, "모")]),
    ("고사리파이 3회 먹었어", [("고사리파이", None, None)]),                       # how often is no portion
    ("고사리파이 2개 5분 만에 먹었어", [("고사리파이", 2, "개")]),
])
def test_a_duration_that_is_no_workout_does_not_cost_the_meal(fallback, text, eaten):
    assert _portions(fallback(text)) == eaten


@pytest.mark.parametrize("meal", ["셋이서 피자 1판 먹었어", "계란 2개 아니 3개 먹었어", "만두 10개 시켜서 3개 남겼어",
                                  "만두 10개 중에 4개 먹었어"])
def test_sharing_corrections_and_leftovers_work_behind_a_workout(fallback, meal):
    assert fallback("5km 뛰고 " + meal) == fallback(meal) != []


def test_a_food_that_begins_like_a_workout_unit_is_not_torn_apart(fallback):
    assert [name for name, _amount, _unit in _portions(fallback("사이다 1 보쌈 1 먹었어"))] == ["사이다", "보쌈"]


# ---------- the workout is no portion ----------

NO_AMOUNT = [
    "닭가슴살 먹은 뒤 5키로 뛰었어", "닭가슴살 먹은 후에 5키로 천천히 걸었어", "닭가슴살 먹기 전에 5키로 뛰었어",
    "닭가슴살 먹기 전 60kg 벤치프레스", "닭가슴살 먹은 후 8kg 덤벨 들었어", "닭가슴살 먹고 8kg 들고 런지 했어",
    "닭가슴살 먹은 후 80kg 힙힌지 했어", "닭가슴살 먹은 뒤 5km 뛰었어", "닭가슴살 먹기 30분 전에 5km 뛰었어",
    "닭가슴살 5키로 뛰고 먹었어", "턱걸이 10개 후 닭가슴살 먹었어", "스쿼트 5회 100kg 후 닭가슴살 먹었어",
    "5km 뛰고 닭가슴살 먹었어", "닭가슴살 먹고 5 키로 열심히 뛰었어", "5키로 걷고 닭가슴살 먹었어",
    "스쿼트 5x5 100kg 후 닭가슴살 먹었어", "줄넘기 500개 후 닭가슴살 먹었어", "이두컬 8kg 후 닭가슴살 먹었어",
    "벤치 60kg 10개 후 닭가슴살 먹었어", "덤벨 10kg 20개씩 5세트 후 닭가슴살 먹었어", "벤치 60 후 닭가슴살 먹었어",
]


@pytest.mark.parametrize("text", NO_AMOUNT)
def test_without_an_llm_the_workout_is_no_amount_of_the_food(fallback, text):
    assert _portions(fallback(text)) == [("닭가슴살", None, None)]


@pytest.mark.parametrize("text", NO_AMOUNT)
def test_the_workout_does_not_replace_the_portion_of_the_llm(model, text):
    out = model(text, _item("닭가슴살", None, None, CHICKEN))
    assert _portions(out) == [("닭가슴살", None, None)]
    assert tuple(out[0][key] for key in MACRO_KEYS) == CHICKEN


@pytest.mark.parametrize("text, took, eaten", [
    ("벤치프레스 60kg 10회 3세트 후 닭가슴살 200g 먹었어", ("닭가슴살", 60, "kg", (18600.0, 0.0, 2160.0)), (200, "g")),
    ("5km 뛰고 닭가슴살 200g 먹었어", ("닭가슴살", 5, "kg", (1550.0, 0.0, 180.0)), (200, "g")),
    ("5km 뛰고 계란 2개 먹었어", ("계란", 110, "g", (13.9, 0.8, 10.5)), (2, "개")),
    ("스쿼트 100kg 5회\n고구마 2개 먹었어", ("고구마", 310, "g", (5.0, 62.3, 0.3)), (2, "개")),
])
def test_the_written_amount_corrects_the_llm_next_to_a_workout(model, text, took, eaten):
    out = model(text, _item(*took))
    assert _portions(out) == [(took[0], *eaten)]
    grams = {"g": 1, "개": {"계란": 50, "고구마": 150}.get(took[0])}[eaten[1]] * eaten[0]
    protein = {"닭가슴살": 31.0, "계란": 12.6, "고구마": 1.6}[took[0]]
    assert out[0]["protein_g"] == pytest.approx(protein * grams / 100, abs=0.1)


@pytest.mark.parametrize("text, eaten", [
    ("닭가슴살 1kg 운동 후 먹었어", ("닭가슴살", 1, "kg")),      # right behind the food: its own
    ("닭가슴살 1kg 벤치 후 먹었어", ("닭가슴살", 1, "kg")),
    ("운동 후 닭가슴살 1kg 먹었어", ("닭가슴살", 1, "kg")),
    ("꿔바로우 1kg 먹었어", ("꿔바로우", 1, "kg")),              # no 로우 (row)
    ("5km 뛰고 닭가슴살 1kg 먹었어", ("닭가슴살", 1, "kg")),
    ("간 1접시 먹었어", ("간", 1, "접시")),                      # a liver, not the rest of "1시간"
])
def test_a_kilogram_of_food_stays_with_the_food(fallback, text, eaten):
    assert _portions(fallback(text)) == [eaten]


# ---------- nothing is made up ----------

NO_FOOD = {
    "sets": "벤치프레스 60kg 10회 3세트", "described-lift": "인클라인 벤치 60kg", "overhead": "오버헤드 프레스 40kg 했어",
    "unlisted-lift": "힙힌지 80kg 10회", "unlisted-light": "5km 뛰고 힙힌지 8kg", "pieces": "푸쉬업 50개 3세트",
    "pieces-of-an-unlisted-one": "힙힌지 20개 3세트 했어", "box": "박스점프 50cm 10회", "curl": "이두컬 8kg 했어",
    "three-kinds": "하체 세 가지 10회씩 3세트",                                  # 가지 is an eggplant as well
    "shower": "5km 뛰고 샤워했어", "shower-noun": "5km 뛰고 샤워", "sleep": "30분 뛰고 수면 7시간",  # 면: noodles
    "party": "5km 뛰고 송년회", "car-wash": "5km 뛰고 세차", "night-meal": "밤에 30분 먹었어",      # 회: raw fish, 차: tea
    "bath": "목욕탕 30분","mountain": "한라산 3시간 등산", "night": "밤에 5km 뛰었어",          # a soju, a chestnut
    "after-work": "퇴근 후 5키로 뛰었어", "place": "한강 5키로 뛰었어",
    # an amount without a food, or food that was not eaten
    "amount-alone": "5km 뛰고 200g 먹었어", "hungry": "5km 뛰고 배고파서 먹었어",
    "bought": "5km 뛰고 닭가슴살 200g 사왔어", "to-buy": "닭가슴살 200g 사러 5km 걸었어",
    "refused": "5km 뛰고 닭가슴살 200g 안 먹었어", "wished": "5km 뛰고 닭가슴살 200g 먹고 싶다",
    "planned": "5km 뛰고 닭가슴살 200g 먹을 예정", "in-order-to": "치킨 먹으려고 5km 뛰었어",
    "held-back": "5km 뛰고 치킨 참았어", "thought-of": "5km 뛰고 치킨 생각났어",
}


@pytest.mark.parametrize("text", NO_FOOD.values(), ids=list(NO_FOOD))
def test_no_food_is_made_out_of_a_workout(fallback, text):
    assert _portions(fallback(text)) == []


# What the words do not settle is left out without an LLM. An answer of the LLM is not touched by it.
UNSETTLED = {
    "food-or-activity": ("5km 뛰고 고사리파이랑 두부 1모 먹었어", [("두부", 1, "모")]),      # "5km 뛰고 샤워랑 …"
    "after-or-for": ("닭가슴살 먹은후 5km 뛰었어", []),                                     # read like "치킨 먹으려고 5km"
    "food-or-kind-of-lift": ("고사리파이 벤치 60kg 했어", []),                              # "인클라인 벤치 60kg"
    "whose-kilogram": ("벤치 3세트 1kg 닭가슴살 먹었어", [("닭가슴살", None, None)]),
}


@pytest.mark.parametrize("text, eaten", UNSETTLED.values(), ids=list(UNSETTLED))
def test_what_the_text_does_not_settle_is_not_guessed(fallback, text, eaten):
    assert _portions(fallback(text)) == eaten


@pytest.mark.parametrize("text, foods", [
    ("5km 뛰고 고사리파이랑 두부 1모 먹었어", [("고사리파이", None, None), ("두부", 1, "모")]),
    ("닭가슴살 먹은후 5km 뛰었어", [("닭가슴살", None, None)]),
    ("벤치 3세트 1kg 닭가슴살 먹었어", [("닭가슴살", 1, "kg")]),
])
def test_the_llm_keeps_what_the_regexes_leave_open(model, text, foods):
    assert _portions(model(text, *(_item(*food, CHICKEN) for food in foods))) == foods


@pytest.mark.parametrize("text", [
    "5km 뛰고 " * 400 + "닭가슴살 200g 먹었어", "스쿼트 100kg 5회 " * 300 + "후 닭가슴살 200g 먹었어",
    "가" * 2000 + " 5km 뛰고 닭가슴살 200g 먹었어", "60kg " * 400 + "벤치 후 닭가슴살 200g 먹었어",
    "5km 씻고 " + "쉬고 " * 600 + "닭가슴살 200g 먹었어",
], ids=["runs", "sets", "long-word", "weights", "verbs"])
def test_a_long_workout_is_read_in_reasonable_time(fallback, text):
    began = time.perf_counter()
    assert ("닭가슴살", 200, "g") in _portions(fallback(text))
    assert time.perf_counter() - began < 3.0
