"""Explicit offline QA: pytest -q tests/evaluation/portion_contract.py.

These counterexamples are synthetic, independent of the sealed set, and never
counted towards its accuracy. Exercise the real postprocessor with simulated
model extracts, including whole orders, individual portions and stale quantities.
"""

from dataclasses import dataclass
import json
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engines.quicklog import diet_parser as parser, nlp_engine as workout


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("external transport or unexpected fallback")

    for module in (parser, workout):
        monkeypatch.setattr(module, "sanitize_exception_for_log", blocked)
        monkeypatch.setattr(
            module,
            "resolve_llm_provider",
            lambda: SimpleNamespace(effective_provider="fixture"),
        )
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    # Keep this a unit/quantity check, independent from which food tables are installed.
    for name in (
        "product_nutrition",
        "category_nutrition",
        "find_processed_product",
        "product_family_density",
    ):
        monkeypatch.setattr(parser, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(parser, "get_food_engine", None)


@dataclass(frozen=True)
class Meal:
    title: str
    text: str
    extracted: tuple
    expected: tuple


def food(name, amount, unit="g", **extra):
    return dict(food_name=name, amount=amount, unit=unit, eaten=True, **extra)


CASES = [
    Meal("grams", "렌틸콩 138g 먹음", (food("렌틸콩", 138),), (("렌틸콩", 138, "g"),)),
    Meal(
        "kg",
        "렌틸콩 0.138kg 먹음",
        (food("렌틸콩", 0.138, "kg"),),
        (("렌틸콩", 138, "g"),),
    ),
    Meal(
        "litres",
        "보리차 0.46L 마셨어",
        (food("보리차", 0.46, "L"),),
        (("보리차", 460, "ml"),),
    ),
    Meal(
        "cc",
        "보리차 460cc 마셨어",
        (food("보리차", 460, "cc"),),
        (("보리차", 460, "ml"),),
    ),
    Meal(
        "half-count",
        "참외 반 개 먹음",
        (food("참외", 0.5, "개"),),
        (("참외", 0.5, "개"),),
    ),
    Meal(
        "pack",
        "약과 3개 중 한 개만 먹었어",
        (food("약과", 3, "개", consumed_amount=1, consumed_unit="개"),),
        (("약과", 1, "개"),),
    ),
    Meal(
        "revise-stale",
        "강낭콩 210g 아니고 135g 먹음",
        (food("강낭콩", 210),),
        (("강낭콩", 135, "g"),),
    ),
    Meal(
        "revise-final",
        "강낭콩 210g 아니고 135g 먹음",
        (food("강낭콩", 135),),
        (("강낭콩", 135, "g"),),
    ),
    Meal(
        "revise-larger",
        "완두콩 69g 아니 127g 먹었어",
        (food("완두콩", 127),),
        (("완두콩", 127, "g"),),
    ),
    Meal(
        "revise-unit",
        "검은콩 0.4kg 말고 165g 먹었어",
        (food("검은콩", 165),),
        (("검은콩", 165, "g"),),
    ),
    Meal(
        "revise-drink",
        "결명자차 0.55L 아니고 370ml 마셨어",
        (food("결명자차", 370, "ml"),),
        (("결명자차", 370, "ml"),),
    ),
    Meal(
        "revise-neighbour",
        "완두콩 220g 아니고 130g, 오이 87g 먹음",
        (food("완두콩", 130), food("오이", 87)),
        (("완두콩", 130, "g"), ("오이", 87, "g")),
    ),
    Meal(
        "revise-count",
        "곶감 4개 아니고 2개 먹었어",
        (food("곶감", 2, "개"),),
        (("곶감", 2, "개"),),
    ),
    Meal(
        "total-split",
        "감자 420g 둘이 반반 나눠 먹었어",
        (food("감자", 420),),
        (("감자", 210, "g"),),
    ),
    Meal(
        "already-split",
        "감자 420g 둘이 반반 나눠 먹었어",
        (food("감자", 210),),
        (("감자", 210, "g"),),
    ),
    Meal(
        "my-share",
        "감자 420g 둘이 나눠서 나는 135g 먹음",
        (food("감자", 420, consumed_amount=135, consumed_unit="g"),),
        (("감자", 135, "g"),),
    ),
    Meal(
        "my-share-final",
        "감자 420g 둘이 나눠서 나는 135g 먹음",
        (food("감자", 135),),
        (("감자", 135, "g"),),
    ),
    Meal(
        "drinks-three",
        "매실차 750ml 셋이 똑같이 나눠 마셨어",
        (food("매실차", 750, "ml"),),
        (("매실차", 250, "ml"),),
    ),
    Meal(
        "order",
        "찹쌀떡 6개 주문해서 나는 2개만 먹음",
        (food("찹쌀떡", 6, "개", consumed_amount=2, consumed_unit="개"),),
        (("찹쌀떡", 2, "개"),),
    ),
    Meal(
        "order-final",
        "찹쌀떡 6개 주문해서 나는 2개만 먹음",
        (food("찹쌀떡", 2, "개"),),
        (("찹쌀떡", 2, "개"),),
    ),
    Meal(
        "share-first",
        "단호박 350g 둘이 나눠 먹고 당근 63g은 혼자 먹음",
        (food("단호박", 350), food("당근", 63)),
        (("단호박", 175, "g"), ("당근", 63, "g")),
    ),
    Meal(
        "share-second",
        "당근 63g은 혼자 먹고 단호박 350g 둘이 나눠 먹음",
        (food("당근", 63), food("단호박", 350)),
        (("단호박", 175, "g"), ("당근", 63, "g")),
    ),
    Meal(
        "fraction",
        "배 320g 중 1/4만 먹음",
        (food("배", 320, consumed_fraction=0.25),),
        (("배", 80, "g"),),
    ),
    Meal(
        "leftover",
        "자두 240g 중 절반 남겼어",
        (food("자두", 240, consumed_fraction=0.5),),
        (("자두", 120, "g"),),
    ),
]


# Multiple foods: distinguish the scope of sharing, a revised weight, and
# numbers attached to the next food. None are original evaluation prompts.
CASES.extend(
    [
        Meal(
            "share-before-personal-drink",
            "완두콩 386그램 둘이 반반 먹고 오미자차 194ml 혼자 마심",
            (food("완두콩", 386), food("오미자차", 194, "ml")),
            (("완두콩", 193, "g"), ("오미자차", 194, "ml")),
        ),
        Meal(
            "share-before-personal-count",
            "찰보리밥 336g을 세 명이서 나눠 먹고 나는 연근칩 7개는 혼자 먹었어",
            (food("찰보리밥", 336), food("연근칩", 7, "개")),
            (("찰보리밥", 112, "g"), ("연근칩", 7, "개")),
        ),
        Meal(
            "both-shared",
            "적양배추 372g과 완두콩 246g을 셋이 같이 똑같이 나눠 먹었어",
            (food("적양배추", 372), food("완두콩", 246)),
            (("적양배추", 124, "g"), ("완두콩", 82, "g")),
        ),
        Meal(
            "each-shared",
            "적양배추 372g, 완두콩 246g 모두 세 명이 균등하게 나눠 먹었어",
            (food("적양배추", 372), food("완두콩", 246)),
            (("적양배추", 124, "g"), ("완두콩", 82, "g")),
        ),
        Meal(
            "personal-before-other",
            "내 몫은 두부 95g이었고 친구는 두부 220g 먹었어",
            (food("두부", 95),),
            (("두부", 95, "g"),),
        ),
        Meal(
            "amend-first",
            "강낭콩 238g, 배추 93그램 먹었어. 강낭콩 양을 119그램으로 정정해줘",
            (food("강낭콩", 119), food("배추", 93)),
            (("강낭콩", 119, "g"), ("배추", 93, "g")),
        ),
        Meal(
            "amend-last",
            "연근 177g이랑 레몬차 450ml 먹음. 음료는 275ml로 수정",
            (food("연근", 177), food("레몬차", 275, "ml")),
            (("연근", 177, "g"), ("레몬차", 275, "ml")),
        ),
        Meal(
            "amend-middle",
            "단호박 316g 아니 183g 하고 오미자차 213ml 먹었어",
            (food("단호박", 183), food("오미자차", 213, "ml")),
            (("단호박", 183, "g"), ("오미자차", 213, "ml")),
        ),
        Meal(
            "weight-before-name",
            "81그램 완두콩과 214그램 비트 먹었고, 오이 68g 추가",
            (food("완두콩", 81), food("비트", 214), food("오이", 68)),
            (("완두콩", 81, "g"), ("비트", 214, "g"), ("오이", 68, "g")),
        ),
        Meal(
            "count-before-name",
            "3개 곶감과 2개 참외 먹었어",
            (food("곶감", 3, "개"), food("참외", 2, "개")),
            (("곶감", 3, "개"), ("참외", 2, "개")),
        ),
    ]
)


def stub(monkeypatch, module, result):
    model = Mock()
    model.with_structured_output.return_value = model
    model.invoke.return_value = result
    monkeypatch.setattr(module, "get_llm", lambda *args, **kwargs: model)
    return model


def normalized(item):
    unit = (item["unit"] or "").lower()
    units = {
        "kg": ("g", 1000),
        "킬로그램": ("g", 1000),
        "그램": ("g", 1),
        "cc": ("ml", 1),
        "리터": ("ml", 1000),
        "l": ("ml", 1000),
    }
    key, factor = units.get(unit, (unit, 1))
    return key, (item["amount"] or 0) * factor


@pytest.mark.parametrize("case", CASES, ids=lambda x: x.title)
def test_personal_serving(monkeypatch, case):
    model = stub(monkeypatch, parser, parser.LLMDietLog(items=list(case.extracted)))
    result = json.loads(parser.parse_diet_log(case.text))["items"]
    model.invoke.assert_called_once()
    assert len(result) == len(case.expected)
    for name, amount, unit in case.expected:
        item = next(row for row in result if row["food_name"] == name)
        actual, quantity = normalized(item)
        assert actual == unit
        assert quantity == pytest.approx(amount)


@pytest.mark.parametrize(
    "phrase,performed",
    [
        ("추천받았는데 아직 안 했어", False),
        ("추천받았지만 아직 못 했어", False),
        ("추천받았는데 결국 안 했어", False),
        ("추천받고 오늘 전부 완료", True),
        ("했어. 수영은 아직 안 했어", True),
    ],
)
def test_workout_recommendation_scope(monkeypatch, phrase, performed):
    data = workout.ParsedDailyLog(
        workout_logs=[
            workout.WorkoutItem(
                exercise_name="숄더프레스", weight_kg=16, sets=2, reps=7
            )
        ],
        diet_logs=[],
        overall_summary="fixture",
    )
    model = stub(monkeypatch, workout, data)
    result = json.loads(
        workout.parse_natural_language_log("숄더프레스 16kg 7회 2세트 " + phrase)
    )
    model.invoke.assert_called_once()
    assert len(result["workout_logs"]) == int(performed)
