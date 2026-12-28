"""미리 is "in advance" or a spoken "ml" (public `parse_diet_log`, synthetic logs only).

"핫도그 12 미리 쪄서 먹었어" is twelve hot dogs steamed in advance, "우유 200 미리 마셨어" is 200 ml. Next to either one a
cooked count is still not the eater's, and a workout is still no portion. The LLM is a stub and every food search is off.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from engines.quicklog import diet_parser
from engines.quicklog.diet_parser import LLMDietItem, LLMDietLog

MACRO_KEYS = ("protein_g", "carbs_g", "fat_g")
ONE = {  # macros of one unit
    ("핫도그", "개"): (10.0, 25.0, 15.0),
    ("교자", "개"): (2.5, 8.0, 3.0),
    ("우유", "ml"): (0.032, 0.047, 0.034),
    ("닭가슴살", "g"): (0.31, 0.0, 0.036),
}


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(diet_parser, "get_food_engine", None)
    for name in ("product_nutrition", "find_processed_product", "product_family_density"):
        monkeypatch.setattr(diet_parser, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(diet_parser, "resolve_llm_provider",
                        lambda *_args, **_kwargs: SimpleNamespace(effective_provider="stub"))


@pytest.fixture
def without_llm(monkeypatch, offline):
    def down(*_args, **_kwargs):
        raise RuntimeError("stub: LLM unavailable")

    monkeypatch.setattr(diet_parser, "get_llm", down)
    return lambda text: json.loads(diet_parser.parse_diet_log(text))["items"]


@pytest.fixture(params=[True, False], ids=["typed", "legacy"])
def with_llm(request, monkeypatch, offline):
    def reraise(exc):
        raise exc

    # surface errors instead of silently testing the regex fallback
    monkeypatch.setattr(diet_parser, "sanitize_exception_for_log", reraise)

    def run(text, name, amount, unit):
        logged = {"food_name": name, "amount": amount, "unit": unit, **_macros_of(name, amount, unit)}
        answer = {"items": [logged]}
        if request.param:
            answer = LLMDietLog(items=[LLMDietItem.model_validate({"eaten": True, **logged})])
        llm = SimpleNamespace(invoke=lambda *_args, **_kwargs: answer)
        llm.with_structured_output = lambda *_args, **_kwargs: llm
        monkeypatch.setattr(diet_parser, "get_llm", lambda *_args, **_kwargs: llm)
        return json.loads(diet_parser.parse_diet_log(text))["items"]

    return run


def _macros_of(name, amount, unit):
    return {key: round(value * amount, 1) for key, value in zip(MACRO_KEYS, ONE[name, unit])}


def _portions(out):
    return [(item["food_name"], item["amount"], item["unit"]) for item in out]


def _assert_eaten(out, name, amount, unit):
    assert _portions(out) == [(name, pytest.approx(amount, abs=0.001), unit)]
    assert {key: out[0][key] for key in MACRO_KEYS} == pytest.approx(_macros_of(name, amount, unit), abs=0.2)


def _assert_counted(out, name, count):
    """`count` pieces of `name` and nothing else; a number written without a unit is logged without one."""
    assert [(food, amount) for food, amount, _unit in _portions(out)] == [(name, count)]
    assert out[0]["unit"] in (None, "개")


# ---------- 미리 is "in advance": a count stays a count ----------

IN_ADVANCE = pytest.mark.parametrize("deed", [
    "쪄서", "삶아서", "튀겨서", "데워서", "만들어서", "준비해서", "구워서", "구워", "사서", "시켜서",
])
BEHIND_A_UNIT = pytest.mark.parametrize("text, eaten", [
    ("교자 6개 미리 구워서 먹었어", ("교자", 6, "개")),
    ("교자 12개 미리 쪄서 먹었어", ("교자", 12, "개")),
    ("닭가슴살 200g 미리 구워서 먹었어", ("닭가슴살", 200, "g")),
    ("우유 200ml 미리 데워서 마셨어", ("우유", 200, "ml")),
], ids=["pieces", "twelve-pieces", "grams", "millilitres"])


@IN_ADVANCE
def test_twelve_made_in_advance_are_not_twelve_millilitres(with_llm, deed):
    out = with_llm(f"핫도그 12 미리 {deed} 먹었어", "핫도그", 12, "개")
    _assert_counted(out, "핫도그", 12)
    assert {key: out[0][key] for key in MACRO_KEYS} == pytest.approx(_macros_of("핫도그", 12, "개"), abs=0.2)


@IN_ADVANCE
def test_without_an_llm_twelve_made_in_advance_are_a_count_too(without_llm, deed):
    _assert_counted(without_llm(f"핫도그 12 미리 {deed} 먹었어"), "핫도그", 12)  # and no food called "미리"


@BEHIND_A_UNIT
def test_in_advance_behind_a_written_unit_changes_nothing(with_llm, text, eaten):
    _assert_eaten(with_llm(text, *eaten), *eaten)


@BEHIND_A_UNIT
def test_without_an_llm_in_advance_is_neither_unit_nor_food(without_llm, text, eaten):
    assert _portions(without_llm(text)) == [eaten]


@pytest.mark.parametrize("deed", ["쪄서", "구워서", "사서"])
def test_without_an_llm_the_deed_alone_is_no_food(without_llm, deed):
    """The control: the same words without 미리."""
    assert _portions(without_llm(f"교자 6개 {deed} 먹었어")) == [("교자", 6, "개")]


# ---------- 미리 is "ml": a volume stays a volume ----------

@pytest.mark.parametrize("said", [
    "200 미리 마셨어", "200미리 마셨어", "200 미리 다 마셨어", "200 ml 데워서 마셨어", "200ml 데워서 마셨어", "200 미리 데워서 마셨어",
    "200 미리 사서 마셨어", "200미리 사서 마셨어",
])
def test_a_glass_of_milk_keeps_its_volume(with_llm, said):
    item, = with_llm(f"우유 {said}", "우유", 200, "ml")
    assert {key: item[key] for key in MACRO_KEYS} == pytest.approx(_macros_of("우유", 200, "ml"), abs=0.2)


@pytest.mark.parametrize("said, unit", [("200 미리 마셨어", "미리"), ("200미리 마셨어", "미리"), ("200 미리 다 마셨어", "미리"),
                                        ("200 ml 데워서 마셨어", "ml"), ("200ml 데워서 마셨어", "ml")])
def test_without_an_llm_a_spoken_volume_is_read(without_llm, said, unit):
    assert _portions(without_llm(f"우유 {said}")) == [("우유", 200, unit)]


@pytest.mark.parametrize("said", ["200 미리 데워서 마셨어", "200 미리 사서 마셨어"])
def test_a_volume_that_reads_like_in_advance_still_weighs_a_glass(without_llm, said, monkeypatch):
    # Search is disabled. Provide the same synthetic milk density used by the model fixture.
    monkeypatch.setitem(diet_parser._FOOD_PER_100G, "우유", _macros_of("우유", 100, "ml"))
    item, = without_llm(f"우유 {said}")
    assert (item["food_name"], item["amount"], item["unit"]) == ("우유", 200, "ml")
    assert item["protein_g"] == pytest.approx(6.4, abs=0.2)


# ---------- cooked in advance is not eaten ----------

@pytest.mark.parametrize("logged", ["order", "part"])
@pytest.mark.parametrize("said, part, eaten", [
    ("6개 미리 구웠어", 6, 5), ("6개를 미리 쪄 놨어", 6, 5), ("교자 6개 미리 만들었어", 6, 5), ("미리 6개 구웠어", 6, 5),
    ("6개 미리 구워서 4개 먹었어", 4, 4), ("미리 6개 구워서 4개 먹었어", 4, 4), ("6개 미리 구워 놓고 4개만 먹었어", 4, 4),
    ("6개 미리 구워 먹었어", 6, 6), ("6개 미리 쪄서 다 먹었어", 6, 6),
])
def test_in_advance_does_not_turn_a_cooked_count_into_an_eaten_one(with_llm, said, part, eaten, logged):
    out = with_llm(f"둘이서 교자 10개 먹었는데 내가 {said}", "교자", 10 if logged == "order" else part, "개")
    _assert_eaten(out, "교자", eaten, "개")


@pytest.mark.parametrize("said", ["12 미리 쪘어", "12 미리 구웠어", "12 미리 구워 놨어", "12개 미리 쪘어"])
def test_twelve_cooked_in_advance_do_not_change_the_share(with_llm, said):
    _assert_eaten(with_llm(f"둘이서 교자 20개 먹었는데 내가 {said}", "교자", 20, "개"), "교자", 10, "개")


@pytest.mark.parametrize("said, eaten", [
    ("300ml 데웠어", 200), ("300ml 미리 데웠어", 200), ("300 미리 데웠어", 200),
    ("300ml 데워서 마셨어", 300), ("300ml 미리 데워서 마셨어", 300), ("300 미리 마셨어", 300),
])
def test_a_warmed_volume_is_the_eaters_only_when_drunk(with_llm, said, eaten):
    item, = with_llm(f"둘이서 우유 400ml 마셨는데 내가 {said}", "우유", 400, "ml")
    assert item["amount"] == pytest.approx(eaten)
    assert {key: item[key] for key in MACRO_KEYS} == pytest.approx(_macros_of("우유", eaten, "ml"), abs=0.2)


# ---------- a workout next to it is no portion ----------

@pytest.mark.parametrize("text, name, amount, unit", [
    ("5km 뛰고 핫도그 12 미리 쪄서 먹었어", "핫도그", 12, "개"),
    ("5km 뛰고 핫도그 12 미리 구워서 먹었어", "핫도그", 12, "개"),
    ("푸쉬업 12개 미리 하고 핫도그 6개 먹었어", "핫도그", 6, "개"),
    ("벤치프레스 60kg 10회 후 닭가슴살 200g 미리 구워서 먹었어", "닭가슴살", 200, "g"),
    ("미리 5km 뛰고 우유 200ml 마셨어", "우유", 200, "ml"),
], ids=["run-steamed", "run-grilled", "push-ups", "bench-press", "ran-in-advance"])
def test_a_workout_is_no_portion_of_what_was_made_in_advance(with_llm, text, name, amount, unit):
    _assert_eaten(with_llm(text, name, amount, unit), name, amount, unit)


@pytest.mark.parametrize("text, name, count", [
    ("5km 뛰고 핫도그 12 미리 쪄서 먹었어", "핫도그", 12),
    ("5km 뛰고 핫도그 12 미리 구워서 먹었어", "핫도그", 12),
    ("푸쉬업 12개 미리 하고 핫도그 6개 먹었어", "핫도그", 6),
], ids=["run-steamed", "run-grilled", "push-ups"])
def test_without_an_llm_the_workout_is_no_count_either(without_llm, text, name, count):
    _assert_counted(without_llm(text), name, count)


@pytest.mark.parametrize("text, eaten", [
    ("벤치프레스 60kg 10회 후 닭가슴살 200g 미리 구워서 먹었어", ("닭가슴살", 200, "g")),
    ("미리 5km 뛰고 우유 200 미리 마셨어", ("우유", 200, "미리")),
], ids=["bench-press", "ran-in-advance"])
def test_without_an_llm_the_workout_is_no_measure_either(without_llm, text, eaten):
    assert _portions(without_llm(text)) == [eaten]
