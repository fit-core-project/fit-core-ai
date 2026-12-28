"""Sets reached out of a target, with counts in words or the target named first. All logs are synthetic."""
import json

import pytest

from engines.quicklog import nlp_engine


def _squat(sets, load=None, reps=None):
    return ("스쿼트", load, sets, reps)


def _bench(sets, load=None, reps=None):
    return ("벤치", load, sets, reps)


def _records(text):
    records = json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]
    return [(r["exercise_name"], r["weight_kg"], r["sets"], r["reps"]) for r in records]


@pytest.fixture
def model(monkeypatch):
    def parse(text, *reported):
        calls = []

        class Model:
            def with_structured_output(self, schema):
                return self

            def invoke(self, data):
                calls.append(data)
                keys = ("exercise_name", "weight_kg", "sets", "reps")
                return {"workout_logs": [dict(zip(keys, record)) for record in reported],
                        "diet_logs": [], "overall_summary": "모델 요약"}

        monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
        records = _records(text)
        assert len(calls) == 1
        return records
    return parse


@pytest.fixture
def offline(monkeypatch):
    def parse(text):
        def down(*args, **kwargs):
            raise TimeoutError()
        monkeypatch.setattr(nlp_engine, "get_llm", down)
        return _records(text)
    return parse


@pytest.mark.parametrize("text", [
    # Counts in words, also next to one in digits.
    "스쿼트 다섯 세트 중 세 세트만 했어",
    "스쿼트 다섯세트 중에서 세세트만 하고 못 끝냈어",
    "스쿼트 다섯 셋트 중 세 셋트밖에 못 했어",
    "스쿼트 5세트 중 세 세트만 했어",
    "스쿼트 다섯 세트 중 3세트만 했어",
    "스쿼트 다섯 세트 하려다 힘들어서 세 세트만 했어",
    "스쿼트 다섯 세트 목표였는데 세 세트만 했어",
    "스쿼트 다섯 세트 중 세 세트만 하고 나머지 두 세트는 못 했어",
    # The target named before its count.
    "스쿼트 목표는 5세트였는데 3세트만 했어",
    "스쿼트 목표가 5세트였는데 3세트만 했어",
    "스쿼트 목표 5세트였는데 3세트만 했어",
    "스쿼트 목표는 5세트였지만 결국 3세트만 했어",
    "스쿼트 목표는 5세트인데 힘들어서 3세트만 했어",
    "스쿼트 계획은 5세트였는데 3세트만 했어",
    "스쿼트 목표는 5세트였는데 3세트밖에 못 했어",
    "스쿼트 했어. 목표는 5세트였는데 3세트만 했어",
    "오늘 목표는 스쿼트 5세트였는데 3세트만 했어",
    "스쿼트 목표는 5세트였는데 3세트만 하고 나머지는 내일 할 거야",
    # Both at once.
    "스쿼트 목표는 다섯 세트였는데 세 세트만 했어",
    "목표는 스쿼트 다섯 세트였는데 세 세트밖에 못 했어",
])
def test_the_sets_reached_replace_the_target(model, offline, text):
    assert model(text, _squat(5)) == [_squat(3)]
    assert model(text, _squat(3)) == [_squat(3)]
    assert model(text, _squat(3), _squat(5)) == [_squat(3)]
    assert offline(text) == [_squat(3)]


@pytest.mark.parametrize("text", [
    "스쿼트 80kg 10회 다섯 세트 중 세 세트만 했어",
    "스쿼트 80kg 10회 목표는 5세트였는데 3세트만 했어",
    "스쿼트 목표는 80kg 10회 5세트였는데 3세트만 했어",
    "목표는 스쿼트 80kg 10회씩 다섯 세트였는데 세 세트만 했어",
])
def test_load_and_reps_are_kept(model, offline, text):
    assert model(text, _squat(5, 80, 10)) == [_squat(3, 80, 10)]
    assert offline(text) == [_squat(3, 80, 10)]


def test_repetitions_per_set_are_not_a_count_of_sets(model, offline):
    text = "스쿼트 한 세트에 10회씩 다섯 세트 중 세 세트만 했어"
    assert model(text, _squat(5, None, 10)) == [_squat(3, None, 10)]
    assert [record[1:] for record in offline(text)] == [(None, 3, 10)]


@pytest.mark.parametrize("text, reported, expected", [
    ("스쿼트 다섯 세트 중 세 세트만 하고 벤치 다섯 세트 했어", [_squat(5), _bench(5)], [_squat(3), _bench(5)]),
    ("벤치 5세트 했고 스쿼트 목표는 5세트였는데 3세트만 했어", [_bench(5), _squat(5)], [_bench(5), _squat(3)]),
    ("스쿼트 목표는 5세트였는데 3세트만 했고 벤치 목표는 다섯 세트였는데 네 세트만 했어",
     [_squat(5), _bench(5)], [_squat(3), _bench(4)]),
    ("스쿼트 목표는 5세트였는데 벤치 3세트만 했어", [_bench(3)], [_bench(3)]),
    ("스쿼트 60kg 다섯 세트 하고 80kg 다섯 세트 중 세 세트만 했어", [_squat(5, 60), _squat(5, 80)],
     [_squat(5, 60), _squat(3, 80)]),
])
def test_each_lift_keeps_its_own_count(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text", [
    "스쿼트 다섯 세트 중 세 세트만 하고 저녁에 나머지 두 세트 했어",
    "스쿼트 다섯 세트 중 세 세트만 하고 쉬었다가 두 세트 더 했어",
    "스쿼트 다섯 세트 중 세 세트만 하고 저녁에 두 세트 벤치 세 세트 했어",
    "아침에 스쿼트 두 세트 했고 저녁에 다섯 세트 중 세 세트만 했어",
    "스쿼트 목표는 5세트였는데 3세트만 하고 저녁에 2세트 더 했어",
    "스쿼트 목표는 5세트였는데 3세트만 했다가 결국 다 했어",
    # Went beyond the target.
    "스쿼트 목표는 3세트였는데 5세트 했어",
    "스쿼트 목표는 세 세트였는데 다섯 세트 했어",
])
def test_sets_added_later_or_beyond_the_target_are_not_taken_away(model, text):
    assert _squat(5) in model(text, _squat(5))


@pytest.mark.parametrize("text", [
    "친구는 스쿼트 다섯 세트 중 세 세트만 했고 나는 다섯 세트 했어",
    "친구는 스쿼트 목표가 5세트였는데 3세트만 했고 나는 스쿼트 5세트 했어",
    "친구 목표는 스쿼트 5세트였는데 3세트만 했고 나는 스쿼트 다섯 세트 했어",
    "나는 스쿼트 5세트 했고 친구 목표는 5세트였는데 3세트만 했어",
])
def test_the_count_of_somebody_else_is_not_taken(model, text):
    assert model(text, _squat(5)) == [_squat(5)]


@pytest.mark.parametrize("text", [
    "나는 스쿼트 다섯 세트 중 세 세트만 했고 친구는 다섯 세트 다 했어",
    "친구는 벤치 5세트 했고 나는 스쿼트 목표가 5세트였는데 3세트만 했어",
])
def test_the_own_count_next_to_somebody_else_is_used(model, text):
    assert model(text, _squat(5)) == [_squat(3)]


@pytest.mark.parametrize("text", [
    # "두세" is two or three, and "열두" is not two.
    "스쿼트 다섯 세트 중 두세 세트만 했어",
    "스쿼트 다섯 세트 중 세 세트만 60kg으로 했어",
    "스쿼트 다섯 세트 중 세 세트만 했는지 기억이 안 나",
    "스쿼트 5세트였는데 3세트만 깊게 앉았어",
])
def test_an_uncertain_count_changes_nothing(model, text):
    assert model(text, _squat(5)) == [_squat(5)]


def test_only_the_target_itself_is_replaced(model):
    assert model("스쿼트 다섯 세트 중 세 세트만 했어", _squat(4)) == [_squat(4)]
    assert model("스쿼트 목표는 5세트였는데 3세트만 했어", _squat(None)) == [_squat(None)]
    assert model("스쿼트 열두 세트 중 세 세트만 했어", _squat(2)) == [_squat(2)]


@pytest.mark.parametrize("text", [
    "스쿼트 목표는 5세트인데 3세트만 할 거야",
    "스쿼트 목표는 다섯 세트인데 세 세트만 하고 싶어",
    "스쿼트 다섯 세트 중 세 세트만 남았어",
])
def test_a_plan_or_what_is_left_is_not_reached(model, text):
    assert _squat(3) not in model(text, _squat(5))


@pytest.mark.parametrize("text", [
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 다섯 세트 중 세 세트만 했어",
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 목표가 5세트였는데 3세트만 했어",
])
def test_the_load_of_somebody_else_is_not_kept_with_the_sets_reached(model, text):
    assert model(text, _squat(5, 100)) == [_squat(3)]
    assert model(text, _squat(5, 100), _squat(5)) == [_squat(3)]


@pytest.mark.parametrize("text", [
    "스쿼트 5세트 했고 지난주 목표는 5세트였는데 3세트만 했어",
    "어제 스쿼트 목표는 5세트였는데 3세트만 했어. 오늘은 다섯 세트 했어",
    "스쿼트 추가 목표는 5세트였는데 3세트만 했어",
])
def test_the_sets_of_another_day_or_on_top_are_not_taken_for_the_total(model, text):
    assert _squat(5) in model(text, _squat(5))


def test_totals_and_larger_counts_in_words(model, offline):
    for text in ("스쿼트 총 스무 세트 중 열 세트만 했어", "스쿼트 목표는 총 스무 세트였는데 열 세트만 했어"):
        assert model(text, _squat(20)) == [_squat(10)]
        assert offline(text) == [_squat(10)]


def test_a_later_plan_does_not_change_the_sets_done(model):
    assert model("스쿼트 세 세트 했고 내일 목표는 다섯 세트야", _squat(3)) == [_squat(3)]
