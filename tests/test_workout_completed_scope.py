"""A finished lift stays in the log next to one that was refused or only planned, in either order. All logs are synthetic."""
import json

import pytest

from engines.quicklog import nlp_engine

BENCH, SQUAT = ("벤치", 60, 3, None), ("스쿼트", 80, 5, None)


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


@pytest.mark.parametrize("text, done, other", [
    # Today's lift next to one of another day, in both orders.
    ("오늘 벤치 60kg 3세트 내일 스쿼트 80kg 5세트", BENCH, SQUAT),
    ("오늘은 벤치 60kg 3세트 내일은 스쿼트 80kg 5세트 할 예정", BENCH, SQUAT),
    ("내일 스쿼트 80kg 5세트 오늘 벤치 60kg 3세트", BENCH, SQUAT),
    ("내일 스쿼트 80kg 5세트 오늘 벤치 60kg 3세트 했어", BENCH, SQUAT),
    ("내일은 벤치 60kg 3세트 할 거야 오늘은 스쿼트 80kg 5세트 했어", SQUAT, BENCH),
    ("스쿼트는 내일 할 거고 오늘은 벤치 60kg 3세트 했어", BENCH, SQUAT),
    ("벤치는 내일 할 건데 스쿼트 80kg 5세트 했어", SQUAT, BENCH),
    # The lift that was replaced is named after the one that was done.
    ("벤치 60kg 3세트를 스쿼트 대신 했어", BENCH, SQUAT),
    ("오늘은 스쿼트 80kg 5세트를 벤치 대신 했어", SQUAT, BENCH),
    ("벤치를 스쿼트 대신 60kg 3세트 했어", BENCH, SQUAT),
    # Finished in other words than "했어".
    ("벤치 60kg 3세트 끝냈고 스쿼트는 못 했어", BENCH, SQUAT),
    ("스쿼트 80kg 5세트 마쳤고 벤치 60kg 3세트는 안 했어", SQUAT, BENCH),
    ("벤치 60kg 3세트 해냈어 스쿼트는 못 했어", BENCH, SQUAT),
    ("스쿼트는 못 했고 벤치 60kg 3세트 끝냈어", BENCH, SQUAT),
    # Given up at first, then resumed.
    ("벤치는 못 했고 스쿼트 80kg 5세트는 포기했다가 다시 했어", SQUAT, BENCH),
    ("스쿼트는 취소했다가 다시 80kg 5세트 했어, 벤치는 내일 할 거야", SQUAT, BENCH),
    ("벤치 60kg 3세트는 포기했다가 다시 해냈어. 스쿼트는 안 했어", BENCH, SQUAT),
])
def test_a_finished_lift_is_kept_next_to_a_refused_or_planned_one(model, offline, text, done, other):
    assert offline(text) == [done]
    assert model(text, done, other) == [done]
    assert model(text, other, done) == [done]


@pytest.mark.parametrize("text, done, other", [
    ("스쿼트는 내일 할 거고 오늘은 벤치 했어", "벤치", "스쿼트"),
    ("내일 스쿼트 할 예정 오늘 벤치 했어", "벤치", "스쿼트"),
    ("벤치를 스쿼트 대신 했어", "벤치", "스쿼트"),
    ("벤치는 안 했고 스쿼트는 포기했다가 다시 했어", "스쿼트", "벤치"),
])
def test_a_finished_lift_without_numbers_is_kept_and_none_are_added(model, offline, text, done, other):
    done, other = ((name, None, None, None) for name in (done, other))
    assert model(text, other, done) == [done]
    assert offline(text) == []


def test_a_resumed_lift_has_only_the_numbers_of_the_second_attempt(model, offline):
    text = "벤치는 못 했고 스쿼트 80kg 5세트는 포기했다가 다시 60kg 3세트 했어"
    assert offline(text) == [("스쿼트", 60, 3, None)]
    assert model(text, ("스쿼트", 60, 3, None), BENCH) == [("스쿼트", 60, 3, None)]


def test_several_lifts_of_today_are_kept_before_a_plan(model, offline):
    text, done = "오늘 벤치 60kg 3세트 로우 50kg 4세트 내일 스쿼트 80kg 5세트", [BENCH, ("로우", 50, 4, None)]
    assert offline(text) == done
    assert model(text, *done, SQUAT) == done


@pytest.mark.parametrize("text", [
    # The same shapes where neither lift was done.
    "내일 벤치 60kg 3세트 스쿼트 80kg 5세트",
    "오늘 벤치 60kg 3세트 할 예정 내일 스쿼트 80kg 5세트",
    "내일 스쿼트 80kg 5세트 오늘 벤치 60kg 3세트 할 예정",
    "내일 스쿼트 80kg 5세트 오늘 벤치 60kg 3세트 취소",
    "오늘 벤치 60kg 3세트 내일로 미뤘고 스쿼트 80kg 5세트는 안 했어",
    "내일 스쿼트 80kg 5세트 할 거고 벤치 60kg 3세트",
    "스쿼트 80kg 5세트는 내일 할 거고 오늘은 벤치 60kg 3세트 할 거야",
    "벤치 60kg 3세트를 스쿼트 대신 할 거야",
    "벤치 60kg 3세트를 스쿼트 대신 했으면 좋겠다",
    "벤치 60kg 3세트는 못 했고 스쿼트 80kg 5세트는 포기했다가 다시 할 거야",
    "벤치 60kg 3세트는 못 했고 스쿼트 80kg 5세트는 포기했다가 다시 포기했어",
    "벤치 60kg 3세트는 못 했고 친구는 스쿼트 80kg 5세트 포기했다가 다시 했어",
    # Found while trying to break the first version of the fix.
    "벤치 60kg 3세트 못 끝냈고 스쿼트 80kg 5세트는 못 했어",
    "친구는 벤치 60kg 3세트 끝냈고 나는 스쿼트 80kg 5세트 못 했어",
    "벤치 60kg 3세트는 안 했고 스쿼트 80kg 5세트는 포기했다가 다시 했는데 결국 못 했어",
    "벤치 60kg 3세트를 스쿼트 대신 했다가 취소",
    "스쿼트 80kg 5세트 할 거고 오늘은 벤치 60kg 3세트",
    "스쿼트 80kg 5세트 할 예정 오늘 벤치 60kg 3세트",
    "벤치 60kg 3세트 완료 후 스쿼트 80kg 5세트 할 예정",
])
def test_nothing_is_recorded_when_neither_lift_was_done(model, offline, text):
    assert offline(text) == []
    assert model(text, BENCH, SQUAT) == []


@pytest.mark.parametrize("text, done, other", [
    ("벤치 60kg 3세트 함 스쿼트는 내일 80kg 5세트 할 예정", BENCH, SQUAT),
    ("벤치 60kg 3세트 했고 친구는 스쿼트 80kg 5세트 끝냈어", BENCH, SQUAT),
    ("덤벨 벤치프레스 20kg 3세트를 바벨 벤치프레스 대신 했어", ("덤벨 벤치프레스", 20, 3, None), ("바벨 벤치프레스", 60, 3, None)),
])
def test_only_the_finished_one_of_two_lifts_is_kept(model, offline, text, done, other):
    assert offline(text) == [done]
    assert model(text, other, done) == [done]


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 끝냈고 스쿼트 80kg 5세트 했어",
    "벤치 60kg 3세트 했고 스쿼트 80kg 5세트 마쳤어",
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 했고 내일은 휴식",
])
def test_two_finished_lifts_are_both_kept(model, offline, text):
    assert offline(text) == [BENCH, SQUAT]
    assert model(text, BENCH, SQUAT) == [BENCH, SQUAT]
