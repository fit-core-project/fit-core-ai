"""A target that was not finished is not a completed amount; what was done around it stays. All logs are synthetic."""
import json

import pytest

from engines.quicklog import nlp_engine

BENCH = ("벤치", 60, 3, None)


def _squat(sets, load=None):
    return ("스쿼트", load, sets, None)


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
    "스쿼트 5세트 못 끝냈어",
    "스쿼트 5세트 못끝냈어",
    "스쿼트 5세트를 다 못 끝냈어",
    "스쿼트 5세트는 못 끝냈습니다",
    "스쿼트 5세트 못 끝냄",
    "스쿼트 5세트 못 마쳤어",
    "스쿼트 5세트 못 채웠어",
    "스쿼트 5세트 아직 안 끝냈어",
    "스쿼트 5세트 못 끝낸 채 집에 왔어",
    # Said of the lift before it.
    "스쿼트 5세트 하다가 못 끝냈어",
    "스쿼트 5세트 시작했는데 힘들어서 못 끝냈어",
    "스쿼트 5세트. 결국 못 끝냈어.",
    # Resumed or left for later, but never said to be finished.
    "스쿼트 5세트 못 끝냈어. 다시 했는데 또 못 끝냈어",
    "스쿼트 5세트 못 끝냈고 나머지는 내일 할 거야",
    "스쿼트 5세트 못 끝냈고 나머지는 다 했어",
    "친구는 스쿼트 5세트 끝냈는데 나는 못 끝냈어",
    # Already read this way before.
    "스쿼트 5세트 끝내지 못했어",
])
def test_an_unfinished_target_is_not_recorded(model, offline, text):
    assert offline(text) == []
    assert model(text, _squat(5)) == []


@pytest.mark.parametrize("text", [
    "스쿼트 3세트 하고 5세트는 못 끝냈어",
    "스쿼트 3세트 하고 힘들어서 못 끝냈어",
    "스쿼트 3세트까지 하다가 못 끝냈어",
    "스쿼트 3세트 후 지쳐서 못 끝냈어",
    "스쿼트 5세트 중 3세트만 하고 못 끝냈어",
    "스쿼트 5세트 못 끝냈고 3세트만 했어",
    "스쿼트 5세트 못 끝냈어. 3세트까지는 했어",
    "스쿼트 5세트 못 끝내서 3세트만 했어",
    "스쿼트 5세트 못 끝낼 것 같아서 3세트만 했어",
    "스쿼트 5세트 하다가 못 끝냈지만 3세트는 했어",
    "스쿼트 5세트 못 채우고 3세트에서 멈췄어",
    "스쿼트 5세트 하다가 3세트에서 멈췄어",
])
def test_the_count_reached_before_stopping_is_kept(model, offline, text):
    assert offline(text) == [_squat(3)]
    assert model(text, _squat(3)) == [_squat(3)]


@pytest.mark.parametrize("text", [
    "스쿼트 3세트 하고 5세트는 못 끝냈어",
    "스쿼트 5세트 못 끝냈고 3세트만 했어",
    "스쿼트 5세트 하다가 못 끝냈지만 3세트는 했어",
])
def test_a_model_may_not_report_the_target_instead_of_the_count_reached(model, text):
    assert model(text, _squat(5)) == [_squat(3)]
    assert model(text, _squat(3), _squat(5)) == [_squat(3)]


def test_an_unfinished_heavier_attempt_does_not_change_the_finished_one(model, offline):
    text = "스쿼트 80kg 3세트 하고 100kg 5세트는 못 끝냈어"
    assert offline(text) == [_squat(3, 80)]
    assert model(text, _squat(3, 80), _squat(5, 100)) == [_squat(3, 80)]
    assert model(text, _squat(5, 100)) == [_squat(3, 80)]


def test_a_load_that_was_only_given_with_the_target_is_not_taken_from_the_model(model):
    text = "스쿼트 80kg 5세트 못 끝냈고 3세트만 했어"
    assert model(text, _squat(3, 80)) == [_squat(3, 80)]


@pytest.mark.parametrize("text, sets", [
    ("스쿼트 5세트 못 끝냈다가 다시 해서 끝냈어", 5),
    ("스쿼트 5세트 못 끝냈는데 저녁에 다시 해서 다 끝냈어", 5),
    ("스쿼트 5세트 못 끝냈어. 나중에 이어서 마쳤어", 5),
    ("스쿼트 5세트 못 끝냈는데 다시 5세트 마쳤어", 5),
    ("스쿼트 5세트 못 끝냈다가 남은 2세트 마저 끝냈어", 5),
    ("스쿼트 5세트 하다가 못 끝냈는데 다시 해서 끝냈어", 5),
    ("어제 못 끝낸 스쿼트 5세트 오늘 끝냈어", 5),
    ("스쿼트 5세트 못 끝낼 뻔했는데 결국 끝냈어", 5),
    ("스쿼트 5세트 못 끝냈다가 다시 3세트만 했어", 3),
])
def test_a_target_that_was_finished_later_is_recorded(model, offline, text, sets):
    assert offline(text) == [_squat(sets)]
    assert model(text, _squat(sets)) == [_squat(sets)]


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 했고 스쿼트 5세트는 못 끝냈어",
    "벤치 60kg 3세트 완료 스쿼트 5세트 못 끝냈어",
    "벤치 60kg 3세트 후 스쿼트 5세트 못 끝냈어",
    "벤치 60kg 3세트 스쿼트 5세트는 못 끝냈어",
    "벤치 60kg 3세트 스쿼트는 5세트 다 못 끝냈어",
    "스쿼트 5세트 못 끝냈고 벤치 60kg 3세트 했어",
    "스쿼트 5세트 못 끝냈어 벤치 60kg 3세트 끝냈어",
    "스쿼트 5세트 못 채우고 벤치 60kg 3세트 했어",
    "스쿼트 5세트 못 끝내서 아쉽지만 벤치 60kg 3세트 했어",
])
def test_a_finished_lift_next_to_an_unfinished_one_is_kept(model, offline, text):
    assert offline(text) == [BENCH]
    assert model(text, BENCH, _squat(5)) == [BENCH]
    assert model(text, _squat(5), BENCH) == [BENCH]


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트, 운동은 다 못 끝냈어",
    "벤치 60kg 3세트 벨트 못 채우고 했어",
    "벤치 60kg 3세트 30분 동안 끝냈어",
])
def test_words_about_something_else_do_not_take_back_a_lift(model, offline, text):
    assert offline(text) == [BENCH]
    assert model(text, BENCH) == [BENCH]


# Found while trying to break the first version of the fix.
def test_sets_finished_after_an_unfinished_target_are_not_replaced_by_the_earlier_count(model, offline):
    text = "스쿼트 3세트 하고 5세트는 못 끝냈어. 저녁에 다시 해서 5세트 끝냈어"
    assert offline(text) == [_squat(3), _squat(5)]
    assert model(text, _squat(5)) == [_squat(5)]
    assert model("스쿼트 3세트 하고 5세트는 못 끝냈어. 저녁에 다시 해서 끝냈어", _squat(5)) == [_squat(5)]


@pytest.mark.parametrize("text, done", [
    ("스쿼트 3세트 하고 5세트는 못 끝냈어, 벤치 60kg 3세트 했어", [_squat(3), BENCH]),
    ("벤치 60kg 3세트 했고 스쿼트 5세트 하다가 3세트에서 멈췄어", [BENCH, _squat(3)]),
    ("벤치 60kg 3세트 했고 스쿼트 5세트 하다가 못 끝냈어", [BENCH]),
    ("벤치 60kg 3세트, 스쿼트 힘들어서 못 끝냈어", [BENCH]),
    ("스쿼트 5세트 못 끝냈고 벤치 60kg 3세트 했어. 다시 해서 끝냈어", [BENCH]),
    # As with "못 했어": "도" covers both lifts.
    ("벤치 60kg 3세트 스쿼트도 못 끝냈어", []),
])
def test_each_lift_is_judged_by_its_own_outcome(model, offline, text, done):
    assert offline(text) == done
    assert model(text, *done) == done
    if _squat(3) not in done:
        assert model(text, BENCH, _squat(5)) == done


def test_a_finished_lift_without_numbers_gets_none(model, offline):
    text, bench = "스쿼트 못 끝냈고 벤치 했어", ("벤치", None, None, None)
    assert offline(text) == []
    assert model(text, ("스쿼트", None, None, None), bench) == [bench]
