"""Refused, planned or corrected lifts that share a sentence with a lift that was really done."""
import json

import pytest

from engines.quicklog import nlp_engine


@pytest.fixture
def model(monkeypatch):
    def parse(text, *names):
        class Model:
            def with_structured_output(self, schema):
                return self

            def invoke(self, data):
                return {"workout_logs": [{"exercise_name": name, "sets": 3} for name in names],
                        "diet_logs": [], "overall_summary": "모델 요약"}

        monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
        records = json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]
        return [record["exercise_name"] for record in records]
    return parse


@pytest.fixture
def offline(monkeypatch):
    def down(*args, **kwargs):
        raise TimeoutError()

    def parse(text):
        monkeypatch.setattr(nlp_engine, "get_llm", down)
        records = json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]
        return [(r["exercise_name"], r["weight_kg"], r["sets"], r["reps"]) for r in records]
    return parse


@pytest.mark.parametrize("text, dropped, kept", [
    # Corrected to another lift.
    ("벤치 60kg 3세트가 아니었고 스쿼트 80kg 5세트 했어", "벤치", ("스쿼트", 80, 5, None)),
    ("벤치 60kg 3세트가 아니었어. 스쿼트 80kg 5세트였어", "벤치", ("스쿼트", 80, 5, None)),
    ("벤치 60kg 3세트 아니다 스쿼트 80kg 5세트 했어", "벤치", ("스쿼트", 80, 5, None)),
    ("벤치가 아니었고 스쿼트 80kg 5회 5세트 했어", "벤치", ("스쿼트", 80, 5, 5)),
    ("벤치가 아닌 스쿼트 80kg 5회 5세트 했어", "벤치", ("스쿼트", 80, 5, 5)),
    ("오늘은 런지 아닌 데드리프트 100kg 5회 3세트", "런지", ("데드리프트", 100, 3, 5)),
    ("벤치 60kg 3세트 아님, 스쿼트 80kg 5세트", "벤치", ("스쿼트", 80, 5, None)),
    ("벤치 60kg 5세트가 아니었어. 4세트 스쿼트 했어", "벤치", ("스쿼트", None, 4, None)),
    # Not possible, so another lift took its place.
    ("스쿼트 80kg 5세트 할 수 없어서 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 5세트는 할 수 없었고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("데드리프트는 허리 아파서 할수없어서 풀업 10회 4세트", "데드리프트", ("풀업", None, 4, 10)),
    # Planned, then exchanged.
    ("스쿼트 5세트 하려던 걸 벤치 60kg 3세트로 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("데드리프트 하려던 거 시간이 없어서 풀업 10회 4세트 했어", "데드리프트", ("풀업", None, 4, 10)),
    ("스쿼트 5세트를 벤치 60kg 3세트로 바꿨어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트를 런지 20회 3세트로 대체했어", "스쿼트", ("런지", None, 3, 20)),
    ("스쿼트 5세트를 벤치 67.5kg 3세트로 변경했어", "스쿼트", ("벤치", 67.5, 3, None)),
    # Only thought about.
    ("벤치 60kg 3세트 했고 스쿼트 5세트는 생각만 했어", "스쿼트", ("벤치", 60, 3, None)),
])
def test_only_the_lift_that_happened_is_recorded(model, offline, text, dropped, kept):
    assert offline(text) == [kept]
    assert model(text, dropped, kept[0]) == [kept[0]]


@pytest.mark.parametrize("text, expected", [
    ("스쿼트 60kg 5세트가 아닌 4세트 했어", ("스쿼트", 60, 4, None)),
    ("스쿼트 60kg 5세트가 아니었어. 4세트였어", ("스쿼트", 60, 4, None)),
    ("스쿼트 60kg 5세트가 아니었고 실제로는 4세트 했어", ("스쿼트", 60, 4, None)),
])
def test_a_corrected_count_keeps_the_lift(model, offline, text, expected):
    assert offline(text) == [expected]
    assert model(text, expected[0]) == [expected[0]]


def test_a_correction_in_other_units_keeps_the_lift(model):
    assert model("벤치 60kg 10회 5세트가 아니었어. 8회 4세트였어", "벤치") == ["벤치"]


def test_a_later_impossibility_takes_back_only_an_unfinished_lift(model, offline):
    text = "풀업 5회 3세트, 어깨가 아파서 할 수 없었어"
    assert offline(text) == []
    assert model(text, "풀업") == []
    text = "풀업 5회 3세트 했고, 어깨가 아파서 스쿼트는 할 수 없었어"
    assert offline(text) == [("풀업", None, 3, 5)]
    assert model(text, "풀업", "스쿼트") == ["풀업"]


@pytest.mark.parametrize("remark", [
    "3세트 쉬운 건 아니었어",
    "3세트 무리가 아니었어",
    "정석이 아닌 자세로 3세트 했어",
    "3세트밖에 할 수 없었어",
    "3세트 이상은 할 수 없었어",
    "3세트 제대로 할 수 없었어",
    "3세트 하고 더 할 수 없었어",
    "3세트, 더 이상 할 수 없었어",
    "하려던 걸 힘들어서 3세트만 했어",
])
def test_similar_wording_about_a_finished_lift_is_not_a_refusal(model, offline, remark):
    text = f"벤치 60kg 10회 {remark}"
    assert offline(text) == [("벤치", 60, 3, 10)]
    assert model(text, "벤치") == ["벤치"]


@pytest.mark.parametrize("text, name", [
    ("더는 할 수 없을 때까지 푸시업 20회 3세트 했어", "푸시업"),
    ("벤치 그립을 좁게 60kg 3세트로 바꿨어", "벤치"),
    ("스쿼트 80kg 5세트를 60kg 3세트로 바꿨어", "스쿼트"),
    ("스쿼트 5세트를 무게 80kg 3세트로 바꿨어", "스쿼트"),
    ("스쿼트를 무게 80kg 3세트로 바꿨어", "스쿼트"),
    ("벤치 3세트는 자극 생각만 하면서 했어", "벤치"),
    ("푸시업 장난이 아니었어, 20회 3세트", "푸시업"),
])
def test_adjusting_or_describing_a_lift_does_not_remove_it(model, text, name):
    assert model(text, name) == [name]


@pytest.mark.parametrize("text", [
    "벤치 60kg 10회 3세트 하려던 거 완료하고 스쿼트 80kg 5세트 했어",
    "벤치 60kg 3세트, 실패가 한두 번이 아니었지만 스쿼트 80kg 5세트 했어",
    "벤치 60kg 3세트 더 할 수 없어서 마무리, 스쿼트 80kg 5세트",
    "벤치 60kg 3세트, 최고 기록이 아니었지만 스쿼트 80kg 5세트도 했어",
])
def test_two_finished_lifts_both_stay(model, text):
    assert model(text, "벤치", "스쿼트") == ["벤치", "스쿼트"]
