import json

import pytest

from engines.quicklog import nlp_engine


@pytest.fixture
def offline(monkeypatch):
    def down(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(nlp_engine, "get_llm", down)
    return lambda text: json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]


@pytest.mark.parametrize("text, expected", [
    ("오늘 벤치프레스 67.5kg 3세트 8회, 스쿼트 80kg 5회 5세트",
     [("벤치프레스", 67.5, 3, 8), ("스쿼트", 80, 5, 5)]),
    ("랫 풀다운 40키로 12회씩 3세트 하고 푸시업 15회 2세트",
     [("랫 풀다운", 40, 3, 12), ("푸시업", None, 2, 15)]),
    ("bench press 75 kg 4 sets of 6 reps and squat 90kg 3x5",
     [("bench press", 75, 4, 6), ("squat", 90, 3, 5)]),
    ("데드리프트 100kg 5회 × 3세트\n풀업 4세트",
     [("데드리프트", 100, 3, 5), ("풀업", None, 4, None)]),
    ("스쿼트 80kg 5회 3세트는 못 했고 벤치 60kg 8회 2세트만 했어", [("벤치", 60, 2, 8)]),
    ("내일 스쿼트 5세트 할 예정", []),
    ("오늘 체중 72kg, 닭가슴살 200g 먹음", []),
    ("벤치 3세트, 스쿼트 10회", [("벤치", None, 3, None), ("스쿼트", None, None, 10)]),
])
def test_no_model_preserves_per_exercise_units_and_missing_values(offline, text, expected):
    result = offline(text)
    assert [(item["exercise_name"], item["weight_kg"], item["sets"], item["reps"])
            for item in result] == expected


def test_nano_does_not_add_negative_sets_or_invent_missing_load(monkeypatch):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, data):
            return {"workout_logs": [{"exercise_name": "벤치", "weight_kg": 60, "sets": -1, "reps": 10}],
                    "diet_logs": [], "overall_summary": "잘못된 기록"}

    monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
    result = json.loads(nlp_engine.parse_natural_language_log("벤치 10회 3세트"))
    assert result["workout_logs"] == [{"exercise_name": "벤치", "weight_kg": None, "reps": 10, "sets": 3}]

@pytest.mark.parametrize("text, name, expected", [
    ("피곤해서 스쿼트 4세트 취소", "스쿼트", []),
    ("벤치프레스 4세트 할까?", "벤치프레스", []),
    ("풀업 4세트 하지 않았어요", "풀업", []),
    ("스쿼트 4세트는 내일로 미룸", "스쿼트", []),
    ("벤치프레스 4세트", "바벨 벤치프레스", ["벤치프레스"]),
    ("덤벨 벤치프레스 4세트", "덤벨 벤치프레스", ["덤벨 벤치프레스"]),
    ("스쿼트는 취소, 풀업 4세트 진행", "풀업", ["풀업"]),
])
def test_model_keeps_only_observed_movements(monkeypatch, text, name, expected):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, data):
            return {"workout_logs": [{"exercise_name": name, "sets": 4}],
                    "diet_logs": [], "overall_summary": "기록"}
    monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
    result = json.loads(nlp_engine.parse_natural_language_log(text))
    assert [record["exercise_name"] for record in result["workout_logs"]] == expected


@pytest.mark.parametrize("text", [
    "오늘 랫풀다운 3세트는 취소", "등 운동 4세트 하지 않음", "벤치프레스 2세트 할까?",
    "내일로 미룬 운동, 스쿼트 3세트도 패스", "did not do squats 5x5",
])
def test_no_model_excludes_skipped_workouts(offline, text):
    assert offline(text) == []
