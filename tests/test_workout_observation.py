"""Synthetic workout logs checked only through the public quicklog entrypoint."""
import json

import pytest

from engines.quicklog import nlp_engine


@pytest.fixture
def model(monkeypatch):
    def parse(text, *names, summary="모델 요약"):
        class Model:
            def with_structured_output(self, schema):
                return self

            def invoke(self, data):
                return {"workout_logs": [{"exercise_name": name, "sets": 3} for name in names],
                        "diet_logs": [], "overall_summary": summary}

        monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
        return json.loads(nlp_engine.parse_natural_language_log(text))
    return parse


@pytest.fixture
def offline(monkeypatch):
    def down(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(nlp_engine, "get_llm", down)

    def parse(text):
        records = json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]
        return [(r["exercise_name"], r["weight_kg"], r["sets"], r["reps"]) for r in records]
    return parse


def _names(payload):
    return [record["exercise_name"] for record in payload["workout_logs"]]


@pytest.mark.parametrize("text, reported, expected", [
    ("벤치프레스 60kg 10회 3세트", "벤치프레스 (바벨)", "벤치프레스"),
    ("레그프레스 100kg 10회 3세트", "레그프레스 머신", "레그프레스"),
    ("체스트프레스 40kg 12회 3세트", "해머스트렝스 체스트프레스", "체스트프레스"),
    ("체스트프레스 머신 40kg 12회", "머신 해머스트렝스 체스트프레스", "머신 체스트프레스"),
    ("벤치 60kg 10회 3세트", "바벨 벤치프레스", "벤치프레스"),
    ("푸쉬업 20회 3세트", "맨몸 푸쉬업", "푸쉬업"),
    ("덤벨 말고 바벨로 벤치프레스 60kg 3세트", "덤벨 벤치프레스", "벤치프레스"),
    ("벤치프레스 40kg 15회, 허리 통증으로 가볍게", "벤치프레스 (허리 통증으로 가볍게)", "벤치프레스"),
    ("벤치프레스 허리 통증으로 가볍게 40kg 15회", "벤치프레스 (허리 통증으로 가볍게)", "벤치프레스"),
])
def test_unstated_equipment_brand_and_notes_are_removed(model, text, reported, expected):
    assert _names(model(text, reported)) == [expected]


@pytest.mark.parametrize("text, reported, expected", [
    ("맨몸 스쿼트 20회 3세트", "맨몸 스쿼트", "맨몸 스쿼트"),
    ("맨몸 스쿼트 20회 3세트", "스쿼트", "맨몸 스쿼트"),
    ("스미스 머신 스쿼트 60kg 10회", "스미스머신 스쿼트", "스미스머신 스쿼트"),
    ("벤치프레스(덤벨) 20kg 10회", "벤치프레스 (덤벨)", "벤치프레스 (덤벨)"),
    ("벤치프레스 덤벨로 20kg 10회 3세트", "덤벨 벤치프레스", "덤벨 벤치프레스"),
    ("DB bench press 20kg 10 reps", "dumbbell bench press", "dumbbell bench press"),
    ("해머스트렝스 체스트프레스 40kg 12회", "해머스트렝스 체스트프레스", "해머스트렝스 체스트프레스"),
    ("케이블 크로스오버 15kg 12회", "케이블 크로스오버", "케이블 크로스오버"),
    ("랫풀다운 와이드그립 40kg 12회", "랫풀다운 (와이드그립)", "랫풀다운 (와이드그립)"),
    ("벤치 60kg 10회", "벤치 프레스", "벤치 프레스"),
    ("오늘은 덤벨만 썼다. 벤치프레스 10회 3세트", "덤벨 벤치프레스", "덤벨 벤치프레스"),
    ("벤치프레스 바벨 대신 덤벨로 20kg 10회 3세트", "덤벨 벤치프레스", "덤벨 벤치프레스"),
    ("런지 20회 3세트, 덤벨 10kg씩 들고 했어", "덤벨 런지", "덤벨 런지"),
    ("무릎 대고 푸쉬업 15회 3세트", "무릎 대고 푸쉬업", "무릎 대고 푸쉬업"),
])
def test_stated_equipment_and_exact_names_survive(model, text, reported, expected):
    assert _names(model(text, reported)) == [expected]


@pytest.mark.parametrize("text, reported, expected", [
    ("덤벨 컬 10kg 12회 3세트, 벤치프레스 60kg 10회 3세트",
     ["덤벨 컬", "덤벨 벤치프레스"], ["덤벨 컬", "벤치프레스"]),
    ("벤치프레스 60kg 10회 3세트, 인클라인 벤치 40kg 10회 3세트",
     ["벤치프레스", "인클라인 벤치프레스"], ["벤치프레스", "인클라인 벤치프레스"]),
    ("벤치 60kg 8회 3세트, 벤치프레스 덤벨 20kg 12회 3세트",
     ["벤치프레스", "덤벨 벤치프레스"], ["벤치프레스", "덤벨 벤치프레스"]),
])
def test_names_are_not_mixed_between_movements(model, text, reported, expected):
    assert _names(model(text, *reported)) == expected


@pytest.mark.parametrize("text, reported, expected", [
    ("스쿼트는 못 했지만 벤치 60kg 8회 2세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 안 하고 벤치 60kg 10회 3세트", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트는 취소. 벤치 60kg 10회 3세트", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 대신에 벤치 60kg 3세트 했다", ["스쿼트", "벤치"], ["벤치"]),
    ("벤치가 아니라 스쿼트 5세트 했다", ["벤치", "스쿼트"], ["스쿼트"]),
    ("스쿼트 건너뛰고 벤치 60kg 3세트", ["바벨 스쿼트", "벤치"], ["벤치"]),
    ("벤치는 취소, 풀업 10회 4세트", ["벤치프레스", "풀업"], ["풀업"]),
    ("스쿼트 취소, 핵스쿼트 100kg 10회 3세트", ["스쿼트", "핵스쿼트"], ["핵스쿼트"]),
    ("숄더 프레스는 취소, 레그 프레스 10회 3세트", ["숄더프레스", "레그프레스"], ["레그프레스"]),
    ("인클라인 벤치프레스는 취소, 벤치프레스 3세트", ["인클라인 벤치프레스", "벤치프레스"], ["벤치프레스"]),
    ("덤벨 벤치프레스는 취소, 벤치프레스 3세트", ["덤벨 벤치프레스", "벤치프레스"], ["벤치프레스"]),
    ("skipped squats but did bench press 60kg 3x8", ["squats", "bench press"], ["bench press"]),
    ("벤치 60kg 10회 3세트, 스쿼트랑 런지 둘 다 못 했다", ["벤치", "스쿼트"], ["벤치"]),
    ("벤치 60kg 10회 3세트, 하체 전부 스킵", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트, 플라이 힘들어서 패스", ["벤치", "플라이"], ["벤치"]),
    ("벤치 60kg 10회 3세트 했어 스쿼트는 못 했어", ["벤치", "스쿼트"], ["벤치"]),
    ("숄더 프레스는 취소, 밴치 60kg 10회 3세트", ["벤치프레스"], ["벤치프레스"]),
    ("RDL 80kg 8회 3세트, 컨벤셔널 데드리프트는 안 함", ["루마니안 데드리프트"], ["루마니안 데드리프트"]),
    ("벤치 60kg 10회 3세트 하고 좀 쉬었다 스쿼트 80kg 5회 5세트", ["벤치", "스쿼트"], ["벤치", "스쿼트"]),
])
def test_refusal_removes_only_its_own_movement(model, text, reported, expected):
    assert _names(model(text, *reported)) == expected


@pytest.mark.parametrize("text, reported", [
    ("벤치 3세트 하고 싶다", ["벤치"]),
    ("스쿼트 5세트 해야지", ["스쿼트"]),
    ("스쿼트 5세트 할게요", ["스쿼트"]),
    ("스쿼트 5세트 하기로 했다", ["스쿼트"]),
    ("내일 스쿼트 80kg 5회, 벤치 60kg 8회", ["스쿼트", "벤치"]),
    ("내일 스쿼트 할 예정, 80kg 5회 5세트", ["스쿼트"]),
    ("스쿼트 80kg 5회, 취소", ["스쿼트"]),
    ("스쿼트 4세트 피곤했는데 결국 못 했다", ["스쿼트"]),
    ("벤치 3세트, 스쿼트 4세트 모두 취소", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트는 쉬었어", ["벤치"]),
])
def test_plans_and_retractions_are_not_records(model, text, reported):
    assert _names(model(text, *reported)) == []


@pytest.mark.parametrize("text, reported", [
    ("벤치 60kg 10회 3세트, 세트 사이 2분 쉬었어", "벤치"),
    ("벤치 60kg 10회 3세트 하면서 90초씩 쉬었어", "벤치"),
    ("쉬는 날인데 벤치 60kg 10회 3세트 했어", "벤치"),
    ("쉬지 않고 버피 20회 3세트", "버피"),
    ("포기하지 않고 스쿼트 5세트 했다", "스쿼트"),
    ("스쿼트 80kg 5회 5세트를 30분 동안 했어", "스쿼트"),
    ("벤치 60kg 10회 3세트 힘들지 않았다", "벤치"),
    ("계획대로 벤치 60kg 10회 3세트 완료", "벤치"),
    ("증량하려고 벤치 60kg 5세트 했다", "벤치"),
    ("메디신볼 체스트 패스 10회 3세트", "메디신볼 체스트 패스"),
    ("벤치 5세트 하려고 했는데 3세트만 했어", "벤치"),
    ("벤치 5세트 할까 하다가 3세트만 했어", "벤치"),
    ("벤치 60kg 8회 2세트밖에 못 했어", "벤치"),
    ("벤치 60kg 10회 3세트 다음엔 65kg 해야지", "벤치"),
    ("어제 못한 스쿼트 80kg 5회 5세트 완료", "스쿼트"),
    ("벤치프레스 봉 제외 40kg 10회 3세트", "벤치프레스"),
    ("스쿼트 100kg 포기하고 80kg 5회 5세트", "스쿼트"),
])
def test_completed_work_is_not_mistaken_for_a_refusal(model, text, reported):
    assert _names(model(text, reported)) == [reported]


def test_changed_records_do_not_keep_the_model_summary(model):
    payload = model("벤치프레스 40kg 15회, 허리 통증으로 가볍게", "벤치프레스 (허리 통증으로 가볍게)",
                    summary="허리 통증이 있는 상태로 운동했습니다.")
    assert "허리" not in json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize("text, expected", [
    ("3세트 벤치프레스 60kg 10회, 5세트 스쿼트 80kg 5회", [("벤치프레스", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("3세트 스쿼트하고 4세트 벤치프레스 했어", [("스쿼트", None, 3, None), ("벤치프레스", None, 4, None)]),
    ("10회씩 3세트 푸시업", [("푸시업", None, 3, 10)]),
    ("맨몸 스쿼트 20회 3세트", [("맨몸 스쿼트", None, 3, 20)]),
])
def test_sets_before_the_movement_stay_with_it(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("스쿼트는 안 하고 벤치 60kg 8회 2세트 했어", [("벤치", 60, 2, 8)]),
    ("스쿼트 4세트 못하고 벤치 60kg 3세트", [("벤치", 60, 3, None)]),
    ("스쿼트 취소. 벤치 60kg 8회 2세트", [("벤치", 60, 2, 8)]),
    ("벤치 3세트 하고 싶다", []),
    ("벤치 60kg 10회 5세트 중 3세트만 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 5세트 아니 4세트 했어", [("벤치", 60, 4, None)]),
    ("벤치 5세트 아니 스쿼트 4세트 했어", [("스쿼트", None, 4, None)]),
    ("스쿼트 5세트 하려다 힘들어서 3세트만 했어", [("스쿼트", None, 3, None)]),
    ("벤치 60kg 10회 3세트 하고 2분 쉬었다가 스쿼트 80kg 5회 5세트",
     [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치프레스\n60kg 10회\n65kg 8회", [("벤치프레스", 60, None, 10), ("벤치프레스", 65, None, 8)]),
    ("벤치 60kg 10회, 3세트", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 8회 2세트밖에 못 했어", [("벤치", 60, 2, 8)]),
    ("벤치 60kg 10회 3세트 다음엔 65kg 해야지", [("벤치", 60, 3, 10)]),
    ("스쿼트 100kg 포기하고 80kg 5회 5세트", [("스쿼트", 80, 5, 5)]),
    ("스쿼트 80kg 5회 3세트, 90kg 3회도 성공했어", [("스쿼트", 80, 3, 5), ("스쿼트", 90, None, 3)]),
    ("벤치프레스는 바벨 대신 덤벨로 20kg 10회 3세트", [("덤벨 벤치프레스", 20, 3, 10)]),
    ("런지 20회 3세트, 덤벨 10kg씩 들고 했어", [("덤벨 런지", 10, 3, 20)]),
    ("플랭크 3세트, 덤벨 20kg 스쿼트 10회", [("플랭크", None, 3, None), ("덤벨 스쿼트", 20, None, 10)]),
])
def test_fallback_scopes_refusals_rests_and_revisions(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("허리 수술 후 벤치 60kg 10회 3세트", [("벤치", 60, 3, 10)]),
    ("회사 근처 헬스장에서 스쿼트 80kg 5회 5세트", [("스쿼트", 80, 5, 5)]),
    ("벤치프레스 허리 통증으로 가볍게 40kg 15회", [("벤치프레스", 40, None, 15)]),
    ("스미스 머신에서 스쿼트 60kg 10회", [("스미스 머신에서 스쿼트", 60, None, 10)]),
    ("오늘 72kg", []),
    ("비타민 챙김, 2번 산책", []),
])
def test_fallback_name_excludes_personal_context(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("suffix", [
    "결국 오늘은 운동 안 했어",
    "몸이 안 좋아서 그냥 쉬었어",
    "오늘은 전혀 하지 못했다",
    "그냥 다음으로 미뤘어",
])
def test_retraction_with_no_new_movement_reaches_back(model, offline, suffix):
    text = "풀업 5회씩 3세트, " + suffix
    assert _names(model(text, "풀업")) == []
    assert offline(text) == []


def test_another_movement_and_rest_do_not_cancel_a_completed_set(model):
    assert _names(model("풀업 5회 3세트 했고, 오늘은 스쿼트 안 했어", "풀업", "스쿼트")) == ["풀업"]
    assert _names(model("풀업 3세트 완료, 잠깐 쉬었어", "풀업")) == ["풀업"]


@pytest.mark.parametrize("adverb", ["아직", "아직도", "여전히", "현재까지", "실제로는", "전혀"])
def test_unperformed_recommendation_or_intention_is_not_a_record(model, offline, adverb):
    text = f"런지 12회 2세트 추천 받았는데 {adverb} 안 했어"
    assert _names(model(text, "런지")) == []
    assert offline(text) == []


def test_a_later_denial_keeps_completed_work_but_not_the_suggestion(model, offline):
    text = "풀업 3세트 완료. 버피 8회 추천 받았는데 아직 못 했어"
    assert _names(model(text, "풀업", "버피")) == ["풀업"]
    assert offline(text) == [("풀업", None, 3, None)]
