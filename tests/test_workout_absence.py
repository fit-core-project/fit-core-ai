"""Lifts that were not done by the user, and done lifts next to a denial of something else. All logs are synthetic."""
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
    # Done by somebody else.
    ("친구는 스쿼트 100kg 5세트 했고 나는 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("트레이너가 데드리프트 80kg 5회 3세트 시범 보여줬고 나는 풀업 10회 3세트 했어", "데드리프트", ("풀업", None, 3, 10)),
    ("남편은 데드리프트 120kg 3세트, 나는 런지 20회 3세트", "데드리프트", ("런지", None, 3, 20)),
    ("벤치 60kg 3세트 했어. 옆 사람은 스쿼트 140kg 5세트 하더라", "스쿼트", ("벤치", 60, 3, None)),
    ("친구가 스쿼트 100kg 5세트 하는 동안 나는 런지 20회 3세트 했어", "스쿼트", ("런지", None, 3, 20)),
    ("풀업 8회 4세트 했고 동생은 레그 프레스 90kg 10회 3세트 했대", "레그 프레스", ("풀업", None, 4, 8)),
    ("언니가 루마니안 데드리프트 50kg 10회 했고 저는 랫풀다운 35kg 12회 3세트 했어요", "루마니안 데드리프트",
     ("랫풀다운", 35, 3, 12)),
    # Hypothetical.
    ("시간이 있었으면 스쿼트 80kg 5세트 했을 텐데 벤치 60kg 3세트만 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("컨디션 좋았다면 데드리프트 100kg 3세트 했을 거야. 풀업 10회 3세트 했어", "데드리프트", ("풀업", None, 3, 10)),
    ("스쿼트 80kg 5세트 했더라면 좋았을 텐데. 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트 할 뻔했지만 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("만약 스쿼트 80kg 5세트 하면 어떨까? 오늘은 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    # Postponed.
    ("스쿼트 80kg 5세트는 연기했고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트는 다음으로 넘기고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("벤치 60kg 3세트 했고 불가리안 스플릿 스쿼트 12회 3세트는 내일로 넘겼어", "불가리안 스플릿 스쿼트",
     ("벤치", 60, 3, None)),
    # Given up or never started.
    ("스쿼트 80kg 5세트는 그만두고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트는 무릎이 아파서 관뒀고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("런지 20회 3세트는 접고 딥스 12회 4세트 했어", "런지", ("딥스", None, 4, 12)),
    ("스쿼트 80kg 5세트는 손도 못 댔고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트 한 적 없어. 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    # Taken back.
    ("스쿼트 80kg 5세트는 지워줘. 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트 기록은 삭제해 줘, 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트 했다는 건 거짓말이고 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
    ("스쿼트 80kg 5세트 했다고 착각했는데 벤치 60kg 3세트 했어", "스쿼트", ("벤치", 60, 3, None)),
])
def test_a_lift_the_user_did_not_do_is_dropped_next_to_one_that_was_done(model, offline, text, dropped, kept):
    assert offline(text) == [kept]
    assert model(text, dropped, kept[0]) == [kept[0]]


@pytest.mark.parametrize("text, expected", [
    ("친구는 스쿼트 100kg 5세트 했고 나는 60kg 3세트 했어", ("스쿼트", 60, 3, None)),
    ("스쿼트 100kg 5세트는 그만두고 80kg 3세트 했어", ("스쿼트", 80, 3, None)),
])
def test_the_same_lift_keeps_only_the_numbers_of_the_user(model, offline, text, expected):
    assert offline(text) == [expected]
    assert model(text, expected[0]) == [expected[0]]


@pytest.mark.parametrize("text, expected", [
    # Only a higher load is denied.
    ("벤치 60kg 10회 3세트 증량은 안 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 증량하지 않았어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 무게는 올리지 못했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 통증 때문에 무게 증량은 못 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 65kg로 증량은 못 했어", [("벤치", 60, 3, 10)]),
    ("랫풀다운 42.5kg 12회 4세트 중량은 더 늘리지 못했어", [("랫풀다운", 42.5, 4, 12)]),
    ("벤치 증량은 안 하고 60kg 10회 3세트 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 무리하게 증량하지 않고 스쿼트 80kg 5회 5세트 했어", [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 10회 3세트 했고 90kg로 증량은 못 했어", [("벤치", None, 3, 10)]),
    # Only pain is denied.
    ("스쿼트 80kg 5회 5세트 통증은 느끼지 못했어", [("스쿼트", 80, 5, 5)]),
    ("스쿼트 80kg 5회 5세트 하면서 무릎 통증은 전혀 느끼지 못했어", [("스쿼트", 80, 5, 5)]),
    ("스쿼트 80kg 5회 5세트 무릎 불편하지 않았어", [("스쿼트", 80, 5, 5)]),
    ("레그 프레스 120kg 3x12 허리는 뻐근하지 않았어", [("레그 프레스", 120, 3, 12)]),
    # Only the next lift, stretching or gear is denied.
    ("벤치 60kg 10회 3세트 스쿼트는 못 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 덤벨 런지는 무릎이 아파서 못 했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트 스트레칭은 못 했어", [("벤치", 60, 3, 10)]),
    ("스쿼트 80kg 5회 5세트 허리 보호대는 안 했어", [("스쿼트", 80, 5, 5)]),
])
def test_a_denial_of_something_else_keeps_the_finished_lift(model, offline, text, expected):
    names = [record[0] for record in expected]
    assert offline(text) == expected
    assert model(text, *names) == names


@pytest.mark.parametrize("text, reported", [
    # Somebody else is mentioned, but the user did the lift.
    ("트레이너가 시켜서 스쿼트 80kg 5세트 했어", ["스쿼트"]),
    ("친구가 알려준 런지 20회 3세트 했어", ["런지"]),
    ("트레이너가 스쿼트 80kg 5세트 시켜서 했어", ["스쿼트"]),
    ("친구가 벤치 80kg 5회 3세트 보조해줬어", ["벤치"]),
    ("친구가 벤치 80kg 5회 3세트 하는 동안 잡아줬어", ["벤치"]),
    ("트레이너가 스쿼트 80kg 5세트 하는 걸 봐줬어", ["스쿼트"]),
    ("트레이너가 스쿼트 80kg 5세트 했다고 칭찬해줬어", ["스쿼트"]),
    ("친구가 스쿼트 80kg 5세트 했고 나도 했어", ["스쿼트"]),
    ("친구가 스쿼트 80kg 5세트 했어. 나도 똑같이 했어", ["스쿼트"]),
    ("친구가 벤치 60kg 3세트 했는데 나도 같이 했어", ["벤치"]),
    ("트레이너가 풀업 10회 3세트 하더라도 천천히 하래서 했어", ["풀업"]),
    ("트레이너가 런지 20회 3세트 시범 보여줬고 따라 했어", ["런지"]),
    ("트레이너가 스쿼트 80kg 5세트 하고 벤치 60kg 3세트 하래서 했어", ["스쿼트", "벤치"]),
    ("트레이너는 스쿼트 80kg 5세트, 런지 20회 3세트 시켰고 다 했어", ["스쿼트", "런지"]),
    ("친구는 쉬고 나는 벤치 60kg 3세트 했어", ["벤치"]),
    ("나는 벤치 60kg 3세트 친구는 스쿼트 100kg 5세트 했어", ["벤치"]),
    # Stopped after sets that count, or carried on after all.
    ("스쿼트 80kg 3세트 하고 그만뒀어", ["스쿼트"]),
    ("벤치 60kg 3세트에서 그만뒀어", ["벤치"]),
    ("스쿼트 80kg 5세트는 접었다가 다시 했어", ["스쿼트"]),
    ("벤치 60kg 10회 3세트 고비는 넘겼어", ["벤치"]),
    ("벤치 60kg 3세트, 다음으로 넘어가서 로우 50kg 10회 3세트", ["벤치", "로우"]),
    ("스쿼트 80kg 5세트는 내일로 미뤘다가 결국 오늘 5세트 했어", ["스쿼트"]),
    ("스쿼트 100kg 5회 한 적 없었는데 오늘 성공했어", ["스쿼트"]),
    ("스쿼트 100kg 5회 못 할 뻔했지만 성공했어", ["스쿼트"]),
    # A wish or a memory about a lift that was done.
    ("벤치 60kg 3세트 했어. 더 했더라면 좋았을 텐데", ["벤치"]),
    ("벤치 60kg 3세트 했을 때 힘들었어", ["벤치"]),
])
def test_similar_wording_about_a_lift_of_the_user_keeps_it(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported, expected", [
    # Somebody else.
    ("제 여자친구는 힙쓰러스트 60kg 12회 4세트 했고 저는 로우 50kg 10회 3세트 했어요", ["힙쓰러스트", "로우"], ["로우"]),
    ("옆자리 형님이 데드리프트 200kg 3회 하시더라고요. 저는 로우 50kg 12회 3세트 했어요", ["데드리프트", "로우"], ["로우"]),
    ("여동생이 힙쓰러스트 40kg 15회 4세트 하길래 나는 레그컬 25kg 12회 3세트 했어", ["힙쓰러스트", "레그컬"], ["레그컬"]),
    ("엄마는 플랭크 1분 3세트 했고 나는 버피 15회 3세트 했어", ["플랭크", "버피"], ["버피"]),
    ("친구는 스쿼트 100kg 5세트\n나는 벤치 60kg 3세트", ["스쿼트", "벤치"], ["벤치"]),
    ("친구가 스쿼트 100kg 5세트 하는 걸 보고 나는 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("코치님은 벤치 100kg 3회 했고, 저는 스쿼트 60kg 10회 3세트 했습니다", ["벤치", "스쿼트"], ["스쿼트"]),
    ("벤치 60kg 3세트 했고 친구가 스쿼트 80kg 5세트 했어 나는 구경만 했어", ["벤치", "스쿼트"], ["벤치"]),
    ("벤치 60kg 3세트 동생이 런지 20회 3세트 했어", ["벤치", "런지"], ["벤치"]),
    ("친구는 스쿼트 100kg 5세트 했고 나도 스쿼트 80kg 5세트 했어", ["스쿼트"], ["스쿼트"]),
    ("친구는 벤치 80kg 3세트 나는 60kg 3세트 했어", ["벤치"], ["벤치"]),
    ("내가 벤치 60kg 3세트 하고 친구가 스쿼트 100kg 5세트 했어", ["벤치", "스쿼트"], ["벤치"]),
    ("덤벨 로우 22.5kg 10회 4세트 했고 형은 데드리프트 142.5kg 3회 했어", ["덤벨 로우", "데드리프트"], ["덤벨 로우"]),
    ("다른 사람은 없었고 벤치 60kg 3세트 했어", ["벤치"], ["벤치"]),
    # Hypothetical, postponed, given up or taken back.
    ("스쿼트 80kg 5세트 했으면 좋았을 텐데 벤치 60kg 3세트만 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 80kg 5세트 했으면 좋겠지만 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("시간 되면 스쿼트 했을 거야. 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("케이블 플라이 15kg 12회 3세트, 레터럴 레이즈 8kg 15회 4세트는 접었어",
     ["케이블 플라이", "레터럴 레이즈"], ["케이블 플라이"]),
    ("벤치 60kg 3세트 했어. 스쿼트 80kg 5세트, 내일로 넘겼어", ["벤치", "스쿼트"], ["벤치"]),
    ("벤치 60kg 3세트, 회의는 다음 주로 연기했어", ["벤치"], ["벤치"]),
    ("벤치 60kg 3세트 했어. 스쿼트 기록은 지워줘", ["벤치", "스쿼트"], ["벤치"]),
    ("스쿼트 80kg 5세트는 아직이고 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트는 엄두가 안 나서 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 80kg 5세트는 다음 주로 넘기고 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 80kg 5세트, 내일로 미뤘어. 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("스쿼트 80kg 5세트, 다음 주로 연기했어. 벤치 60kg 3세트 했어", ["스쿼트", "벤치"], ["벤치"]),
    ("벤치 60kg 3세트 했고 스쿼트 80kg 5세트는 구경만 했어", ["벤치", "스쿼트"], ["벤치"]),
    # A finished lift next to a denial of another lift, of more load or of pain.
    ("벤치 60kg 10회 3세트 런지는 안 하고 딥스 12회 4세트 했어", ["벤치", "런지", "딥스"], ["벤치", "딥스"]),
    ("벤치 60kg 3세트 함 스쿼트는 못 함", ["벤치", "스쿼트"], ["벤치"]),
    ("벤치 60kg 10회 3세트 완료 런지는 스킵", ["벤치", "런지"], ["벤치"]),
    ("벤치 60kg 10회 3세트 증량은 안 했지만 스쿼트 80kg 5회 5세트는 못 했어", ["벤치", "스쿼트"], ["벤치"]),
    ("스쿼트 80kg 5회 5세트 무릎 통증이 심하지는 않았어", ["스쿼트"], ["스쿼트"]),
    ("스쿼트 80kg 5회 5세트 무리하지는 않았어", ["스쿼트"], ["스쿼트"]),
    ("벤치 60kg 10회 3세트 횟수는 늘리지 못했어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트 기록 갱신은 못 했어", ["벤치"], ["벤치"]),
    ("벤치 10회 3세트 친구가 5kg 빼줘서 편했어", ["벤치"], ["벤치"]),
    ("스쿼트 80kg 5세트 포기하고 싶었지만 끝까지 했어", ["스쿼트"], ["스쿼트"]),
    ("스쿼트 80kg 5세트는 그만두고 싶었지만 끝까지 했어", ["스쿼트"], ["스쿼트"]),
    ("스쿼트 80kg 5세트 포기하지는 않았어", ["스쿼트"], ["스쿼트"]),
    ("스쿼트 80kg 5세트 통증은 느끼지 못했지만 피곤했어", ["스쿼트"], ["스쿼트"]),
    ("벤치 60kg 10회 3세트 통증은 느끼지 못했는데 스쿼트는 통증 때문에 못 했어", ["벤치", "스쿼트"], ["벤치"]),
    ("벤치 60kg 10회 3세트 아직 증량은 못 했어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트 오늘은 증량 안 함", ["벤치"], ["벤치"]),
    ("벤치 60kg 3세트 했다가 증량은 안 하고 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"], ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 함 유산소는 못 함", ["벤치", "유산소"], ["벤치"]),
    # Still nothing was done.
    ("스쿼트 80kg 5세트 포기하고 싶었지만 결국 포기했어", ["스쿼트"], []),
    ("스쿼트 80kg 5세트 통증 때문에 증량은 못 했고 결국 취소", ["스쿼트"], []),
    ("벤치 60kg 10회 3세트 못 했고 통증은 느끼지 못했어", ["벤치"], []),
    ("벤치 60kg 10회 3세트 통증은 느끼지 못했지만 시간이 없어서 못 했어", ["벤치"], []),
    ("벤치 60kg 10회 3세트 불편하지 않아서 취소", ["벤치"], []),
    ("벤치 60kg 3세트 안 함 스쿼트는 못 함", ["벤치", "스쿼트"], []),
    ("벤치 60kg 3세트 하려고 했는데 증량은 못 했어", ["벤치"], []),
    ("내일 벤치 60kg 3세트 스쿼트는 안 하고 런지 20회 3세트", ["벤치", "런지"], []),
    ("트레이너가 벤치 60kg 3세트 추천했지만 안 했어", ["벤치"], []),
])
def test_wording_found_while_trying_to_break_the_rules(model, offline, text, reported, expected):
    assert [record[0] for record in offline(text)] == expected
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported", [
    ("벤치 60kg 10회 3세트 통증 때문에 못 했어", ["벤치"]),
    ("벤치 60kg 10회 3세트 무게가 무거워서 하지 못했어", ["벤치"]),
    ("벤치 100kg 1회 들어 올리지 못했어", ["벤치"]),
    ("벤치 60kg 10회 3세트 안 했고 증량도 못 했어", ["벤치"]),
    ("벤치 60kg 10회 3세트 오늘은 못 했어", ["벤치"]),
    ("벤치 60kg 10회 3세트 스쿼트도 못 했어", ["벤치", "스쿼트"]),
    # The numbers are the load or sets that were not reached.
    ("벤치 90kg로 증량은 못 했어", ["벤치"]),
    ("벤치 90kg 5회 3세트로 증량은 못 했어", ["벤치"]),
    # Without the remark a plan or a cancellation is left.
    ("벤치 60kg 10회 3세트 증량은 안 하고 할 예정", ["벤치"]),
    ("벤치 60kg 10회 3세트 증량하지 않고 취소", ["벤치"]),
    ("내일 벤치 60kg 10회 3세트 증량은 안 하고 할 거야", ["벤치"]),
])
def test_a_remark_on_load_or_pain_does_not_turn_a_refusal_into_a_record(model, offline, text, reported):
    assert offline(text) == []
    assert model(text, *reported) == []
