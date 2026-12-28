"""A companion and the user did the same lift with different numbers. All logs and model answers are synthetic."""
import json
import time

import pytest

from engines.quicklog import nlp_engine


def _parse(text):
    payload = json.loads(nlp_engine.parse_natural_language_log(text))
    return payload, [(r["exercise_name"], r["weight_kg"], r["sets"], r["reps"]) for r in payload["workout_logs"]]


@pytest.fixture
def model(monkeypatch):
    def parse(text, *reported):
        class Model:
            def with_structured_output(self, schema):
                return self

            def invoke(self, data):
                keys = ("exercise_name", "weight_kg", "sets", "reps")
                return {"workout_logs": [dict(zip(keys, record)) for record in reported],
                        "diet_logs": [], "overall_summary": "모델 요약"}

        monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
        return _parse(text)[1]
    return parse


@pytest.fixture
def offline(monkeypatch):
    def down(*args, **kwargs):
        raise TimeoutError()

    def parse(text):
        monkeypatch.setattr(nlp_engine, "get_llm", down)
        return _parse(text)[1]
    return parse


SAME_LIFT = [
    # Each names the lift, in either order and with other endings.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("나는 스쿼트 60kg 3세트 했고 친구는 스쿼트 100kg 5세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나도 스쿼트 60kg 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("남편은 데드리프트 120kg 5회 3세트, 저는 데드리프트 52.5kg 10회 4세트 했어요",
     ("데드리프트", 120, 3, 5), [("데드리프트", 52.5, 4, 10)]),
    ("친구는 벤치 80kg 5회 5세트\n나는 벤치 60kg 10회 3세트", ("벤치", 80, 5, 5), [("벤치", 60, 3, 10)]),
    ("트레이너가 런지 20kg 12회 3세트 시범 보여줬고 나는 런지 8kg 10회 2세트 했어",
     ("런지", 20, 3, 12), [("런지", 8, 2, 10)]),
    # The lift is named only once.
    ("친구는 벤치 80kg 3세트 했고 나는 60kg 3세트 했어", ("벤치", 80, 3, None), [("벤치", 60, 3, None)]),
    ("나는 스쿼트 60kg 3세트 했고 친구는 100kg 5세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("스쿼트는 친구가 100kg 5세트 하고 나는 60kg 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나도 60kg 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("동생은 풀업 12회 4세트 했고 나도 5회 3세트 했어", ("풀업", None, 4, 12), [("풀업", None, 3, 5)]),
    # Written as a note, without a verb.
    ("나는 스쿼트 60kg 3세트, 친구는 스쿼트 100kg 5세트", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    ("나는 스쿼트 60kg 3세트, 친구는 100kg 5세트.", ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
    # Only one of the numbers differs, or the same number stands for something else.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 100kg 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", 100, 3, None)]),
    ("형은 풀업 5회 3세트 했고 나는 풀업 3회 5세트 했어", ("풀업", None, 3, 5), [("풀업", None, 5, 3)]),
    # The user states less than the companion.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 했어", ("스쿼트", 100, 5, None), [("스쿼트", None, 5, None)]),
    # The companion's numbers return in another lift of the user.
    ("친구는 풀업 10회 3세트 했고 나는 풀업 5회 3세트, 푸시업 10회 2세트 했어",
     ("풀업", None, 3, 10), [("풀업", None, 3, 5), ("푸시업", None, 2, 10)]),
    ("나는 벤치 100kg 5세트 했고 스쿼트 60kg 3세트 했어. 친구는 스쿼트 100kg 5세트 했어",
     ("스쿼트", 100, 5, None), [("벤치", 100, 5, None), ("스쿼트", 60, 3, None)]),
    # Several sets of the user.
    ("친구는 스쿼트 100kg 5회 했고 나는 스쿼트 60kg 10회, 70kg 8회, 80kg 5회 했어",
     ("스쿼트", 100, None, 5), [("스쿼트", 60, None, 10), ("스쿼트", 70, None, 8), ("스쿼트", 80, None, 5)]),
    # They went together, but each number has one owner.
    ("친구랑 같이 헬스장 갔어. 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어",
     ("스쿼트", 100, 5, None), [("스쿼트", 60, 3, None)]),
]


@pytest.mark.parametrize("text, theirs, own", SAME_LIFT)
def test_the_sets_of_a_companion_are_left_out(model, text, theirs, own):
    assert model(text, theirs, *own) == own
    assert model(text, *own, theirs) == own
    assert model(text, *own) == own


@pytest.mark.parametrize("text, theirs, own", SAME_LIFT)
def test_the_fallback_reads_only_the_sets_of_the_user(offline, text, theirs, own):
    assert offline(text) == own


@pytest.mark.parametrize("text, theirs, own", [case for case in SAME_LIFT if "나는 스쿼트 5세트" not in case[0]])
def test_numbers_of_the_companion_alone_give_way_to_those_of_the_user(model, text, theirs, own):
    same_lift = [record for record in own if record[0] == theirs[0]]
    assert model(text, theirs) == same_lift
    assert model(text, theirs, theirs) == same_lift


@pytest.mark.parametrize("text, reported, expected", [
    # The model uses another name, or leaves out what sets the two apart.
    ("친구는 벤치 80kg 3세트 했고 나는 벤치 60kg 3세트 했어",
     [("바벨 벤치프레스", 80, 3, None), ("바벨 벤치프레스", 60, 3, None)], [("벤치프레스", 60, 3, None)]),
    ("친구는 벤치 80kg 3세트 했고 나는 벤치 60kg 3세트 했어", [("벤치프레스", 80, 3, None)], [("벤치프레스", 60, 3, None)]),
    ("형은 턱걸이 12회 4세트 했고 나는 턱걸이 5회 3세트 했어",
     [("풀업", None, 4, 12), ("풀업", None, 3, 5)], [("풀업", None, 3, 5)]),
    ("친구는 벤치 80kg 3세트 했고 나는 인클라인 벤치 40kg 3세트 했어",
     [("벤치", 80, 3, None)], [("인클라인 벤치", 40, 3, None)]),
    # Every repeat of the user stays, also with another lift in between.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 벤치 40kg 3세트 하고 다시 스쿼트 60kg 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 3, None)],
     [("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트를 두 번 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)],
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None)]),
    # Two companions, each in a sentence of their own.
    ("친구는 스쿼트 100kg 5세트 했어. 형은 스쿼트 140kg 2세트 했어. 나는 스쿼트 60kg 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 140, 2, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    # Both did exactly the same, and the log says nothing else that could explain a second record.
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
])
def test_other_names_repeats_and_several_companions(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported, expected", [
    # A hold has no field of its own, so models drop it, count it as repetitions or put it in the name.
    ("친구는 플랭크 1분 3세트 했고 나는 플랭크 2분 3세트 했어",
     [("플랭크", None, 3, None), ("플랭크", None, 3, None)], [("플랭크", None, 3, None)]),
    ("친구는 플랭크 60초 3세트 했고 나는 플랭크 90초 3세트 했어",
     [("플랭크", None, 3, 60), ("플랭크", None, 3, 90)], [("플랭크", None, 3, 90)]),
    ("친구는 플랭크 1분 3세트 했고 나는 2분 3세트 했어",
     [("플랭크", None, 3, 60), ("플랭크", None, 3, 120)], [("플랭크", None, 3, 120)]),
    ("친구는 플랭크 1분 3세트 했고 나는 2분 3세트 했어",
     [("플랭크 1분", None, 3, None), ("플랭크 2분", None, 3, None)], [("플랭크 2분", None, 3, None)]),
    ("나는 플랭크 2분 4세트 했고 엄마는 플랭크 1분 3세트 했어",
     [("플랭크", None, 4, None), ("플랭크", None, 3, None)], [("플랭크", None, 4, None)]),
])
def test_a_hold_of_the_user_is_told_from_that_of_the_companion(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, expected", [
    ("친구는 플랭크 1분 3세트 했고 나는 플랭크 2분 3세트 했어", [("플랭크 2분", None, 3, None)]),
    ("친구는 플랭크 1분 3세트 했고 나는 2분 3세트 했어", [("플랭크 2분", None, 3, None)]),
])
def test_the_fallback_does_not_name_a_hold_after_the_companion(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text, reported", [
    # Done together, or done again with the numbers of the companion.
    ("친구랑 같이 스쿼트 100kg 5세트 했고 나는 따로 스쿼트 60kg 3세트 했어", [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 그 다음 같이 스쿼트 100kg 5세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 100kg 5세트도 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했어. 나는 스쿼트 60kg 3세트 했어. 이어서 같은 무게로 5세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했어. 나는 스쿼트 60kg 3세트 했어\n나도 친구만큼 해봤어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 했고 나는 스쿼트 60kg 3세트 했어. 마지막에 100kg 성공했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, None, None)]),
    ("친구는 스쿼트 100kg 했고 나는 스쿼트 60kg 3세트 했고 100 들었어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, None, None)]),
    ("친구가 스쿼트 100kg 5세트 했고 나도 똑같이 했어", [("스쿼트", 100, 5, None)]),
    ("친구가 스쿼트 100kg 5세트 했고 나도 5세트 했어", [("스쿼트", 100, 5, None)]),
    # Somebody else helps with or sets the lift of the user.
    ("친구가 벤치 80kg 5회 3세트 보조해줬고 나는 벤치 60kg 10회 3세트로 마무리했어",
     [("벤치", 80, 3, 5), ("벤치", 60, 3, 10)]),
    ("트레이너가 스쿼트 100kg 5세트 시켜서 했고 스쿼트 60kg 3세트로 마무리했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)]),
    ("트레이너는 스쿼트 80kg 5세트\n런지 20회 3세트\n이렇게 시켰고 다 했어", [("스쿼트", 80, 5, None), ("런지", None, 3, 20)]),
    # The same numbers, repeated by the user or written in words.
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트를 두 번 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트, 60kg 3세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 5세트 했고 나는 스쿼트 다섯 세트 했어", [("스쿼트", None, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 백 키로 5세트 했어", [("스쿼트", 100, 5, None)]),
    # Totals, and records that are not a full copy of either.
    ("친구는 벤치 40kg 3세트 했고 나는 벤치 한 손 20kg 3세트 했어", [("벤치", 40, 3, None)]),
    ("친구는 스쿼트 60kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 2세트 더 했어", [("스쿼트", 60, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어", [("스쿼트", 100, 3, None)]),
])
def test_unclear_ownership_changes_nothing(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported, expected", [
    # Found while trying to break the rules: sets written as 5x5, with a particle, or without a verb.
    ("친구는 스쿼트 100kg 5x5 했고 나는 스쿼트 60kg 3x10 했어", [("스쿼트", 100, 5, 5), ("스쿼트", 60, 3, 10)], [("스쿼트", 60, 3, 10)]),
    ("친구는 스쿼트를 100kg로 5세트 했고 나는 60kg로 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트, 나는 60kg 3세트", [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    # One of the two gives fewer numbers.
    ("친구는 벤치 60kg 3세트 했고 나는 벤치 60kg 10회 3세트 했어", [("벤치", 60, 3, None), ("벤치", 60, 3, 10)], [("벤치", 60, 3, 10)]),
    ("친구는 벤치 60kg 10회 3세트 했고 나는 벤치 60kg 3세트 했어", [("벤치", 60, 3, 10), ("벤치", 60, 3, None)], [("벤치", 60, 3, None)]),
    ("친구는 스쿼트 했고 나는 스쿼트 60kg 3세트 했어", [("스쿼트", None, None, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    ("벤치 80kg 친구는 5세트 하고 나는 3세트 했어", [("벤치", 80, 5, None), ("벤치", 80, 3, None)], [("벤치", 80, 3, None)]),
    ("나는 스쿼트 60kg 10회 3세트 했고 친구는 100kg 5세트 했어",
     [("스쿼트", 60, 3, 10), ("스쿼트", 100, 5, 10)], [("스쿼트", 60, 3, 10)]),
    # The user went on to the load of the companion with another count.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트, 100kg 1세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None), ("스쿼트", 100, 1, None)],
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 1, None)]),
    # Other numbers in the log are not sets.
    ("5시에 헬스장 도착. 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 세 세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    # The user's own numbers follow a word that is not a lift.
    ("친구는 스쿼트 100kg 5세트 했고 나는 가볍게 60kg 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    ("친구는 데드리프트 140kg 했고 나는 80kg 들었어",
     [("데드리프트", 140, None, None), ("데드리프트", 80, None, None)], [("데드리프트", 80, None, None)]),
    ("친구는 스쿼트 100kg 5세트 하길래 저는 무리하지 않고 60kg 3세트 했어요",
     [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)], [("스쿼트", 60, 3, None)]),
    # A companion whose lift is not named, next to two lifts of the user.
    ("나는 스쿼트 60kg 3세트, 벤치 40kg 3세트 했고 친구는 80kg 5세트 했어",
     [("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("벤치", 80, 5, None)], [("스쿼트", 60, 3, None), ("벤치", 40, 3, None)]),
    ("트레이너가 스쿼트 60kg 5회 시범 보여주셨고 저는 스쿼트 60kg 5회 3세트 했어요",
     [("스쿼트", 60, None, 5), ("스쿼트", 60, 3, 5)], [("스쿼트", 60, 3, 5)]),
    # The same numbers on both sides: one record for each time the log gives them.
    ("친구는 스쿼트 80kg 5회 3세트 했고 나는 스쿼트 60kg 10회 3세트, 80kg 5회 3세트 했어",
     [("스쿼트", 80, 3, 5), ("스쿼트", 60, 3, 10), ("스쿼트", 80, 3, 5)], [("스쿼트", 80, 3, 5), ("스쿼트", 60, 3, 10)]),
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트, 벤치 40kg 3세트, 스쿼트 60kg 3세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 3, None)],
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None), ("벤치", 40, 3, None)]),
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트, 벤치 40kg 3세트, 스쿼트 60kg 3세트 했어",
     [("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 3, None)],
     [("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 3, None)]),
    # The user gave the same numbers as the companion in words of their own.
    ("친구는 스쿼트 100kg 5세트 했고 나도 100kg 5세트 했어", [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 60kg 3세트 했고 나는 스쿼트 60kg 3세트, 벤치 40kg 3세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 60, 3, None), ("벤치", 40, 3, None)], [("스쿼트", 60, 3, None), ("벤치", 40, 3, None)]),
])
def test_clear_ownership_found_while_trying_to_break_the_rules(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported", [
    # The user takes the numbers of the companion back as their own.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 아 반대야", [("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 앗 둘을 바꿔 적었네", [("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 아니 내가 100kg였어", [("스쿼트", 100, 5, None)]),
    # The user reached them as well, in words, by reference or in a clause that holds two sets of numbers.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 백키로 다섯 세트도 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 100kg 5세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했어. 나는 스쿼트 60kg 3세트 했어. 마지막에 친구 무게로 5세트 했어",
     [("스쿼트", 60, 3, None), ("스쿼트", 100, 5, None)]),
    ("친구는 벤치 60kg 3세트 했고 나는 벤치 60kg 10회 3세트 하고 또 60kg 3세트 했어",
     [("벤치", 60, 3, 10), ("벤치", 60, 3, None)]),
    ("친구는 플랭크 1분 3세트 했고 나는 플랭크 2분 3세트 하고 마지막에 1분 3세트 했어",
     [("플랭크", None, 3, 120), ("플랭크", None, 3, 60)]),
    ("친구가 스쿼트 100kg 5세트 했고 나도 60kg 들었어", [("스쿼트", 100, 5, None), ("스쿼트", 60, None, None)]),
    # Another lift follows without its own name being a known one, or the bench is where the user went on.
    ("친구는 스쿼트 100kg 5세트 했고 나는 벤치에서 60kg 3세트 했어", [("벤치", 60, 3, None)]),
    # Sets shared out between the two, a total, and a record that mixes the numbers of both.
    ("친구랑 번갈아 스쿼트 100kg 5세트 했어", [("스쿼트", 100, 5, None)]),
    ("우리는 스쿼트 100kg 5세트 했고 나는 추가로 스쿼트 60kg 3세트 했어", [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 합쳐서 8세트", [("스쿼트", 60, 8, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어", [("스쿼트", 60, 5, None)]),
    # Nobody else did the lift.
    ("친구는 구경하고 나는 스쿼트 100kg 5세트, 60kg 3세트 했어", [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)]),
    ("친구가 스쿼트 100kg 5세트 알려줘서 했고 나는 만족했어", [("스쿼트", 100, 5, None)]),
    # Loss of weight, or a lift of the user that is not in the list of known ones, is not the companion's lift.
    ("벤치 60kg 3세트 했어. 친구는 스쿼트 100kg 5세트 했고 나는 5kg 빠졌어", [("벤치", 60, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 힙어브 40kg 3세트 했어", [("힙어브", 40, 3, None)]),
    ("트레이너가 런지 20회 3세트 시범 보여줬고 나는 런지 했어", [("런지", None, 3, 20)]),
    # Told by the companion, not done by them.
    ("친구가 스쿼트 100kg 5세트 했다고 자랑해서 나도 100kg 5세트 했어", [("스쿼트", 100, 5, None)]),
    ("친구가 벤치 80kg 5회 3세트 하는 동안 잡아줬고 나는 벤치 60kg 10회 3세트도 했어", [("벤치", 80, 3, 5), ("벤치", 60, 3, 10)]),
])
def test_numbers_the_user_may_have_reached_too_are_kept(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported", [
    # The model added up the sets of the user, which happens to give the count of the companion.
    ("친구는 풀업 5세트 했고 나는 풀업 3세트, 2세트 했어", [("풀업", None, 5, None)]),
    ("친구는 스쿼트 60kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 쉬었다가 2세트 했어", [("스쿼트", 60, 5, None)]),
])
def test_a_total_of_the_user_is_not_taken_for_the_companion(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text", [
    # Known limits, see REVIEW.md. With these the record of the companion stays, next to that of the user.
    "친구는 스쿼트 100kg 5세트, 벤치 80kg 3세트 했고 나는 스쿼트 60kg 3세트 했어",
    "친구는 스쿼트 100kg 5세트, 형은 스쿼트 120kg 5세트, 나는 스쿼트 60kg 3세트 했어",
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 같이 해서 재밌었어",
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. 나도 뿌듯했어",
    "친구 스쿼트 100kg 5세트, 나 스쿼트 60kg 3세트",
    "민수는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어",
    "my friend did 스쿼트 100kg 5세트 and I did 스쿼트 60kg 3세트",
])
def test_wording_that_is_not_understood_keeps_both_records(model, text):
    reported = [("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None)]
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text", [
    "스쿼트 100kg 5세트는 취소. 나는 72kg이야",
    "스쿼트 100kg 5세트는 취소. 나는 72kg",
    "친구는 스쿼트 100kg 5세트 했고 나는 72kg이야",
    "친구는 스쿼트 100kg 5세트 했고 나는 2번 산책했어",
    "친구는 스쿼트 100kg 5세트 했고 나는 3번 쉬었어",
    "친구는 스쿼트 100kg 5세트 했고 나는 내일 60kg 3세트 할 거야",
])
def test_other_numbers_of_the_user_do_not_make_the_lift_theirs(model, offline, text):
    assert model(text, ("스쿼트", 100, 5, None)) == []
    assert offline(text) == []


@pytest.mark.parametrize("text", [
    "친구는 스쿼트 " + "100kg 5세트 " * 400,
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어. " * 60,
    "나는 스쿼트 " + "60kg 3세트, " * 400 + "친구는 100kg 5세트",
])
def test_a_long_log_is_still_read_quickly(model, text):
    started = time.perf_counter()
    model(text, ("스쿼트", 100, 5, None), ("스쿼트", 60, 3, None))
    assert time.perf_counter() - started < 5


def test_the_summary_no_longer_quotes_the_companion(monkeypatch):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, data):
            return {"workout_logs": [{"exercise_name": "스쿼트", "weight_kg": 100, "sets": 5},
                                     {"exercise_name": "스쿼트", "weight_kg": 60, "sets": 3}],
                    "diet_logs": [], "overall_summary": "스쿼트 100kg 5세트를 했습니다."}

    monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
    payload, records = _parse("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어")
    assert records == [("스쿼트", 60, 3, None)]
    assert "100" not in payload["overall_summary"] and "60kg" in payload["overall_summary"]
