"""The user gives only some numbers of a lift that a companion gave in full. All logs and model answers are synthetic."""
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


# A log, the record of the user filled up with numbers of the companion, and what the user really said.
CARRIED = [
    # The load.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 했어", ("스쿼트", 100, 5, None), ("스쿼트", None, 5, None)),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", ("스쿼트", 100, 3, None), ("스쿼트", None, 3, None)),
    ("아빠는 풀업 10kg 6회 4세트 했고 저는 풀업 6회 2세트 했어요", ("풀업", 10, 2, 6), ("풀업", None, 2, 6)),
    # The repetitions.
    ("누나는 런지 12kg 15회 4세트 했고 나는 런지 8kg 3세트 했어", ("런지", 8, 3, 15), ("런지", 8, 3, None)),
    ("동료는 벤치 60kg 10회 3세트 했고 나는 벤치 60kg 3세트 했어", ("벤치", 60, 3, 10), ("벤치", 60, 3, None)),
    # The sets.
    ("코치님은 데드리프트 140kg 5회 6세트 했고 저는 데드리프트 70kg 8회 했어요",
     ("데드리프트", 70, 6, 8), ("데드리프트", 70, None, 8)),
    # Two of the three.
    ("남편은 데드리프트 130kg 5회 4세트 했고 저는 데드리프트 3세트 했어요",
     ("데드리프트", 130, 3, 5), ("데드리프트", None, 3, None)),
    ("언니는 힙쓰러스트 70kg 12회 4세트 했고 나는 힙쓰러스트 40kg 했어",
     ("힙쓰러스트", 40, 4, 12), ("힙쓰러스트", 40, None, None)),
    # The lift is named only once.
    ("동료는 숄더프레스 30kg 8회 5세트 했고 저는 10회 했어요", ("숄더프레스", 30, 5, 10), ("숄더프레스", None, None, 10)),
    ("형은 벤치 95kg 4세트 했고 난 2세트만 했어", ("벤치", 95, 2, None), ("벤치", None, 2, None)),
    ("스쿼트는 와이프가 45kg 12회 4세트 하고 나는 12회 했어", ("스쿼트", 45, 4, 12), ("스쿼트", None, None, 12)),
    # The user comes first.
    ("나는 레그프레스 4세트 했고 형은 레그프레스 200kg 10회 6세트 했어", ("레그프레스", 200, 4, 10), ("레그프레스", None, 4, None)),
    ("나는 로우 4세트 했고 친구는 55kg 10회 5세트 했어", ("로우", 55, 4, 10), ("로우", None, 4, None)),
    # Notes, sentences and lines.
    ("오빠는 벤치 90kg 5x5, 나는 벤치 3세트", ("벤치", 90, 3, 5), ("벤치", None, 3, None)),
    ("엄마는 스쿼트 20kg 15회 2세트 했어. 나는 스쿼트 15회 했어.", ("스쿼트", 20, 2, 15), ("스쿼트", None, None, 15)),
    ("트레이너는 덤벨 컬 14kg 12회 4세트\n나는 덤벨 컬 3세트", ("덤벨 컬", 14, 3, 12), ("덤벨 컬", None, 3, None)),
    ("트레이너가 런지 20kg 12회 3세트 시범 보여줬고 나는 런지 2세트 했어", ("런지", 20, 2, 12), ("런지", None, 2, None)),
    # "나도" before a lift with a number of its own says that the lift was done too, not that the load was the same.
    ("친구는 스쿼트 100kg 5세트 했고 나도 스쿼트 3세트 했어", ("스쿼트", 100, 3, None), ("스쿼트", None, 3, None)),
    ("친구는 스쿼트 100kg 5세트 했고 나도 60kg 했어", ("스쿼트", 60, 5, None), ("스쿼트", 60, None, None)),
    # They only went together, and the user says that the load is not known.
    ("친구랑 같이 헬스장 갔어. 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어",
     ("스쿼트", 100, 3, None), ("스쿼트", None, 3, None)),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 기억이 안 나", ("스쿼트", 100, 3, None), ("스쿼트", None, 3, None)),
    # A hold counts as repetitions, or ends up in the name.
    ("친구는 플랭크 1분 3세트 했고 나는 플랭크 3세트 했어", ("플랭크", None, 3, 60), ("플랭크", None, 3, None)),
    ("친구는 플랭크 1분 3세트 했고 나는 플랭크 3세트 했어", ("플랭크 1분", None, 3, None), ("플랭크", None, 3, None)),
    ("친구는 플랭크 90초 4세트 했고 나는 플랭크 30초 했어", ("플랭크", None, 4, 30), ("플랭크", None, None, 30)),
    # The count of the user is written out.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 세 세트 했어", ("스쿼트", 100, 3, None), ("스쿼트", None, 3, None)),
    # Only the numbers of the companion came back, and not even all of them.
    ("친구는 데드리프트 140kg 했고 나는 데드리프트 3세트 했어", ("데드리프트", 140, None, None), ("데드리프트", None, 3, None)),
]


@pytest.mark.parametrize("text, mixed, own", CARRIED)
def test_numbers_only_the_companion_gave_are_cleared(model, text, mixed, own):
    assert model(text, mixed) == [own]


@pytest.mark.parametrize("text, mixed, own", CARRIED)
def test_a_faithful_record_of_the_user_is_left_alone(model, text, mixed, own):
    assert model(text, own) == [own]


@pytest.mark.parametrize("text, reported, expected", [
    # The record of the companion is there as well, before or after the mixed one.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어",
     [("스쿼트", 100, 3, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 3, None)]),
    # Both came out the same: one of the two is that of the companion.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 5, None)]),
    # Two companions, and the load of either.
    ("친구는 스쿼트 100kg 5세트 했어. 형은 스쿼트 140kg 2세트 했어. 나는 스쿼트 3세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 140, 2, None), ("스쿼트", 140, 3, None)], [("스쿼트", None, 3, None)]),
    # Another lift of the user keeps its numbers, also when they equal those of the companion.
    ("나는 벤치 100kg 5세트 했고 스쿼트 3세트 했어. 친구는 스쿼트 100kg 5세트 했어",
     [("벤치", 100, 5, None), ("스쿼트", 100, 3, None)], [("벤치", 100, 5, None), ("스쿼트", None, 3, None)]),
    ("친구는 벤치 80kg 5세트 했고 나는 벤치 3세트, 인클라인 벤치 40kg 3세트 했어",
     [("벤치", 80, 3, None), ("인클라인 벤치", 40, 3, None)], [("벤치", None, 3, None), ("인클라인 벤치", 40, 3, None)]),
    # Every one of several sets is cleared, not just the first.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 12회, 9회, 7회 했어",
     [("스쿼트", 100, None, 12), ("스쿼트", 100, None, 9), ("스쿼트", 100, None, 7)],
     [("스쿼트", None, None, 12), ("스쿼트", None, None, 9), ("스쿼트", None, None, 7)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 10회, 70kg 8회 했어",
     [("스쿼트", 60, 5, 10), ("스쿼트", 70, 5, 8)], [("스쿼트", 60, None, 10), ("스쿼트", 70, None, 8)]),
    # The user did the same twice.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 하고 벤치 40kg 3세트 하고 다시 스쿼트 3세트 했어",
     [("스쿼트", 100, 3, None), ("벤치", 40, 3, None), ("스쿼트", 100, 3, None)],
     [("스쿼트", None, 3, None), ("벤치", 40, 3, None), ("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트를 두 번 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 5, None), ("스쿼트", None, 5, None)]),
    # The model names the lift in another way.
    ("형은 턱걸이 15kg 8회 4세트 했고 나는 턱걸이 8회 했어", [("풀업", 15, 4, 8)], [("풀업", None, None, 8)]),
    ("친구는 벤치 80kg 5세트 했고 나는 벤치 3세트 했어", [("바벨 벤치프레스", 80, 3, None)], [("벤치프레스", None, 3, None)]),
])
def test_other_records_repeats_and_names(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported", [
    # The load is said to be the same, before or after, with or without the name of the lift.
    ("친구가 스쿼트 100kg 5세트 했고 나도 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나도 같은 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 같은 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 같은 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 같은무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 동일", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 둘이 비슷했어", [("스쿼트", 100, 3, None)]),
    ("나는 친구랑 같은 무게로 스쿼트 3세트 했고 친구는 스쿼트 100kg 5세트 했어", [("스쿼트", 100, 3, None)]),
    ("오늘은 친구랑 같은 무게로 운동했어. 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했어. 나는 친구가 든 무게로 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    # Done together or in turns.
    ("친구랑 같이 스쿼트 했어. 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 번갈아 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구랑 번갈아 스쿼트 했는데 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    # The load stands before both of them.
    ("벤치 80kg로 친구는 5세트 하고 나는 3세트 했어", [("벤치", 80, 3, None)]),
    # The user gives the number as well: without its unit, in words, or elsewhere.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 100 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 백 키로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 100으로 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 벤치 80kg 10회 5세트 했고 나는 벤치 60kg 10개씩 3세트 했어", [("벤치", 60, 3, 10)]),
    ("친구는 벤치 80kg 10회 5세트 했고 나는 벤치 60kg 열 개씩 3세트 했어", [("벤치", 60, 3, 10)]),
    ("친구는 스쿼트 100kg 3세트 했고 나는 스쿼트 60kg 세 세트 했어", [("스쿼트", 60, 3, None)]),
])
def test_a_shared_or_repeated_number_is_kept(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported", [
    # Sets that the user counted in another way, or that the model counted from a list.
    ("친구는 스쿼트 100kg 3세트 했고 나는 스쿼트 60kg 10회씩 3번 했어", [("스쿼트", 60, 3, 10)]),
    ("친구는 스쿼트 100kg 3세트 했고 나는 스쿼트 60kg 10회씩 세 번 했어", [("스쿼트", 60, 3, 10)]),
    ("친구는 스쿼트 100kg 3세트 했고 나는 스쿼트 60kg 10회, 8회, 6회 했어", [("스쿼트", 60, 3, 10)]),
    ("친구는 스쿼트 100kg 1세트 했고 나는 스쿼트 60kg 10회 했어", [("스쿼트", 60, 1, 10)]),
    # The user went back to the lift with the load given before, which the companion used too.
    ("친구는 스쿼트 60kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 벤치 40kg 3세트 하고 다시 스쿼트 2세트 했어",
     [("스쿼트", 60, 3, None), ("벤치", 40, 3, None), ("스쿼트", 60, 2, None)]),
    # A total, and a load per hand that the model doubled.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 하고 2세트 더 했어", [("스쿼트", 60, 5, None)]),
    ("친구는 덤벨 프레스 40kg 5세트 했고 나는 덤벨 프레스 한 손 20kg 했어", [("덤벨 프레스", 40, None, None)]),
])
def test_sets_and_loads_the_user_may_have_meant_are_kept(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported, expected", [
    # Found while trying to break the rules. The user says that the load was another one, without saying which.
    ("친구는 스쿼트 100kg 5세트 했고 나는 가벼운 무게로 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 훨씬 가벼운 무게로 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    # Being together, or a guess of the user, does not make the load the same.
    ("같이 간 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("같은 헬스장 다니는 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어",
     [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구랑 같이 운동했는데 친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어",
     [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 한 것 같아", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    # The user is not named, or shares the repetitions but not the load.
    ("오늘 스쿼트 3세트 했어. 친구는 100kg 5세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("스쿼트 10회씩 친구는 100kg 5세트 하고 나는 3세트 했어", [("스쿼트", 100, 3, 10)], [("스쿼트", None, 3, 10)]),
    # Two lifts, each with a companion.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 친구는 벤치 80kg 10회 했고 나는 벤치 6회 했어",
     [("스쿼트", 100, 3, None), ("벤치", 80, None, 6)], [("스쿼트", None, 3, None), ("벤치", None, None, 6)]),
    # The user did the same twice, and only one of the two was filled up.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 하고 벤치 40kg 3세트 하고 다시 스쿼트 5세트 했어",
     [("스쿼트", 100, 5, None), ("벤치", 40, 3, None), ("스쿼트", None, 5, None)],
     [("스쿼트", None, 5, None), ("벤치", 40, 3, None), ("스쿼트", None, 5, None)]),
    ("친구는 풀업 10kg 10회 했고 나는 풀업 10회, 10회, 8회 했어",
     [("풀업", 10, None, 10), ("풀업", None, None, 10), ("풀업", None, None, 8)],
     [("풀업", None, None, 10), ("풀업", None, None, 10), ("풀업", None, None, 8)]),
    # The same, but with a record of the companion next to all of those of the user.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 하고 벤치 40kg 3세트 하고 다시 스쿼트 5세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None), ("벤치", 40, 3, None), ("스쿼트", None, 5, None)],
     [("스쿼트", None, 5, None), ("벤치", 40, 3, None), ("스쿼트", None, 5, None)]),
    ("친구는 풀업 10kg 10회 했고 나는 풀업 10회, 10회, 8회 했어",
     [("풀업", 10, None, 10), ("풀업", None, None, 10), ("풀업", None, None, 10), ("풀업", None, None, 8)],
     [("풀업", None, None, 10), ("풀업", None, None, 10), ("풀업", None, None, 8)]),
])
def test_ownership_found_while_trying_to_break_the_rules(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported", [
    # The load is the same, in words that name no lift.
    ("친구는 스쿼트 100kg 5세트 했고 나는 친구랑 같은 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 그 무게로 2세트 했어", [("스쿼트", 100, 2, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 같은 중량 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 친구 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 친구가 든 무게로 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 번갈아 3세트 했어", [("스쿼트", 100, 3, None)]),
    # It is said of the load only afterwards.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 같았어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 친구랑 같아", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트, 100kg 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어 (100kg)", [("스쿼트", 100, 3, None)]),
    # A lift that is not in the list of known ones is still the user's, and the squat is not.
    ("친구는 스쿼트 100kg 5세트 했고 나는 힙어브 같은 무게로 3세트 했어", [("힙어브", 100, 3, None)]),
])
def test_same_load_in_other_words_is_kept(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported, expected", [
    # The user repeated a set with the load of the companion, and only one of the two was filled up.
    ("친구는 스쿼트 60kg 10회 5세트 했고 나는 스쿼트 60kg 10회, 60kg 10회 했어",
     [("스쿼트", 60, 5, 10), ("스쿼트", 60, None, 10)], [("스쿼트", 60, None, 10), ("스쿼트", 60, None, 10)]),
    ("친구는 스쿼트 60kg 10회 5세트 했고 나는 스쿼트 60kg 10회, 10회, 8회 했어",
     [("스쿼트", 60, 5, 10), ("스쿼트", 60, None, 10), ("스쿼트", 60, None, 8)],
     [("스쿼트", 60, None, 10), ("스쿼트", 60, None, 10), ("스쿼트", 60, None, 8)]),
    # The same, with a record of the companion next to all of those of the user.
    ("친구는 스쿼트 60kg 10회 5세트 했고 나는 스쿼트 60kg 10회, 10회, 8회 했어",
     [("스쿼트", 60, 5, 10), ("스쿼트", 60, None, 10), ("스쿼트", 60, None, 10), ("스쿼트", 60, None, 8)],
     [("스쿼트", 60, None, 10), ("스쿼트", 60, None, 10), ("스쿼트", 60, None, 8)]),
    ("친구는 스쿼트 60kg 10회 5세트 했고 나는 스쿼트 60kg 10회, 50kg 8회 했어",
     [("스쿼트", 60, 5, 10), ("스쿼트", 60, None, 10), ("스쿼트", 50, None, 8)],
     [("스쿼트", 60, None, 10), ("스쿼트", 50, None, 8)]),
])
def test_repeated_sets_with_the_load_of_the_companion(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported, expected", [
    # A record of the companion does not turn into a second one of the user, whatever else the log says.
    ("친구는 데드리프트 140kg 했고 나는 데드리프트 3세트 했어. 힘들었다",
     [("데드리프트", 140, None, None), ("데드리프트", 140, 3, None)], [("데드리프트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트 했어. 힘들었다",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 5세트를 두 번 했어. 힘들었다",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 5, None), ("스쿼트", None, 5, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 아침 저녁으로 스쿼트 5세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 5, None)], [("스쿼트", None, 5, None), ("스쿼트", None, 5, None)]),
    # The count of the user is written out, and the record of the companion came back as well or alone.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 세 세트 했어",
     [("스쿼트", 100, 5, None), ("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 세 세트 했어", [("스쿼트", 100, 5, None)], [("스쿼트", None, 3, None)]),
    # Other ways to give a part, and other parts to give.
    ("친구가 스쿼트 100kg 5세트 했는데 나는 3세트밖에 못 했어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    ("친구는 벤치 62.5kg 5x5 했고 나는 벤치 3x10 했어", [("벤치", 62.5, 3, 10)], [("벤치", None, 3, 10)]),
    ("나는 스쿼트 60kg 3세트 했고 친구는 60kg 10회 3세트 했어", [("스쿼트", 60, 3, 10)], [("스쿼트", 60, 3, None)]),
    ("나는 스쿼트 3세트, 벤치 4세트 했고 친구는 80kg 6세트 했어",
     [("스쿼트", None, 3, None), ("벤치", 80, 4, None)], [("스쿼트", None, 3, None), ("벤치", None, 4, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 무게는 달랐어", [("스쿼트", 100, 3, None)], [("스쿼트", None, 3, None)]),
    # The rest of the sets of both, a load given before both, and a companion who gives less than the user.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 나머지 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 나머지 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", 100, 3, None)]),
    ("오늘 스쿼트는 100kg로 했어. 친구는 100kg 5세트 하고 나는 3세트 했어", [("스쿼트", 100, 3, None)], [("스쿼트", 100, 3, None)]),
    ("나는 스쿼트 100kg 5세트 했고 친구는 3세트 했어", [("스쿼트", 100, 5, None)], [("스쿼트", 100, 5, None)]),
])
def test_ownership_found_in_a_second_attempt_to_break_the_rules(model, text, reported, expected):
    assert model(text, *reported) == expected


def test_a_lift_with_the_load_of_the_companion_does_not_make_theirs_the_users(model):
    text = "친구는 스쿼트 100kg 5세트 했고 나는 힙어브 같은 무게로 3세트 했어"
    assert model(text, ("스쿼트", 100, 5, None), ("힙어브", 100, 3, None)) == [("힙어브", 100, 3, None)]


@pytest.mark.parametrize("text, reported", [
    # Known limits, see REVIEW.md: the number of the companion stays.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 했어", [("스쿼트", 100, 5, None)]),
    ("민수는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 벤치 80kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 80, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 같이 해서 재밌었어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. 100kg는 무서웠어", [("스쿼트", 100, 3, None)]),
    ("친구는 100kg로 스쿼트 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나도 60kg 들었어", [("스쿼트", 60, 5, None)]),
    ("친구는 스쿼트 100kg 10회 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 5, None)]),
])
def test_wording_that_is_not_understood_changes_nothing(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported", [
    # Nothing here comes from the companion: a guess of the model, another lift, or a number the user contradicts.
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", 80, 3, None)]),
    ("친구는 구경했고 나는 스쿼트 3세트 했어", [("스쿼트", 100, 3, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 60kg 3세트 했어", [("스쿼트", 100, 3, None)]),
])
def test_only_numbers_of_the_companion_are_cleared(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, expected", [
    ("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어", [("스쿼트", None, 3, None)]),
    ("동료는 숄더프레스 30kg 8회 5세트 했고 저는 10회 했어요", [("숄더프레스", None, None, 10)]),
    ("나는 로우 4세트 했고 친구는 55kg 10회 5세트 했어", [("로우", None, 4, None)]),
    ("친구는 스쿼트 100kg 5세트 했고 나는 같은 무게로 3세트 했어", [("스쿼트", None, 3, None)]),
])
def test_the_fallback_never_takes_numbers_from_the_companion(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text", [
    "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어. " * 60,
    "나는 스쿼트 " + "3세트, " * 400 + "친구는 100kg 5세트",
])
def test_a_long_log_is_still_read_quickly(model, text):
    started = time.perf_counter()
    model(text, *[("스쿼트", 100, 5, None), ("스쿼트", 100, 3, None)] * 10)
    assert time.perf_counter() - started < 5


def test_many_sets_with_a_record_each_are_still_read_quickly(model):
    text = "친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 " + ", ".join(f"{load}kg 8회" for load in range(20, 95)) + " 했어"
    started = time.perf_counter()
    records = model(text, *[("스쿼트", load, 5, 8) for load in range(20, 95)])
    assert time.perf_counter() - started < 5
    assert len(records) == 75


def test_the_summary_no_longer_quotes_the_load_of_the_companion(monkeypatch):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, data):
            return {"workout_logs": [{"exercise_name": "스쿼트", "weight_kg": 100, "sets": 3}],
                    "diet_logs": [], "overall_summary": "스쿼트 100kg 3세트를 했습니다."}

    monkeypatch.setattr(nlp_engine, "get_llm", lambda *a, **kw: Model())
    payload, records = _parse("친구는 스쿼트 100kg 5세트 했고 나는 스쿼트 3세트 했어")
    assert records == [("스쿼트", None, 3, None)]
    assert "100" not in payload["overall_summary"] and "3세트" in payload["overall_summary"]
