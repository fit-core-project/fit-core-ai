"""Numbers stay with the movement the user gave them for. All logs are synthetic."""
import json

import pytest

from engines.quicklog import nlp_engine


def _records(text):
    records = json.loads(nlp_engine.parse_natural_language_log(text))["workout_logs"]
    return [(r["exercise_name"], r["weight_kg"], r["sets"], r["reps"]) for r in records]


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
        return _records(text)
    return parse


@pytest.fixture
def offline(monkeypatch):
    def parse(text):
        def down(*args, **kwargs):
            raise TimeoutError()
        monkeypatch.setattr(nlp_engine, "get_llm", down)
        return _records(text)
    return parse


@pytest.mark.parametrize("text, reported, expected", [
    # Exchanged, in the order of the log and in another order.
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트",
     [("벤치프레스", 80, 5, 5), ("스쿼트", 60, 3, 10)], [("벤치프레스", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트",
     [("스쿼트", 60, 3, 10), ("벤치프레스", 80, 5, 5)], [("스쿼트", 80, 5, 5), ("벤치프레스", 60, 3, 10)]),
    # Only the set counts moved, or one movement was given the other's numbers as well.
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트",
     [("벤치", 60, 5, 10), ("스쿼트", 80, 3, 5)], [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트",
     [("벤치", 80, 5, 5), ("스쿼트", 80, 5, 5)], [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    # Variants that differ only by equipment or angle.
    ("바벨 벤치 60kg 10회 3세트, 덤벨 벤치 20kg 12회 4세트",
     [("덤벨 벤치프레스", 60, 3, 10), ("바벨 벤치프레스", 20, 4, 12)],
     [("덤벨 벤치프레스", 20, 4, 12), ("바벨 벤치프레스", 60, 3, 10)]),
    ("벤치프레스 60kg 10회 3세트, 인클라인 벤치프레스 40kg 12회 4세트",
     [("벤치프레스", 40, 4, 12), ("인클라인 벤치프레스", 60, 3, 10)],
     [("벤치프레스", 60, 3, 10), ("인클라인 벤치프레스", 40, 4, 12)]),
    ("벤치프레스 덤벨로 20kg 12회 4세트, 스쿼트 80kg 5회 5세트",
     [("덤벨 벤치프레스", 80, 5, 5), ("스쿼트", 20, 4, 12)],
     [("덤벨 벤치프레스", 20, 4, 12), ("스쿼트", 80, 5, 5)]),
    # The model uses another name for the same movement.
    ("턱걸이 8회 4세트, 푸쉬업 20회 3세트",
     [("푸시업", None, 4, 8), ("풀업", None, 3, 20)], [("푸시업", None, 3, 20), ("풀업", None, 4, 8)]),
    ("squat 80kg 5회 5세트, bench press 60kg 10회 3세트",
     [("스쿼트", 60, 3, 10), ("벤치프레스", 80, 5, 5)], [("스쿼트", 80, 5, 5), ("벤치프레스", 60, 3, 10)]),
    # A load moved to a movement that has none.
    ("슈퍼세트로 바벨 컬 20kg 12회 3세트 / 딥스 10회 4세트",
     [("딥스", 20, 3, 10), ("바벨 컬", None, 4, 12)], [("딥스", None, 4, 10), ("바벨 컬", 20, 3, 12)]),
    # No punctuation between the two.
    ("푸시업 20회 3세트 스쿼트 80kg 5회 5세트",
     [("푸시업", 80, 5, 5), ("스쿼트", None, 3, 20)], [("푸시업", None, 3, 20), ("스쿼트", 80, 5, 5)]),
    # The numbers of a movement that was not done.
    ("스쿼트 100kg 5세트는 못 했고 벤치 60kg 3세트 했어", [("벤치", 100, 5, None)], [("벤치", 60, 3, None)]),
])
def test_numbers_moved_to_a_neighbour_are_given_back(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported", [
    # One set count for the whole superset.
    ("슈퍼세트로 벤치 60kg 10회, 로우 50kg 12회 3세트", [("벤치", 60, 3, 10), ("로우", 50, 3, 12)]),
    ("슈퍼세트로 벤치 60kg 10회, 로우 50kg 12회 3세트", [("벤치", 60, 3, 10), ("로우", 50, None, 12)]),
    ("3세트씩 벤치 60kg 10회, 로우 50kg 12회", [("벤치", 60, 3, 10), ("로우", 50, 3, 12)]),
    # Totals and single sets that happen to equal the neighbour's count.
    ("벤치 60kg 10회 3세트, 2세트 더 했고 스쿼트 80kg 5회 5세트", [("벤치", 60, 5, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 60kg 10회 3세트, 플랭크 1세트",
     [("벤치", 60, 1, 10), ("벤치", 60, 1, 10), ("벤치", 60, 1, 10), ("플랭크", None, 1, None)]),
    # Several loads or a range leave more than one right answer.
    ("벤치 60kg 10회, 70kg 8회, 스쿼트 80kg 8회 3세트",
     [("벤치", 60, None, 10), ("벤치", 70, None, 8), ("스쿼트", 80, 3, 8)]),
    ("벤치 60kg 10회, 8회, 6회, 스쿼트 80kg 8회 3세트", [("벤치", 60, 3, 8), ("스쿼트", 80, 3, 8)]),
    ("벤치 60kg 8~10회 3세트, 스쿼트 80kg 8회 5세트", [("벤치", 60, 3, 8), ("스쿼트", 80, 5, 8)]),
    # Found in review: a set label, a lift done twice and a rack number.
    ("워밍업 벤치 20kg 15회 1세트, 본세트 60kg 10회 3세트", [("벤치 워밍업", 20, 1, 15), ("벤치", 60, 3, 10)]),
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트, 다시 벤치 60kg 10회 2세트",
     [("벤치", 60, 5, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트, 다시 벤치 60kg 10회 2세트",
     [("벤치프레스", 60, 5, 10), ("스쿼트", 80, 5, 5)]),
    ("벤치 3번 랙에서 60kg 10회 3세트, 스쿼트 80kg 10회 5세트", [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 10)]),
])
def test_numbers_with_another_explanation_are_left_alone(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported", [
    # The numbers come before the name, so each line belongs to the lift below it.
    ("60kg 10회 3세트\n벤치\n80kg 5회 5세트\n스쿼트\n100kg 3회 4세트\n데드리프트",
     [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5), ("데드리프트", 100, 4, 3)]),
    # The user corrects or completes the numbers in free prose.
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 5회 5세트. 앗 둘을 바꿔 적었네",
     [("벤치", 80, 5, 5), ("스쿼트", 60, 3, 10)]),
    ("데드리프트 100kg 5회 3세트, 스쿼트 80kg 8회 5세트. 데드리프트 세트 수는 스쿼트랑 같았어",
     [("데드리프트", 100, 5, 5), ("스쿼트", 80, 5, 8)]),
    # A lift done again, counted in words.
    ("벤치 60kg 10회 3세트, 스쿼트 80kg 10회 5세트, 마지막에 벤치 두 세트 했어",
     [("벤치", 60, 5, 10), ("스쿼트", 80, 5, 10)]),
    # A value written in words is not missing, and one the model left out is not proof that it moved.
    ("벤치 60kg 열 번 3세트, 스쿼트 80kg 10회 5세트", [("벤치", 60, 3, 10), ("스쿼트", 80, 5, None)]),
    # A set count at the end may be meant for both, with or without the word superset.
    ("런지 10kg 12회, 로우 50kg 8회 4세트", [("런지", 10, 4, 12), ("로우", 50, None, 8)]),
    # Found in review: the load right before 벤치 may be its own, so it is not taken away from it.
    ("풀업 10회 3세트 60kg 벤치 8회 5세트", [("풀업", None, 5, 10), ("벤치", 60, 3, 8)]),
])
def test_a_correct_reading_is_not_replaced_by_a_neighbour(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, reported, expected", [
    # Three lifts, each given the numbers of the next.
    ("벤치 60kg 10회 3세트\n스쿼트 80kg 5회 5세트\n데드리프트 100kg 3회 4세트",
     [("벤치", 80, 5, 5), ("스쿼트", 100, 4, 3), ("데드리프트", 60, 3, 10)],
     [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5), ("데드리프트", 100, 4, 3)]),
    ("오늘은 벤치는 60kg x 10회 x 3세트, 스쿼트는 80kg x 5회 x 5세트 했어.",
     [("벤치", 80, 5, 5), ("스쿼트", 60, 3, 10)], [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    # The loads and reps go back while the shared set count stays with both.
    ("슈퍼세트로 벤치 60kg 10회, 로우 50kg 12회 3세트",
     [("벤치", 50, 3, 12), ("로우", 60, 3, 10)], [("벤치", 60, 3, 10), ("로우", 50, 3, 12)]),
])
def test_an_exchange_in_a_plain_log_is_undone(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, reported, expected", [
    ("푸쉬업은 못 했고 풀업 5회 3세트 했어", ["푸시업", "풀업"], ["풀업"]),
    ("턱걸이는 취소, 벤치 60kg 10회 3세트", ["풀업", "벤치"], ["벤치"]),
    ("팔굽혀펴기 20회 3세트, 스쿼트는 안 함", ["푸시업", "스쿼트"], ["푸시업"]),
    ("턱걸이는 못 하고 밴드 풀업 8회 3세트 했어", ["밴드 풀업"], ["밴드 풀업"]),
])
def test_a_refusal_holds_under_another_name(model, text, reported, expected):
    assert [record[0] for record in model(text, *[(name, None, 3, None) for name in reported])] == expected


@pytest.mark.parametrize("text, expected", [
    ("푸시업 20회 스쿼트 80kg 5세트", [("푸시업", None, None, 20), ("스쿼트", 80, 5, None)]),
    ("벤치 60kg 10회 3세트 스쿼트 80kg 5회 5세트", [("벤치", 60, 3, 10), ("스쿼트", 80, 5, 5)]),
    ("덤벨 컬 10kg 12회랑 딥스 10회 3세트", [("덤벨 컬", 10, None, 12), ("딥스", None, 3, 10)]),
    ("런지 20회 3세트 덤벨 숄더프레스 10kg 12회 4세트", [("런지", None, 3, 20), ("덤벨 숄더프레스", 10, 4, 12)]),
    ("슈퍼세트로 벤치 60kg 10회 로우 50kg 12회 3세트", [("벤치", 60, 3, 10), ("로우", 50, 3, 12)]),
    # A count written first still belongs to the movement after it.
    ("3세트 벤치프레스 60kg 10회", [("벤치프레스", 60, 3, 10)]),
])
def test_movements_without_punctuation_keep_their_own_numbers(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 스쿼트 80kg 5세트 취소",
    "벤치 60kg 3세트 스쿼트 80kg 5세트, 취소",
    "벤치 60kg 3세트 스쿼트 80kg 5세트 할 예정",
    "내일 벤치 60kg 3세트 스쿼트 80kg 5세트",
])
def test_a_refusal_or_plan_still_covers_the_whole_run(model, offline, text):
    assert offline(text) == []
    assert model(text, ("벤치", 60, 3, None), ("스쿼트", 80, 5, None)) == []


@pytest.mark.parametrize("ending", ["하고 쉬었어", "하고 힘들어서 포기", "했어. 그냥 쉬었어"])
def test_resting_after_a_finished_run_keeps_both(model, offline, ending):
    text = "벤치 60kg 3세트 스쿼트 80kg 5세트 " + ending
    expected = [("벤치", 60, 3, None), ("스쿼트", 80, 5, None)]
    assert offline(text) == expected
    assert model(text, *expected) == expected


def test_a_plan_at_the_end_of_a_run_is_not_split_off_as_done(offline):
    assert offline("벤치 60kg 3세트 함 내일 스쿼트 80kg 5세트") == [("벤치", 60, 3, None)]


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 함 내일 스쿼트 80kg 5세트",
    "벤치 60kg 3세트 함 모레는 스쿼트 80kg 5세트",
    "벤치 60kg 3세트 했네 내일은 스쿼트 80kg 5세트",
    "벤치 60kg 3세트 완료 다음 주에 스쿼트 80kg 5세트 예정",
    "벤치 60kg 3세트 함 스쿼트는 내일 80kg 5세트 할 예정",
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 할 예정",
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 하기로 함",
])
def test_a_plan_after_a_finished_lift_is_not_a_record(model, offline, text):
    done = ("벤치", 60, 3, None)
    assert offline(text) == [done]
    assert model(text, done, ("스쿼트", 80, 5, None)) == [done]


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 완료 예정",
    "벤치 60kg 3세트 완료 내일 할 예정",
    "벤치 60kg 3세트 완료 후 스쿼트 80kg 5세트 할 예정",
    "벤치 60kg 3세트 완료 못 하면 내일 스쿼트 80kg 5세트 할 예정",
])
def test_planning_to_finish_a_lift_is_not_finishing_it(model, offline, text):
    assert offline(text) == []
    assert model(text, ("벤치", 60, 3, None)) == []


@pytest.mark.parametrize("ending", ["", " 내일 스쿼트 80kg 5세트"])
def test_two_finished_lifts_are_kept_with_or_without_a_plan_after_them(model, offline, ending):
    text = "벤치 60kg 3세트 함 로우 50kg 4세트 함" + ending
    done = [("벤치", 60, 3, None), ("로우", 50, 4, None)]
    assert offline(text) == done
    assert model(text, *done, *([("스쿼트", 80, 5, None)] if ending else [])) == done


@pytest.mark.parametrize("text", [
    "벤치 60kg 3세트 함 내일 쉬려고 스쿼트 80kg 5세트도 함",
    # Found in review: a plan word that is about something else than the second lift.
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 무릎 조심해야겠다",
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 내일은 휴식",
    "벤치 60kg 3세트 함 스쿼트 80kg 5세트 더 할 걸 그랬다",
    "벤치 60kg 3세트 함 내일 못 가서 스쿼트 80kg 5세트 미리 함",
    "벤치 60kg 3세트 함 내일 쉬니까 스쿼트 80kg 5세트",
    "벤치 60kg 3세트 함 스쿼트는 자세 연습하려고 80kg 5세트 가볍게 함",
])
def test_a_mention_of_tomorrow_does_not_undo_a_lift_reported_after_it(model, text):
    done = [("벤치", 60, 3, None), ("스쿼트", 80, 5, None)]
    assert model(text, *done) == done


@pytest.mark.parametrize("text, expected", [
    ("스쿼트 100kg 못할 것 같았는데 성공했어", ("스쿼트", 100, None, None)),
    ("스쿼트 100kg 못할 것 같았지만 결국 해냈어", ("스쿼트", 100, None, None)),
    ("스쿼트 100kg 못할 것 같았는데 성공했어, 5회 3세트", ("스쿼트", 100, 3, 5)),
    ("스쿼트 100kg 못할 것 같았는데 5회 3세트 성공했어", ("스쿼트", 100, 3, 5)),
    ("스쿼트 100kg 포기할까 하다가 5회 3세트 성공했어", ("스쿼트", 100, 3, 5)),
    ("스쿼트 못할 것 같았는데 5세트 성공했어", ("스쿼트", None, 5, None)),
    ("스쿼트 100kg 못할 것 같았는데 80kg 5회 성공했어", ("스쿼트", 80, None, 5)),
])
def test_a_doubted_attempt_that_succeeded_is_kept(model, offline, text, expected):
    assert offline(text) == [expected]
    assert model(text, expected) == [expected]


@pytest.mark.parametrize("text", [
    "스쿼트 100kg 못할 것 같았는데 역시 실패했어",
    "스쿼트 100kg 못할 것 같았는데 결국 성공 못 했어",
    "스쿼트 100kg 못할 것 같아서 안 했어",
    "스쿼트 100kg 못할 것 같았는데 했다가 실패했어",
    "스쿼트 100kg 못할 것 같았는데 성공할뻔했지만 실패했어",
    "스쿼트 100kg는 취소. 못할 것 같았는데 식단은 성공했어",
    "내일 스쿼트 100kg 못할 것 같은데 성공했으면 좋겠다",
])
def test_doubt_without_success_is_not_a_record(model, offline, text):
    assert offline(text) == []
    assert model(text, ("스쿼트", 100, None, None)) == []
