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
    ("스쿼트를 하다가 무거워서 80kg 5회 3세트로 바꿨어", "스쿼트"),
    ("벤치 60kg 많이 할 수 없어서 가볍게 10회 3세트 했어", "벤치"),
    ("벤치 3세트는 자극 생각만 하면서 했어", "벤치"),
    ("푸시업 장난이 아니었어, 20회 3세트", "푸시업"),
])
def test_adjusting_or_describing_a_lift_does_not_remove_it(model, text, name):
    assert model(text, name) == [name]


@pytest.mark.parametrize("text, name", [
    ("스쿼트 100kg 하려던 걸 무릎 통증 때문에 80kg 5회 3세트 했어", "스쿼트"),
    ("벤치 60kg 5세트 하려던 걸 시간 부족으로 3세트만 했어", "벤치"),
    ("스쿼트 80kg 5세트를 무릎이 아파서 60kg 3세트로 바꿨어", "스쿼트"),
    ("스쿼트 80kg 5회 5세트 하면서 힘들다는 생각만 했어", "스쿼트"),
    ("스쿼트 80kg 5회 5세트 하면서 집에 가는 생각만 했어", "스쿼트"),
    ("스쿼트 100kg는 할 수 없어서 80kg 5회 5세트", "스쿼트"),
    ("스쿼트 100kg는 할 수 없었지만 80kg 5회 5세트", "스쿼트"),
    ("스쿼트 80kg 5세트 후 무릎이 아파서 런지는 할 수 없었어", "스쿼트"),
    ("벤치 60kg 10회 3세트 시간이 없어서 많이 할 수 없었어", "벤치"),
    ("벤치 60kg 10회 3세트 무겁게는 할 수 없었어", "벤치"),
    ("벤치 60kg 3세트가 아니었고 실제로는 65kg 3세트였어", "벤치"),
])
def test_a_reason_or_a_smaller_load_does_not_drop_the_lift(model, offline, text, name):
    assert model(text, name) == [name]
    assert [record[0] for record in offline(text)] == [name]


@pytest.mark.parametrize("text, reported, kept", [
    ("벤치가 아니라 스쿼트 80kg 5세트 했어", ["벤치프레스", "스쿼트"], "스쿼트"),
    ("벤치가 아니었어. 스쿼트 80kg 5세트였어", ["벤치프레스", "스쿼트"], "스쿼트"),
    ("인클라인 벤치가 아니었고 스쿼트 80kg 5세트 했어", ["인클라인 벤치프레스", "스쿼트"], "스쿼트"),
    ("벤치 60kg 3세트 아니에요 스쿼트 80kg 5세트 했어요", ["벤치", "스쿼트"], "스쿼트"),
    ("스쿼트 5세트 하려던걸 벤치 60kg 3세트로 했습니다", ["스쿼트", "벤치"], "벤치"),
    ("레그 프레스는 생각만 하고 스쿼트 80kg 5세트 했어", ["레그프레스", "스쿼트"], "스쿼트"),
    ("오늘 스쿼트를 런지 20회 3세트로 대체하였습니다", ["스쿼트", "런지"], "런지"),
])
def test_short_two_word_and_polite_forms(model, offline, text, reported, kept):
    assert model(text, *reported) == [kept]
    assert [record[0] for record in offline(text)] == [kept]


def test_an_exchange_after_a_finished_lift_keeps_the_finished_one(model):
    text = "벤치 60kg 3세트 하고 스쿼트를 런지 20회 3세트로 바꿨어"
    assert model(text, "벤치", "스쿼트", "런지") == ["벤치", "런지"]


def test_a_planned_attempt_that_succeeded_stays(model):
    text = "데드리프트 140kg 1회 하려던 거 드디어 성공했고 벤치 60kg 5회 3세트 했어"
    assert model(text, "데드리프트", "벤치") == ["데드리프트", "벤치"]


@pytest.mark.parametrize("text", [
    "벤치 60kg 10회 3세트 하려던 거 완료하고 스쿼트 80kg 5세트 했어",
    "벤치 60kg 3세트, 실패가 한두 번이 아니었지만 스쿼트 80kg 5세트 했어",
    "벤치 60kg 3세트 더 할 수 없어서 마무리, 스쿼트 80kg 5세트",
    "벤치 60kg 3세트, 최고 기록이 아니었지만 스쿼트 80kg 5세트도 했어",
    "벤치 5세트를 하다가 스쿼트 80kg 3세트로 바꿨어",
])
def test_two_finished_lifts_both_stay(model, text):
    assert model(text, "벤치", "스쿼트") == ["벤치", "스쿼트"]


@pytest.mark.parametrize("text, reported, expected", [
    ("스쿼트 80kg 5세트는 했지만 런지는 할 수 없었어", ["스쿼트", "런지"], ["스쿼트"]),
    ("벤치 60kg 5세트 했고 런지 3세트는 무릎이 아파서 할 수 없었어", ["벤치", "런지"], ["벤치"]),
    ("턱걸이가 아닌 푸시업 10회 3세트", ["턱걸이", "푸시업"], ["푸시업"]),
    ("벤치 60kg 10회 3세트. 별거 아니었어. 스쿼트 80kg 5회 5세트", ["벤치", "스쿼트"], ["벤치", "스쿼트"]),
    ("벤치 60kg 10회 3세트, 5kg 원판이 없어서 더 무겁게 할 수 없었어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트, 1세트는 제대로 할 수 없었어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 4세트, 5세트는 할 수 없었어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 4세트 하고 5세트는 할 수 없었어", ["벤치"], ["벤치"]),
    ("벤치 100kg 5회는 할 수 없었고 3회 3세트 했어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트 했는데 5세트가 아니었어", ["벤치"], ["벤치"]),
    ("벤치 60kg 10회 3세트, 힘들어서 5회 1세트는 할 수 없었어", ["벤치"], ["벤치"]),
])
def test_a_denial_covers_only_what_it_is_attached_to(model, text, reported, expected):
    assert model(text, *reported) == expected


@pytest.mark.parametrize("text, dropped, kept", [
    # Given up beforehand.
    ("스쿼트 못할 것 같아서 벤치 60kg 3세트 했어", "스쿼트", [("벤치", 60, 3, None)]),
    ("스쿼트 80kg 5세트는 못 할 거 같아서 벤치 60kg 3세트 했어", "스쿼트", [("벤치", 60, 3, None)]),
    ("데드리프트는 허리가 아파서 못할 것 같아서 풀업 10회 4세트 했어", "데드리프트", [("풀업", None, 4, 10)]),
    ("스쿼트 못하겠어서 벤치 60kg 3세트 했어", "스쿼트", [("벤치", 60, 3, None)]),
    # Left out.
    ("스쿼트 없이 벤치 60kg 10회 3세트 했어", "스쿼트", [("벤치", 60, 3, 10)]),
    ("무릎이 아파서 스쿼트 없이 벤치 60kg 10회 3세트 했어", "스쿼트", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 3세트 하고 스쿼트 없이 런지 20회 3세트 했어", "스쿼트", [("벤치", 60, 3, None), ("런지", None, 3, 20)]),
    # Taken back or misreported.
    ("벤치 60kg 3세트 했어, 아니다 스쿼트 80kg 5세트 했어", "벤치", [("스쿼트", 80, 5, None)]),
    ("벤치 60kg 3세트 했어. 아니다, 레그 프레스 100kg 5세트 했어", "벤치", [("레그 프레스", 100, 5, None)]),
    ("벤치 60kg 3세트라고 적었는데 사실 스쿼트 60kg 3세트였어", "벤치", [("스쿼트", 60, 3, None)]),
    ("벤치라고 썼지만 실제로는 스쿼트 80kg 5세트 했어", "벤치", [("스쿼트", 80, 5, None)]),
    # Exchanged for a machine lift.
    ("스쿼트 5세트를 힙어덕션 40kg 3세트로 바꿨어", "스쿼트", [("힙어덕션", 40, 3, None)]),
    # Not possible after another lift was finished.
    ("스쿼트 80kg 5세트 후 무릎이 아파서 런지는 할 수 없었어", "런지", [("스쿼트", 80, 5, None)]),
    ("스쿼트 80kg 5세트 한 뒤에 런지는 못했어", "런지", [("스쿼트", 80, 5, None)]),
    ("벤치 60kg 3세트 후 스쿼트는 못할 것 같아서 런지 20회 3세트 했어", "스쿼트",
     [("벤치", 60, 3, None), ("런지", None, 3, 20)]),
    # Everyday variations found in review.
    ("피곤해서 스쿼트 없이 벤치 60kg 10회 3세트 했어", "스쿼트", [("벤치", 60, 3, 10)]),
    ("무릎 통증으로 스쿼트 없이 벤치 60kg 10회 3세트 했어", "스쿼트", [("벤치", 60, 3, 10)]),
    ("스쿼트는 무릎 때문에 못할 것 같아서 벤치 60kg 3세트 했어", "스쿼트", [("벤치", 60, 3, None)]),
    ("스쿼트는 도저히 못할 것 같아서 벤치 60kg 3세트 했어", "스쿼트", [("벤치", 60, 3, None)]),
    ("벤치 60kg 3세트 했어, 아 아니다 스쿼트 80kg 5세트 했어", "벤치", [("스쿼트", 80, 5, None)]),
    ("오늘 벤치 했어. 아니다, 스쿼트 80kg 5세트 했어", "벤치", [("스쿼트", 80, 5, None)]),
    ("벤치 60kg 3세트로 적었는데 사실 스쿼트 60kg 3세트였어", "벤치", [("스쿼트", 60, 3, None)]),
    ("벤치 60kg 3세트라고 했는데 사실 스쿼트 60kg 3세트였어", "벤치", [("스쿼트", 60, 3, None)]),
    ("스쿼트를 벤치로 바꿔서 60kg 10회 3세트 했어", "스쿼트", [("벤치", 60, 3, 10)]),
])
def test_a_lift_given_up_left_out_or_misreported_is_dropped(model, offline, text, dropped, kept):
    names = [record[0] for record in kept]
    assert offline(text) == kept
    assert model(text, dropped, *names) == names


@pytest.mark.parametrize("text, reported", [
    ("스쿼트 100kg 못할 것 같아서 80kg 5회 5세트 했어", ["스쿼트"]),
    ("스쿼트 5세트는 못할 것 같아서 3세트만 했어", ["스쿼트"]),
    ("벤치 60kg 3세트 더 못할 것 같아서 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 하고 더는 못할 것 같아서 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트, 힘들어서 못할 것 같아서 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("스쿼트 후 런지 없이 벤치 60kg 3세트 했어", ["스쿼트", "벤치"]),
    ("바벨 컬 20kg 10회 3세트 스윙 없이 로우 40kg 10회 3세트", ["바벨 컬", "로우"]),
    ("벤치 없이 바닥에서 덤벨프레스 20kg 10회 3세트 했어", ["덤벨 벤치프레스"]),
    ("스트랩 없이 데드리프트 100kg 5회 3세트", ["데드리프트"]),
    ("벤치 60kg 3세트 했어, 아니다 스쿼트도 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 했어, 아니다 스쿼트 67.5kg 5세트도 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 했어, 아니다 싶어서 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    # Which of the two was taken back is unclear, so neither is lost.
    ("벤치 60kg 3세트 하고 런지 20회 3세트 했어, 아니다 스쿼트 80kg 5세트 했어", ["벤치", "런지", "스쿼트"]),
    ("벤치 60kg 3세트라고 적었는데 사실 스쿼트 67.5kg 5세트도 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트라고 적었는데 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트라고 적었는데 사실 스쿼트 80kg 5세트 하려고 했어", ["벤치"]),
    ("벤치 60kg 3세트라고 적었는데 사실 4세트였어", ["벤치"]),
    ("스쿼트 80kg 5세트 후 런지는 제대로 할 수 없었어", ["스쿼트", "런지"]),
    ("스쿼트 80kg 5세트 후 런지 할 수 없을 때까지 했어", ["스쿼트", "런지"]),
    ("벤치 60kg 10회 4세트 5세트는 못할 것 같아서 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 했어, 5세트도 했나, 아니다 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    # Real sets that the first version of this fix lost.
    ("벤치 60kg 10회 3세트 후 70kg는 못할 것 같아서 딥스 10회 3세트 했어", ["벤치", "딥스"]),
    ("벤치 60kg 3세트 스쿼트 80kg 5세트 했어, 아니다 스쿼트 85kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 스쿼트 80kg 5세트라고 적었는데 사실 스쿼트 80kg 4세트였어", ["벤치", "스쿼트"]),
    ("스쿼트 후에 런지 없이 벤치 60kg 3세트 했어", ["스쿼트", "벤치"]),
    ("벤치 60kg 10회 3세트 했어, 아니다 딥스 10회 3세트 더했어", ["벤치", "딥스"]),
    ("벤치 60kg 10회 3세트 했어. 아니다, 그 전에 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트 하면서 많이 힘들어 했어, 아니다 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("벤치 60kg 3세트로 했는데 사실 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"]),
    ("스쿼트를 마친 뒤 벤치로 바꿔서 60kg 10회 3세트 했어", ["스쿼트", "벤치"]),
    ("스쿼트를 하다가 벤치로 바꿔서 60kg 10회 3세트 했어", ["스쿼트", "벤치"]),
    # The model may name the replacement after the lift that was given up.
    ("벤치프레스는 못할 것 같아서 덤벨 프레스 20kg 10회 3세트 했어", ["덤벨 벤치프레스"]),
    ("벤치프레스를 덤벨 프레스로 바꿔서 20kg 10회 3세트 했어", ["덤벨 벤치프레스"]),
])
def test_similar_wording_never_loses_a_finished_lift(model, text, reported):
    assert model(text, *reported) == reported


@pytest.mark.parametrize("text, expected", [
    ("스쿼트 100kg 못할 것 같아서 80kg 5회 5세트 했어", [("스쿼트", 80, 5, 5)]),
    ("스쿼트 5세트는 못할 것 같아서 3세트만 했어", [("스쿼트", None, 3, None)]),
    ("벤치 60kg 10회 3세트 후 70kg는 못할 것 같아서 딥스 12회 4세트 했어", [("벤치", 60, 3, 10), ("딥스", None, 4, 12)]),
    ("벤치 60kg 10회 3세트 후 5세트는 못했어", [("벤치", 60, 3, 10)]),
    ("벤치 60kg 3세트 했어요, 아니다 벤치 60kg 4세트 했어요", [("벤치", 60, 4, None)]),
    ("벤치 60kg 3세트 했어\n런지 20회 3세트 했어, 아니다 스쿼트 80kg 5세트 했어",
     [("벤치", 60, 3, None), ("스쿼트", 80, 5, None)]),
    ("스쿼트 없이 벤치 60kg 3세트 하고 스쿼트 80kg 5세트도 했어", [("벤치", 60, 3, None), ("스쿼트", 80, 5, None)]),
])
def test_numbers_stay_with_the_lift_that_was_done(offline, text, expected):
    assert offline(text) == expected


@pytest.mark.parametrize("text, reported, expected", [
    ("레그 익스텐션 없이 레그 프레스 100kg 10회 3세트 했어", ["레그 익스텐션", "레그 프레스"], ["레그 프레스"]),
    ("12월 29일 벤치 60kg 3세트 했어, 아니다 스쿼트 80kg 5세트 했어", ["벤치", "스쿼트"], ["스쿼트"]),
    ("벤치 60kg 10회 3세트 후 스쿼트 못했지만 런지 20회 3세트 했어", ["벤치", "스쿼트", "런지"], ["벤치", "런지"]),
    ("벤치프레스는 못 하고 덤벨 숄더프레스 10kg 10회 3세트 했어",
     ["덤벨 벤치프레스", "덤벨 숄더프레스"], ["덤벨 숄더프레스"]),
])
def test_only_the_denied_lift_of_several_is_dropped(model, text, reported, expected):
    assert model(text, *reported) == expected
