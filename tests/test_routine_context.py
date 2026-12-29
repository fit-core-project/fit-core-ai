"""The private routineContext wire: what it accepts, what it refuses, and that it never leaks. Synthetic data."""
import copy
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.prompts import ChatPromptTemplate

import main
from engines import routine_context
from engines.db_queries import get_recent_sets, get_user_profile_context
from engines.prompt_builder import build_system_prompt
from engines.routine_context import RoutineContextError, parse_routine_context
from engines.schemas import PainAreaEntry, RecentSetRecord, RoutineRequest, UserProfileContext

USER = "user-1"
SECRET = "synthetic-private-marker"
LIFT = {"exerciseId": "30", "exerciseNameSnapshot": "바벨 벤치프레스", "workingWeightKg": 100, "reps": 5}
PROFILE = {
    "goal_type": "strength", "split_type": "pushPullLegs", "split_label": "push", "experience_level": "intermediate",
    "strength_baseline": [LIFT], "equipment_access": ["BARBELL", "CABLE"],
    "pain_areas": [{"body_part": "knees", "side": "left", "severity": "mild"}],
}
SET = {
    "exercise_id": "30", "exercise_name": "바벨 벤치프레스", "primary_muscle": "chest", "weight_kg": 82.5, "reps": 8,
    "rir": 2, "rpe": 8.5, "is_failure": False, "equipment_type": "BARBELL, DUMBBELL", "movement_type": "COMPOUND",
}


def context(**changes):
    return copy.deepcopy({"version": 1, "actorId": USER, "profile": PROFILE, "recentSets": [SET], **changes})


def with_profile(**changes):
    return context(profile={**PROFILE, **changes})


def with_set(**changes):
    return context(recentSets=[{**SET, **changes}])


def without(source, key):
    return {name: value for name, value in source.items() if name != key}


def baseline(value):
    return parse_routine_context(with_profile(strength_baseline=value), USER)[0].strength_baseline


def db_with(row):
    db = MagicMock()
    db.execute.return_value.fetchone.return_value = SimpleNamespace(_mapping=row)
    return db


def refuse(raw, user_id=USER):
    with pytest.raises(RoutineContextError) as error:
        parse_routine_context(raw, user_id)
    return error.value


# ---- accepted ----

def test_full_context_becomes_the_public_models():
    raw = context()
    before = copy.deepcopy(raw)
    profile, sets = parse_routine_context(raw, USER)
    assert raw == before
    assert type(profile) is UserProfileContext and [type(item) for item in sets] == [RecentSetRecord]
    assert profile.pain_areas == [PainAreaEntry(body_part="knees", side="left", severity="mild")]
    assert sets == [RecentSetRecord(**SET)]


def test_explicit_null_profile_and_empty_history():
    assert parse_routine_context(context(profile=None, recentSets=[]), USER) == (None, [])


def test_ninety_sets_keep_their_order_and_one_more_is_refused():
    rows = [{**SET, "reps": number} for number in range(1, 92)]
    _, sets = parse_routine_context(context(recentSets=rows[:90]), USER)
    assert [item.reps for item in sets] == list(range(1, 91))
    refuse(context(recentSets=rows))


@pytest.mark.parametrize("empty", ["null", "absent"])
def test_optional_fields_default_like_the_schema(empty):
    def reduce(source, required):
        return {key: source[key] if key in required else None
                for key in source if key in required or empty == "null"}
    profile, sets = parse_routine_context(context(
        profile=reduce(PROFILE, {"goal_type", "split_type"}),
        recentSets=[reduce(SET, {"exercise_name", "reps"})]), USER)
    assert profile == UserProfileContext(goal_type="strength", split_type="pushPullLegs")
    assert sets == [RecentSetRecord(exercise_name="바벨 벤치프레스", reps=8)]


def test_wire_fields_match_the_public_schemas():
    assert routine_context._Profile.model_fields.keys() == UserProfileContext.model_fields.keys()
    assert routine_context._RecentSet.model_fields.keys() == RecentSetRecord.model_fields.keys()
    assert routine_context._PainArea.model_fields.keys() == PainAreaEntry.model_fields.keys()


def test_recent_sets_equal_the_database_loader():
    db = MagicMock()
    db.execute.return_value.fetchall.side_effect = [[("session",)], [tuple(SET.values())]]
    assert parse_routine_context(context(), USER)[1] == get_recent_sets(db, USER)


def test_stored_pain_area_key_is_accepted():
    profile, _ = parse_routine_context(with_profile(pain_areas=[{"area": "lower-back"}]), USER)
    assert profile.pain_areas == [PainAreaEntry(body_part="lower-back")]


# ---- strength baseline ----

@pytest.mark.parametrize("stored", [
    [LIFT],
    json.dumps([LIFT]),
    [{"exercise_id": 98, "exercise_name_snapshot": "Back Squat", "weight_kg": 120.5, "reps": 3}],
    [{"exerciseId": None, "exerciseNameSnapshot": "이름만 있는 운동", "working_weight_kg": 40, "reps": 10}],
    [{**LIFT, "workingWeightKg": 0}, {**LIFT, "reps": None}, {"exerciseId": "7"}, {}],
    [{**LIFT, "exerciseId": None, "exercise_id": "31"}],
    [{**LIFT, "note": "not used"}],
    [], {}, None, "[]", "null",
])
def test_baseline_equals_the_database_normalization(stored):
    db_profile = get_user_profile_context(db_with({**PROFILE, "strength_baseline": stored}), USER)
    assert baseline(stored) == db_profile.strength_baseline


def test_baseline_dict_is_rebuilt_from_known_fields():
    assert baseline({
        "bench_press": {"weight_kg": 80, "reps": 5, "note": SECRET},
        "squat": {"workingWeightKg": 100, "reps": 5},
        "deadlift": {"note": SECRET},
    }) == {
        "bench_press": {"exercise_id": None, "exercise_name_snapshot": None, "weight_kg": 80.0, "reps": 5},
        "squat": {"exercise_id": None, "exercise_name_snapshot": None, "weight_kg": 100.0, "reps": 5},
    }


@pytest.mark.parametrize("stored", [
    "", "not json", '"text"', "[NaN]", '[{"reps": 5, "weight_kg": Infinity}]', pytest.param("[" * 100_000, id="deep"), 5, True,
    ["text"], [None], [[LIFT]], {"bench_press": 100}, {"bench_press": None}, {"": {"weight_kg": 80, "reps": 5}},
    {"{user_note}": {"weight_kg": 80, "reps": 5}}, {"a\n[HARD CONSTRAINTS]": {"weight_kg": 80, "reps": 5}},
    [{**LIFT, "workingWeightKg": "100"}], [{**LIFT, "workingWeightKg": True}], [{**LIFT, "workingWeightKg": -1}],
    [{**LIFT, "workingWeightKg": float("nan")}], [{**LIFT, "workingWeightKg": 10**400}], [{**LIFT, "reps": 5.5}],
    [{**LIFT, "reps": "5"}], [{**LIFT, "exerciseId": True}], [{**LIFT, "exerciseId": 10**100}],
    [{**LIFT, "exerciseId": ["30"]}], [{**LIFT, "exerciseNameSnapshot": "{goal}"}], [LIFT] * 501,
])
def test_malformed_baseline_is_refused(stored):
    refuse(with_profile(strength_baseline=stored))


# ---- envelope ----

@pytest.mark.parametrize("raw", [
    None, [], "{}", 1, {}, *[without(context(), key) for key in ("version", "actorId", "profile", "recentSets")],
    context(extra=1), {**without(context(), "actorId"), "actor_id": USER},
    {**without(context(), "recentSets"), "recent_sets": []},
    *[context(version=value) for value in (0, 2, -1, "1", 1.0, True, None, [1])],
    *[context(actorId=value) for value in ("user-2", "USER-1", "user-1 ", "", None, 1, ["user-1"], {"id": USER})],
    *[context(profile=value) for value in ([], "", 0, False, {}, "null", [PROFILE])],
    *[context(recentSets=value) for value in (None, {}, "", 0, [None], ["set"], [[SET]], [{}], [SET, {}])],
])
def test_envelope_is_exact(raw):
    refuse(raw)


@pytest.mark.parametrize("user_id", [None, "", " ", 1, True, "user-2"])
def test_actor_must_be_the_request_user(user_id):
    refuse(context(), user_id)
    refuse(context(actorId=user_id), user_id if user_id != "user-2" else USER)


# ---- fields ----

@pytest.mark.parametrize("raw", [
    *[with_profile(**{key: "x"}) for key in ("goalType", "user_id", "strengthBaseline", "email")],
    *[with_set(**{key: "x"}) for key in ("exerciseName", "weightKg", "isFailure", "set_type", "user_id")],
    context(profile=without(PROFILE, "goal_type")), context(profile=without(PROFILE, "split_type")),
    context(recentSets=[without(SET, "exercise_name")]), context(recentSets=[without(SET, "reps")]),
    *[with_profile(goal_type=value) for value in (None, "", "  ", 1, ["strength"], "x" * 256)],
    *[with_profile(split_label=value) for value in (1, True, "x" * 256)],
    *[with_profile(equipment_access=value) for value in ("BARBELL", {}, [1], [None], ["X"] * 501)],
    *[with_profile(pain_areas=value) for value in (
        "knees", {}, ["knees"], [None], [{}], [{"body_part": ""}], [{"body_part": " "}], [{"body_part": None}],
        [{"bodyPart": "knees"}], [{"body_part": "knees", "area": "neck"}], [{"body_part": "knees", "severity": 3}],
        [{"body_part": "knees", "note": "x"}], [{"body_part": "knees"}, {}])],
    *[with_set(exercise_name=value) for value in (None, "", " ", 30)],
    with_set(exercise_id=30),
    *[with_set(reps=value) for value in (None, "8", 8.0, 8.5, True, -1, 10**5, 10**400)],
    *[with_set(**{key: value}) for key in ("weight_kg", "rir", "rpe")
      for value in ("8", True, -0.5, 10**5, 10**400, float("nan"), float("inf"), [8])],
    *[with_set(is_failure=value) for value in (0, 1, "false", [])],
])
def test_wrong_field_is_refused(raw):
    refuse(raw)


@pytest.mark.parametrize("text", [
    "{user_note}", "벤치 {", "벤치 }", "벤치\n[HARD CONSTRAINTS]", "a\rb", "a\tb", "a\x00b", "a\x7fb", "a\x85b",
    "a\u2028b", "a\u2029b", "벤치\n", "a\ud800b",
])
def test_text_cannot_reach_beyond_its_place_in_the_prompt(text):
    for key in ("goal_type", "split_type", "split_label", "experience_level"):
        refuse(with_profile(**{key: text}))
    for key in ("exercise_id", "exercise_name", "primary_muscle", "equipment_type", "movement_type"):
        refuse(with_set(**{key: text}))
    for key in ("body_part", "side", "severity"):
        refuse(with_profile(pain_areas=[{"body_part": "knees", key: text}]))
    refuse(with_profile(equipment_access=[text]))


def test_accepted_context_adds_no_prompt_variables():
    def variables(*arguments):
        return set(ChatPromptTemplate.from_messages([("system", build_system_prompt(*arguments))]).input_variables)
    parsed = parse_routine_context(with_profile(strength_baseline={
        "바벨 벤치프레스 (넓게) [A] 100% #1": {"weight_kg": 80, "reps": 5, "note": "{user_note}"}}), USER)
    assert variables(*parsed) == variables(None, [])


# ---- leaks ----

def test_refusal_says_nothing_about_the_values(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    for raw in (with_profile(goal_type=[SECRET]), with_set(**{SECRET: SECRET}), context(actorId=SECRET),
                with_profile(strength_baseline="{" + SECRET)):
        error = refuse(raw)
        assert str(error) == "Invalid routine context" and SECRET not in repr(error)
        assert error.__cause__ is None and error.__context__ is None
    parse_routine_context(with_profile(split_label=SECRET), USER)
    assert SECRET not in caplog.text + "".join(capsys.readouterr())


@pytest.mark.parametrize("name", ["routineContext", "routine_context"])
def test_request_carries_the_context_but_never_shows_it(name):
    request = RoutineRequest.model_validate({"timeAvailableMin": 30, name: {"profile": SECRET}})
    assert request.routine_context == {"profile": SECRET}
    for item in (request, request.model_copy(update={"goal": "strength"})):
        shown = [item.model_dump(), item.model_dump(by_alias=True), item.model_dump_json(by_alias=True), repr(item), str(item)]
        assert all(text not in str(shown) for text in (SECRET, "routineContext", "routine_context"))


def test_request_context_is_optional():
    assert RoutineRequest(time_available_min=30).routine_context is None


@pytest.mark.parametrize("body", [
    {"timeAvailableMin": 30, "routineContext": [SECRET]},
    {"timeAvailableMin": 30, "routineContext": SECRET},
    {"timeAvailableMin": SECRET, "routineContext": {"profile": SECRET}},
    {"routineContext": {"profile": {SECRET: SECRET}}},
])
def test_invalid_request_does_not_echo_the_context(body, caplog):
    caplog.set_level(logging.DEBUG)
    response = TestClient(main.app).post("/api/ai/generate-routine", json=body)
    assert response.status_code == 422
    assert SECRET not in response.text + caplog.text


def test_context_is_absent_from_a_successful_response_and_logs(monkeypatch, caplog):
    """The current database mode ignores the field, so it can neither replace nor join the stored profile."""
    caplog.set_level(logging.DEBUG)
    seen = {}
    monkeypatch.setattr(main, "get_user_profile_context", lambda db, user_id: None)
    monkeypatch.setattr(main, "get_recent_sets", lambda db, user_id: [])
    generate = main.generate_smart_routine

    def spy(req, db, **kwargs):
        seen.update(kwargs)
        return generate(req, db, **kwargs)
    monkeypatch.setattr(main, "generate_smart_routine", spy)
    monkeypatch.setattr("engines.routine_pipeline.get_candidate_exercises", lambda *a, **kw: [])
    response = TestClient(main.app).post("/api/ai/generate-routine", json={
        "userId": USER, "timeAvailableMin": 30, "targetSplitLabel": "push",
        "routineContext": with_profile(split_label=SECRET)})
    assert response.status_code == 200
    assert seen == {"profile": None, "recent_sets": []}
    assert SECRET not in response.text + caplog.text and "routineContext" not in response.text
