"""A routine is only short or unbalanced when a limit makes it so.

Repair, time trim and set cap may each take an exercise out. These tests check that a safe, distinct candidate that
fits every limit is still used afterwards, and that a plan stays short where a limit really asks for it.
All rows are synthetic and everything goes through the public pipeline.
"""
from itertools import product
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import Session

from engines.llm_parser import guard_replacement_warning
from engines.prescription.adjustments import (
    _calculate_max_total_sets,
    _max_sets_for_exercise,
    _target_exercise_count,
)
from engines.prescription.estimator import estimate_routine_time_min
from engines.prescription.params import _prescription_params_for_exercise
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import LLMExercisePlan, LLMRoutineOutput, PainAreaEntry, RoutineRequest


def _row(cid, name, muscle, movement="COMPOUND", equipment="MACHINE", triggers=None, secondary=None, **extra):
    return {
        "id": cid, "name_kr": name, "name_en": None, "primary_muscle": muscle, "secondary_muscle": secondary,
        "equipment_req": equipment, "difficulty_tier": 2, "efficiency_tier": 3,
        "pain_triggers": triggers, "movement_type": movement, **extra,
    }


def _plan(row, sets, rest):
    return LLMExercisePlan(
        exercise_id=row["id"], exercise_name=row["name_kr"], movement_type=row["movement_type"],
        primary_muscles=[row["primary_muscle"]], equipment_type=row["equipment_req"], target_reps=10, sets=sets,
        rest_time_sec=rest, exercise_rationale="모델이 고른 운동",
    )


def _serve(rows, picks, *, sets=2, rest=90, minutes=30, split="push", warnings=(), **request):
    """The public pipeline on a model answer with these picks. An id without a row is made up by the model."""
    known = {row["id"]: row for row in rows}
    each = sets if isinstance(sets, list) else [sets] * len(picks)
    output = LLMRoutineOutput(
        total_estimated_time=30, summary_title="테스트 루틴", rationale_summary=["테스트"], warnings=list(warnings),
        exercises=[_plan(known.get(cid) or _row(cid, "없는 운동", "chest"), n, rest) for cid, n in zip(picks, each)],
    )
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: output)
    req = RoutineRequest(target_split_label=split, time_available_min=minutes, **request)
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", return_value=llm) as get_llm:
        draft = generate_smart_routine(req, MagicMock(spec=Session), profile=None, recent_sets=[])
    assert get_llm.call_count == 1   # filling a routine never costs another model call
    return draft


def _sets(draft):
    return {block.exercise_id: len(block.prescription) for block in draft.routine_blocks}


def _left_out(name):
    return f"시간 예산에 맞추기 위해 {name} 운동을 제외했습니다."


def _assert_success_within(draft, minutes, goal="hypertrophy"):
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert draft.total_estimated_time <= minutes
    assert sum(_sets(draft).values()) <= _calculate_max_total_sets(minutes, goal)
    assert len({b.exercise_name for b in draft.routine_blocks}) == len(draft.routine_blocks)
    assert len(draft.routine_blocks) <= _target_exercise_count(minutes)


PRESS = _row("press", "머신 체스트 프레스", "chest")
OHP = _row("ohp", "덤벨 숄더 프레스", "front-deltoids", equipment="DUMBBELL")
PUSHDOWN = _row("pushdown", "케이블 푸시다운", "triceps", "ISOLATION", "CABLE")


# --- a replacement that the time trim took out again -------------------------------------

@pytest.mark.parametrize("bad_row,limits", [
    (None, {}),
    (_row("bad", "벤치 딥스", "triceps", equipment="BODYWEIGHT", triggers="wrists"),
     {"pain_areas": [PainAreaEntry(body_part="왼쪽 손목 통증")]}),
    (_row("bad", "라잉 트라이셉스 익스텐션", "triceps", "ISOLATION", "BARBELL"), {"equipment": ["BARBELL"]}),
], ids=["made up", "pain", "equipment"])
def test_replacement_lost_to_the_models_rest_times_returns(bad_row, limits):
    # The pushdown replaces the invalid pick. The model's 180 s rest pushes it out, the server's own 75 s do not.
    rows = [PRESS, OHP, PUSHDOWN, *([bad_row] if bad_row else [])]
    draft = _serve(rows, ["press", "ohp", "bad"], rest=180, minutes=20, **limits)
    _assert_success_within(draft, 20)
    assert set(_sets(draft)) == {"press", "ohp", "pushdown"}
    assert draft.warnings == [guard_replacement_warning("케이블 푸시다운")]


# --- a server note about an exercise with a longer name ----------------------------------

SQUAT = _row("squat", "바벨 스쿼트", "quadriceps", equipment="BARBELL")
CURL = _row("curl", "라잉 레그 컬", "hamstring", "ISOLATION")
RDL = _row("rdl", "루마니안 데드리프트", "hamstring", equipment="BARBELL", efficiency_tier=2)
DEADLIFT = _row("deadlift", "데드리프트", "lower-back", equipment="BARBELL")


@pytest.mark.parametrize("picks,rest,note", [
    (["curl", "squat", "press", "rdl"], 180, _left_out("루마니안 데드리프트")),
    (["squat", "press", "ghost"], 90, guard_replacement_warning("루마니안 데드리프트")),
], ids=["time trim", "replacement"])
def test_note_about_a_longer_name_does_not_block_the_shorter_one(picks, rest, note):
    rows = [SQUAT, CURL, RDL, DEADLIFT, PRESS]
    draft = _serve(rows, picks, rest=rest, split="custom",
                   target_muscles=["quadriceps", "hamstring", "chest", "lower-back"])
    _assert_success_within(draft, 30)
    assert {b.primary_muscles[0] for b in draft.routine_blocks} == {"quadriceps", "hamstring", "chest", "lower-back"}
    assert draft.warnings == [note]


def test_exercise_the_model_itself_ruled_out_stays_out():
    # Only the server's own notes are safe to read past. This one gives a reason the server cannot check.
    warning = "케이블 푸시다운은 팔꿈치에 부담이 될 수 있어 제외했습니다."
    draft = _serve([PRESS, OHP, PUSHDOWN], ["press", "ohp"], sets=3, warnings=[warning])
    assert set(_sets(draft)) == {"press", "ohp"}
    assert draft.warnings == [warning]
    assert "pushdown" in _sets(_serve([PRESS, OHP, PUSHDOWN], ["press", "ohp"], sets=3))   # it would have fit


# --- the model's own pick, trimmed for time it does not need -----------------------------

CHEST = [
    _row("bench", "바벨 벤치프레스", "chest", equipment="BARBELL"),
    _row("incline", "인클라인 덤벨 프레스", "chest", equipment="DUMBBELL"),
    _row("decline", "디클라인 머신 프레스", "chest"),
    _row("fly", "케이블 플라이", "chest", "ISOLATION", "CABLE"),
    _row("fly2", "케이블플라이", "chest", "ISOLATION", "CABLE"),   # the same movement under another id
]


def test_own_pick_trimmed_for_time_returns_when_nothing_else_is_left():
    picks = ["bench", "incline", "decline", "fly"]
    draft = _serve(CHEST, picks, rest=180, split="chest")
    _assert_success_within(draft, 30)
    assert set(_sets(draft)) == set(picks)
    assert draft.warnings == []   # nothing was left out after all


def test_unused_candidate_still_comes_before_the_trimmed_one():
    # The user already knows that the fly was left out, so a fresh exercise keeps that note true.
    rows = [*CHEST, _row("pec", "펙덱 플라이", "chest", "ISOLATION", efficiency_tier=6)]
    draft = _serve(rows, ["bench", "incline", "decline", "fly"], rest=180, split="chest")
    assert set(_sets(draft)) == {"bench", "incline", "decline", "pec"}
    assert draft.warnings == [_left_out("케이블 플라이")]


# --- a trim that frees more than it needed -------------------------------------------------

@pytest.mark.parametrize("request_fields,expected", [
    ({}, {"bench": 3, "incline": 2}),
    ({"user_note": "가슴 위주로 부탁해요"}, {"bench": 3, "incline": 2}),
    ({"readiness_level": "low"}, {"bench": 2, "incline": 2}),   # short on purpose
    ({"doms_data": {"chest": 1}, "sets": 3}, {"bench": 2, "incline": 2}),   # no extra work for a sore muscle
])
def test_time_freed_by_the_final_trim_goes_to_the_exercises_left(request_fields, expected):
    # Three presses take 21 of 20 minutes with the server's rest times and two take 15.
    draft = _serve(CHEST[:3], ["bench", "incline", "decline"], **{
        "sets": 2, "rest": 60, "minutes": 20, "split": "chest", **request_fields})
    _assert_success_within(draft, 20)
    assert _sets(draft) == expected
    assert draft.warnings[-1] == _left_out("디클라인 머신 프레스")


def test_raising_a_set_never_costs_a_planned_exercise():
    # Six sets are the cap for a 30-minute strength session. A seventh for the squat used to drop the shoulder press.
    rows = [SQUAT, CHEST[0], _row("row", "시티드 로우", "upper-back"), OHP]
    draft = _serve(rows, ["squat", "bench", "row", "ohp"], sets=[1, 2, 2, 1], rest=180, split="full_body",
                   goal="strength")
    _assert_success_within(draft, 30, "strength")
    assert _sets(draft) == {"squat": 1, "bench": 2, "row": 2, "ohp": 1}


# --- a stand-in for another muscle --------------------------------------------------------

# In the pool as the catalog's substitute for a blocked machine. It ranks above most push work, but is no push exercise.
ROW = _row("row", "시티드 로우", "upper-back", score_reasons=["mapped substitute for unavailable equipment"])


def test_only_exercise_of_a_short_session_trains_the_requested_muscle():
    # Ten minutes hold two sets. The row took the place of the unknown id and the set cap then dropped the press.
    draft = _serve([PRESS, OHP, ROW], ["ghost", "press"], minutes=10)
    _assert_success_within(draft, 10)
    assert _sets(draft) == {"press": 2}
    assert draft.warnings == [guard_replacement_warning("머신 체스트 프레스")]


def test_stand_in_gives_way_to_a_missing_requested_muscle():
    draft = _serve([PRESS, OHP, PUSHDOWN, ROW], ["ghost", "press", "ohp"], rest=60, minutes=20)
    _assert_success_within(draft, 20)
    assert set(_sets(draft)) == {"press", "ohp", "pushdown"}
    assert draft.warnings == [guard_replacement_warning("덤벨 숄더 프레스")]


@pytest.mark.parametrize("picks,request_fields", [
    (["row", "press", "ohp"], {}),                                       # the model's own choice
    (["ghost", "press", "ohp"], {"preferred_exercise_ids": ["row"]}),    # the user's own choice
])
def test_chosen_exercise_for_another_muscle_stays(picks, request_fields):
    draft = _serve([PRESS, OHP, PUSHDOWN, ROW], picks, rest=60, minutes=20, **request_fields)
    assert set(_sets(draft)) == {"row", "press", "pushdown"}


# --- a picked muscle without a place in the prompt pool -------------------------------------

BIG = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in ("chest", "upper-back", "quadriceps")
       for i in range(5)]
HIGH_PULL = _row("highpull", "바벨 하이풀", "trapezius", equipment="BARBELL", secondary="hamstring")   # ranks first
SHRUGS = [
    _row("shrug0", "비하인드 백 슈러그", "trapezius", "ISOLATION", "BARBELL", triggers="neck", efficiency_tier=1),
    _row("shrug1", "스미스 슈러그", "trapezius", "ISOLATION", "SMITH_MACHINE", efficiency_tier=1),
    _row("shrug2", "덤벨 슈러그", "trapezius", "ISOLATION", "DUMBBELL"),
    _row("shrug3", "덤벨-슈러그", "trapezius", "ISOLATION", "DUMBBELL"),   # the same movement again
]


@pytest.mark.parametrize("request_fields", [
    {"minutes": 45, "sets": 3, "doms_data": {"hamstring": 3}},   # the first one also loads a very sore muscle
    {"minutes": 20, "rest": 60},                                 # the first one is too long for what is left
], ids=["sore", "too long"])
def test_next_candidate_covers_the_muscle_when_the_first_cannot(request_fields):
    draft = _serve([*BIG, HIGH_PULL, *SHRUGS], ["chest0", "upper-back0", "quadriceps0"], split="custom",
                   target_muscles=["chest", "upper-back", "quadriceps", "trapezius"], equipment=["SMITH_MACHINE"],
                   pain_areas=[PainAreaEntry(body_part="목 디스크")], **request_fields)
    _assert_success_within(draft, request_fields["minutes"])
    assert {cid for cid in _sets(draft) if cid.startswith(("shrug", "high"))} == {"shrug2"}


# --- plans that have to stay short --------------------------------------------------------

@pytest.mark.parametrize("rows,picks,request_fields,expected", [
    # Ten minutes hold two sets, and two single sets of different exercises are no useful session.
    ([PRESS, OHP, PUSHDOWN], ["press", "ohp"], {"minutes": 10}, {"press": 2}),
    # Pain, equipment and dislikes leave one movement, which the catalog lists under three ids.
    ([PRESS, _row("press2", "머신-체스트 프레스", "chest"), _row("press3", "머신체스트프레스", "chest"),
      _row("dips", "평행봉 딥스", "triceps", equipment="BODYWEIGHT", triggers="shoulder"),
      _row("smith", "스미스 머신 프레스", "chest", equipment="SMITH_MACHINE"), PUSHDOWN],
     ["press", "press"],
     {"minutes": 45, "pain_areas": [PainAreaEntry(body_part="어깨 충돌")], "equipment": ["SMITH_MACHINE"],
      "unpreferred_exercise_ids": ["pushdown"]}, {"press": 4}),
    # Three planned sets are not cut to make room for another muscle.
    ([PRESS, OHP, PUSHDOWN], ["press"], {"minutes": 15, "sets": 3}, {"press": 3}),
], ids=["set cap", "one safe movement", "planned sets"])
def test_limits_still_keep_a_plan_short(rows, picks, request_fields, expected):
    draft = _serve(rows, picks, **request_fields)
    _assert_success_within(draft, request_fields["minutes"])
    assert _sets(draft) == expected


# --- no room is left for anything eligible ---------------------------------------------------

GRID = {
    "back": {   # no spare exercise at all, so a set that got lost shows
        "rows": [ROW, _row("pulldown", "랫 풀다운", "upper-back", equipment="CABLE"),
                 _row("tbar", "티바 로우", "upper-back", equipment="LANDMINE"),
                 _row("bent", "바벨 로우", "upper-back", equipment="BARBELL", triggers="lower-back")],
        "main": {"upper-back", "trapezius", "lower-back"},
        "limits": {"pain_areas": [PainAreaEntry(body_part="허리 디스크")]},
        "not eligible": {"bent"},
        "picks": [["row", "pulldown", "tbar"], ["row", "pulldown"], ["ghost", "row", "pulldown"], ["row", "row"],
                  ["bent", "tbar"]],
    },
    "chest": {   # one spare exercise at most
        "rows": [*CHEST, _row("smith", "스미스 머신 프레스", "chest", equipment="SMITH_MACHINE")],
        "main": {"chest"},
        "limits": {"equipment": ["SMITH_MACHINE"]},
        "not eligible": {"smith", "fly2"},
        "picks": [["bench", "incline", "decline", "fly"], ["bench", "incline", "decline"], ["fly", "bench"],
                  ["ghost", "bench", "incline"], ["bench", "smith", "bench"]],
    },
    "push": {
        "rows": [PRESS, OHP, PUSHDOWN, *CHEST[1:], _row("raise", "프론트 레이즈", "front-deltoids", "ISOLATION", "BAND"),
                 _row("dips", "벤치 딥스", "triceps", equipment="BODYWEIGHT", triggers="wrists"),
                 _row("smith", "스미스 머신 프레스", "chest", equipment="SMITH_MACHINE")],
        "main": {"chest", "front-deltoids", "triceps"},
        "limits": {"pain_areas": [PainAreaEntry(body_part="손목 통증")], "equipment": ["SMITH_MACHINE"]},
        "not eligible": {"dips", "smith", "fly2"},
        "picks": [["press", "ohp"], ["press", "incline", "decline", "fly"], ["ghost", "press", "raise"],
                  ["dips", "press", "press"], ["ohp", "smith", "ghost"]],
    },
    "legs": {
        "rows": [SQUAT, CURL, RDL, _row("ext", "레그 익스텐션", "quadriceps", "ISOLATION"),
                 _row("thrust", "힙 쓰러스트", "gluteal"), _row("calf", "카프 레이즈", "calves", "ISOLATION"),
                 _row("calf2", "카프-레이즈", "calves", "ISOLATION"),
                 _row("lunge", "덤벨 런지", "quadriceps", equipment="DUMBBELL", triggers="knees"),
                 _row("kick", "케이블 킥백", "gluteal", "ISOLATION", "CABLE")],
        "main": {"quadriceps", "hamstring", "gluteal"},
        "limits": {"pain_areas": [PainAreaEntry(body_part="오른쪽 무릎 통증")], "equipment": ["CABLE"]},
        "not eligible": {"lunge", "kick", "calf2"},
        "picks": [["squat", "rdl"], ["squat", "ext", "rdl", "curl"], ["ghost", "squat", "calf"],
                  ["lunge", "squat", "squat"], ["thrust", "kick", "ghost"]],
    },
}


@pytest.mark.parametrize("goal", ["hypertrophy", "fatloss", "strength"])
@pytest.mark.parametrize("split", sorted(GRID))
def test_nothing_eligible_would_still_fit(split, goal):
    case = GRID[split]
    rows = {row["id"]: row for row in case["rows"]}
    eligible = set(rows) - case["not eligible"]
    successes, avoidable = 0, []
    for picks, minutes, sets, rest in product(case["picks"], [10, 15, 20, 30, 45, 60], [2, 4], [60, 180]):
        draft = _serve(case["rows"], picks, minutes=minutes, sets=sets, rest=rest, split=split, goal=goal,
                       **case["limits"])
        label = (picks, minutes, sets, rest, _sets(draft))
        cap = _calculate_max_total_sets(minutes, goal)
        assert draft.routine_blocks and set(_sets(draft)) <= eligible, label
        assert draft.total_estimated_time <= minutes and sum(_sets(draft).values()) <= cap, label
        if draft.is_fallback:
            continue
        successes += 1
        served = [_plan(rows[b.exercise_id], len(b.prescription), b.default_rest_sec) for b in draft.routine_blocks]
        assert len(served) == len(_sets(draft)) <= _target_exercise_count(minutes), label
        muscles = {plan.primary_muscles[0] for plan in served}

        def fits(plans):
            return estimate_routine_time_min(plans) <= minutes and sum(plan.sets for plan in plans) <= cap

        for cid in sorted(eligible - set(_sets(draft))) if len(served) < _target_exercise_count(minutes) else []:
            muscle = rows[cid]["primary_muscle"]
            if goal == "strength" and (muscle in muscles or muscle not in case["main"]):
                continue   # the few sets of a strength session belong to the main lifts
            added = _plan(rows[cid], 2, 0)
            added.rest_time_sec = _prescription_params_for_exercise(added, goal)[1]
            if fits([*served, added]):
                avoidable.append((f"+{cid}", *label))
        if draft.total_estimated_time < int(minutes * 0.85):
            for index, plan in enumerate(served):
                raised = [*served[:index], plan.model_copy(update={"sets": plan.sets + 1}), *served[index + 1:]]
                if plan.sets < _max_sets_for_exercise(plan, goal, split) and fits(raised):
                    avoidable.append((f"one more set of {plan.exercise_id}", *label))
    assert successes > 60
    assert avoidable == []
