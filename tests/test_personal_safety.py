"""Personal constraints must survive the fallback path: Korean pain wording and broken candidate ids.

All rows are synthetic. The DB lookup is patched to return unsafe rows on purpose, so these
tests exercise the layers behind the query filter.
"""
import unicodedata
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import Session

from engines.muscle_mapping import expand_korean_pain_areas
from engines.post_validation_guard import audit_routine_output
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import (
    LLMExercisePlan,
    LLMRoutineOutput,
    PainAreaEntry,
    RoutineRequest,
    UserProfileContext,
)


def _row(cid, name, muscle, triggers=None, equipment="MACHINE", movement="COMPOUND"):
    return {
        "id": cid, "name_kr": name, "name_en": None, "primary_muscle": muscle, "secondary_muscle": None,
        "equipment_req": equipment, "difficulty_tier": 2, "efficiency_tier": 3,
        "pain_triggers": triggers, "movement_type": movement,
    }


SQUAT = _row("s1", "바벨 스쿼트", "quadriceps", "knees", "BARBELL")
LEG_CURL = _row("s2", "레그 컬", "hamstring", movement="ISOLATION")
DEADLIFT = _row("s3", "데드리프트", "upper-back", "lower-back", "BARBELL")
PULLDOWN = _row("s4", "랫 풀다운", "upper-back")


def _pain(*parts):
    return [PainAreaEntry(body_part=part) for part in parts]


def _output(*rows):
    return LLMRoutineOutput(
        total_estimated_time=30, summary_title="테스트 루틴", rationale_summary=["테스트"], warnings=[],
        exercises=[
            LLMExercisePlan(
                exercise_id=str(row["id"]), exercise_name=row["name_kr"], movement_type=row["movement_type"],
                primary_muscles=[row["primary_muscle"]], equipment_type=row["equipment_req"],
                target_reps=10, sets=3, rest_time_sec=90, target_rir=2, exercise_rationale="테스트",
            )
            for row in rows
        ],
    )


def _generate(rows, *, pain=(), muscles=("quadriceps", "hamstring"), profile=None, llm=None):
    """Run the public pipeline. Without `llm` the model is down and the rule-based fallback answers."""
    req = RoutineRequest(target_split_label="custom", target_muscles=list(muscles),
                         time_available_min=45, pain_areas=_pain(*pain))
    llm_patch = {"return_value": llm} if llm else {"side_effect": RuntimeError("no llm in unit tests")}
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", **llm_patch) as factory:
        draft = generate_smart_routine(req, MagicMock(spec=Session), profile=profile, recent_sets=[])
    return draft, [block.exercise_id for block in draft.routine_blocks], factory


# --- Korean pain wording -----------------------------------------------------

@pytest.mark.parametrize("wording", [
    "무릎",
    "오른쪽 무릎 통증",
    "무릎이 아파요",
    "왼무릎(계단)",
    "십자인대 부상",
    "어깨 통증 없음, 무릎 통증",
    "무릎 쉬면 통증 없음",
    "무릅 통증",
    "왼쪽 무릎은 통증 없음, 오른쪽은 아픔",
    "오른쪽은 아픔, 왼쪽 무릎은 통증 없음",
    "무릎 통증 없음, 계단에서만 시큰거림",
    "무릎 통증은 없는데 시큰거림",
    unicodedata.normalize("NFD", "무릎"),
])
def test_fallback_respects_korean_knee_wording(wording):
    draft, ids, _ = _generate([SQUAT, LEG_CURL], pain=[wording])
    assert draft.generation_status == "fallback"
    assert ids == ["s2"]


def test_fallback_respects_korean_wording_saved_on_profile():
    profile = UserProfileContext(goal_type="hypertrophy", split_type="ppl", pain_areas=_pain("허리 디스크"))
    draft, ids, _ = _generate([DEADLIFT, PULLDOWN], muscles=["upper-back"], profile=profile)
    assert draft.generation_status == "fallback"
    assert ids == ["s4"]


@pytest.mark.parametrize("wording", [
    "무릎 통증 없음",
    "양쪽 무릎에 이상 없음",
    "무릎 통증 전혀 없음",
    "무릎 안 아파요",
    "무릎/허리 통증 없음",
    "왼쪽 무릎 통증 없음, 오른쪽도 없음",
    "손목 통증",
    "발등 통증",
])
def test_unrelated_or_denied_pain_does_not_shrink_the_routine(wording):
    _, ids, _ = _generate([SQUAT, LEG_CURL], pain=[wording])
    assert set(ids) == {"s1", "s2"}


def test_only_unsafe_rows_fail_without_calling_the_llm():
    draft, ids, factory = _generate([SQUAT], pain=["양쪽 무릎 통증"])
    assert (draft.generation_status, draft.status_reason_code, ids) == ("failed", "emptyCandidate", [])
    factory.assert_not_called()


def test_llm_pick_against_korean_pain_wording_is_not_served():
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: _output(SQUAT))
    _, ids, _ = _generate([SQUAT, LEG_CURL], pain=["오른쪽 무릎 통증"], llm=llm)
    assert ids == ["s2"]


def test_prompt_still_receives_the_original_wording_only():
    with patch("engines.routine_pipeline._format_request_pain_areas", return_value="-") as fmt:
        _generate([SQUAT, LEG_CURL], pain=["오른쪽 무릎 통증"])
    assert [area.body_part for area in fmt.call_args.args[0]] == ["오른쪽 무릎 통증"]


@pytest.mark.parametrize("wording,added", [
    ("종아리 통증", ["calves"]),
    ("대퇴이두 통증", ["hamstring"]),       # not biceps
    ("가슴이 두근거림", ["chest"]),         # "이 두" is not 이두
    ("어깨랑 등이 아파요", ["어깨", "등"]),
    ("등통증", ["등"]),
    ("어깨 등등", ["어깨"]),
    ("손등 통증", []),
    ("등산 후 발목 통증", ["발목"]),
    ("등의 통증", ["등"]),
    ("무릎, 발목 등의 통증", ["무릎", "발목"]),   # "등의" after a list means "etc."
    ("등이나 허리 통증", ["허리", "등"]),
    ("등근육통", ["등"]),
    ("오십견", ["어깨"]),
    ("팔목 통증", ["손목"]),
    ("왼팔이 아파요", ["biceps", "triceps", "forearm"]),
    ("팔굽혀펴기 시 손목 통증", ["손목"]),
    ("오른쪽 다리 통증", ["quadriceps", "hamstring", "adductor", "calves"]),
    ("디스크 수술했어요", ["허리"]),
    ("목 디스크", ["neck"]),
    ("어깨 통증은 없고 무릎만 아파요", ["무릎"]),
    ("lower-back", []),
    ("없음", []),
])
def test_pain_wording_expansion(wording, added):
    original = PainAreaEntry(body_part=wording, side="left", severity="mild")
    expanded = expand_korean_pain_areas([original])
    assert expanded[0] == original
    assert [area.body_part for area in expanded[1:]] == added
    assert all((area.side, area.severity) == ("left", "mild") for area in expanded)
    assert expand_korean_pain_areas(expanded) == expanded


# --- candidate ids -----------------------------------------------------------

def test_rows_without_id_never_reach_the_user():
    no_key = {key: value for key, value in _row("x", "핵 스쿼트", "quadriceps").items() if key != "id"}
    rows = [_row(None, "레그 프레스", "quadriceps"), _row("  ", "브이 스쿼트", "quadriceps"), no_key, LEG_CURL]
    draft, ids, _ = _generate(rows)
    assert draft.generation_status == "fallback"
    assert ids == ["s2"]


def test_only_rows_without_id_is_an_empty_candidate_failure():
    draft, ids, _ = _generate([_row(None, "레그 프레스", "quadriceps")])
    assert (draft.generation_status, draft.status_reason_code, ids) == ("failed", "emptyCandidate", [])


def test_repeated_id_under_two_names_gives_one_block():
    renamed = {**LEG_CURL, "name_kr": "라잉 레그 컬"}
    _, ids, _ = _generate([LEG_CURL, renamed, SQUAT])
    assert sorted(ids) == ["s1", "s2"]


# --- guard -------------------------------------------------------------------

def test_guard_flags_korean_pain_wording():
    report = audit_routine_output(_output(SQUAT), [SQUAT, LEG_CURL], [], _pain("왼쪽 무릎 통증"))
    assert [(v.constraint, v.exercise_id) for v in report.violations] == [("pain_area", "s1")]


@pytest.mark.parametrize("unsafe_first", [True, False])
def test_guard_treats_repeated_id_as_unsafe_when_any_row_is(unsafe_first):
    safe_twin = {**SQUAT, "pain_triggers": None}
    rows = [SQUAT, safe_twin] if unsafe_first else [safe_twin, SQUAT]
    report = audit_routine_output(_output(SQUAT), rows, [], _pain("knees"))
    assert [v.constraint for v in report.violations] == ["pain_area"]


def test_guard_ignores_rows_without_id():
    nameless = {key: value for key, value in LEG_CURL.items() if key != "id"}
    report = audit_routine_output(_output(LEG_CURL), [nameless, _row(None, "레그 프레스", "quadriceps")], [], [])
    assert [v.constraint for v in report.violations] == ["hallucination"]


@pytest.mark.parametrize("unsafe_first", [True, False])
def test_conflicting_rows_for_same_id_do_not_reach_fallback(unsafe_first):
    unsafe = dict(LEG_CURL, pain_triggers="knees")
    pair = [unsafe, LEG_CURL] if unsafe_first else [LEG_CURL, unsafe]
    independent = dict(LEG_CURL, id="s5", name_kr="다른 운동")
    _, ids, _ = _generate([*pair, independent], pain=("무릎",))
    assert ids == ["s5"]


@pytest.mark.parametrize("name", [None, "", "  "])
def test_unnamed_rows_are_skipped_without_losing_safety_metadata(name):
    row = dict(LEG_CURL, name_kr=name, name_en=None)
    _, ids, _ = _generate([row, SQUAT])
    assert ids == ["s1"]
    _, ids, _ = _generate([row, LEG_CURL])
    assert ids == ["s2"]
    _, ids, _ = _generate([dict(row, pain_triggers="knees"), LEG_CURL], pain=("무릎",))
    assert ids == []
