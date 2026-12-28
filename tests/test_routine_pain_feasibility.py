"""Two pain areas and blocked equipment can leave a strength session with a single muscle to train.

Its main lifts then reach their highest set count with time and sets to spare. A safe, distinct exercise has to use
that room, without taking sets from the main lifts and without letting an excluded or repeated movement in.
All rows are synthetic and everything goes through the public pipeline.
"""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import Session

from engines.prescription.adjustments import _calculate_max_total_sets
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import LLMExercisePlan, LLMRoutineOutput, PainAreaEntry, RoutineRequest, UserProfileContext


def _row(cid, name, muscle="chest", equipment="MACHINE", triggers=None, secondary=None, tier=2):
    return {
        "id": cid, "name_kr": name, "name_en": None, "primary_muscle": muscle, "secondary_muscle": secondary,
        "equipment_req": equipment, "difficulty_tier": tier, "efficiency_tier": 3,
        "pain_triggers": triggers, "movement_type": "COMPOUND",
    }


PRESS = _row("press", "머신 체스트 프레스")
INCLINE = _row("incline", "인클라인 덤벨 프레스", equipment="DUMBBELL")
DECLINE = _row("decline", "디클라인 머신 프레스")
SPARE = _row("spare", "케이블 체스트 프레스", equipment="CABLE", tier=1)
NOT_ELIGIBLE = [
    _row("ohp", "덤벨 숄더 프레스", "front-deltoids", "DUMBBELL"),       # shoulder pain: trains it
    _row("wide", "와이드 머신 프레스", triggers="shoulder"),              # shoulder pain: loads it
    _row("dips", "머신 딥스", "triceps"),                                # elbow pain: trains it
    _row("close", "클로즈그립 머신 프레스", secondary="triceps"),         # elbow pain: also trains it
    _row("bench", "바벨 벤치프레스", equipment="BARBELL"),               # blocked equipment
    _row("press2", "머신-체스트 프레스"),                                # planned already, under another spelling
    _row("spare2", "케이블-체스트 프레스", equipment="CABLE", tier=1),    # the spare one, under another spelling
]


def _serve(rows, picks, minutes):
    """One pain area comes with the request, the other one is an injury saved on a beginner's profile."""
    by_id = {row["id"]: row for row in rows}
    output = LLMRoutineOutput(
        total_estimated_time=30, summary_title="테스트 루틴", rationale_summary=["테스트"], warnings=[],
        exercises=[
            LLMExercisePlan(
                exercise_id=cid, exercise_name=by_id[cid]["name_kr"], movement_type="COMPOUND",
                primary_muscles=["chest"], equipment_type=by_id[cid]["equipment_req"], target_reps=5, sets=sets,
                rest_time_sec=180, exercise_rationale="모델이 고른 운동",
            )
            for cid, sets in picks.items()
        ],
    )
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: output)
    req = RoutineRequest(target_split_label="push", time_available_min=minutes, goal="strength",
                         equipment=["BARBELL"], pain_areas=[PainAreaEntry(body_part="어깨 충돌")])
    profile = UserProfileContext(goal_type="strength", split_type="ppl", experience_level="beginner",
                                 pain_areas=[PainAreaEntry(body_part="왼쪽 팔꿈치 통증")])
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", return_value=llm):
        draft = generate_smart_routine(req, MagicMock(spec=Session), profile=profile, recent_sets=[])
    sets = {block.exercise_id: len(block.prescription) for block in draft.routine_blocks}
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert len(sets) == len(draft.routine_blocks)
    assert draft.total_estimated_time <= minutes
    assert sum(sets.values()) <= _calculate_max_total_sets(minutes, "strength")
    return sets, draft.total_estimated_time


@pytest.mark.parametrize("main,picks,minutes,expected", [
    # Two presses at five sets each take 41 of 60 minutes and 10 of 13 sets.
    ([PRESS, INCLINE], {"press": 4, "incline": 4}, 60, {"press": 5, "incline": 5, "spare": 3}),
    # Two of 17 sets are left. Raising all exercises in turns would give the spare one a main lift's fifth set.
    ([PRESS, INCLINE, DECLINE], {"press": 4, "incline": 3, "decline": 3}, 75,
     {"press": 5, "incline": 5, "decline": 5, "spare": 2}),
], ids=["room for three sets", "room for two sets"])
def test_room_the_main_lifts_cannot_use_goes_to_a_safe_distinct_exercise(main, picks, minutes, expected):
    sets, _ = _serve([*main, *NOT_ELIGIBLE[:-1], SPARE, NOT_ELIGIBLE[-1]], picks, minutes)
    assert sets == expected


def test_main_lifts_that_fill_the_session_get_no_repeat():
    # 45 minutes hold ten sets, exactly what the two presses take at their highest.
    sets, _ = _serve([PRESS, INCLINE, SPARE, *NOT_ELIGIBLE], {"press": 4, "incline": 4}, 45)
    assert sets == {"press": 5, "incline": 5}


def test_session_stays_short_when_only_excluded_or_repeated_movements_are_left():
    # The same room as above, but every other row is painful, needs blocked equipment or repeats a planned press.
    sets, minutes = _serve([PRESS, INCLINE, *NOT_ELIGIBLE[:-1]], {"press": 4, "incline": 4}, 60)
    assert (sets, minutes) == ({"press": 5, "incline": 5}, 41)
