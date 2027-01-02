from unittest.mock import patch

import pytest

from engines.candidate_ranker import score_candidate_exercises
from engines.fallback import generate_fallback_routine
from engines.llm_parser import validate_and_repair_routine_output
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import LLMRoutineOutput, PainAreaEntry, RoutineRequest


def row(**fields):
    return dict(id=30, name_kr="바벨 벤치프레스", primary_muscle="chest",
                equipment_req="BARBELL", movement_type="COMPOUND", **fields)


@pytest.mark.parametrize("field", ["secondary_muscle", "pain_triggers"])
def test_severe_soreness_rejects_indirect_loads_even_in_recovery(field):
    rows = [row(**{field: "forearm, triceps"})]
    request = RoutineRequest(target_muscles=["chest"], doms_data={"triceps": 3}, time_available_min=40)
    assert not score_candidate_exercises(rows, ["chest"], request.doms_data)
    assert score_candidate_exercises(rows, ["chest"], {"triceps": 2})
    assert not generate_fallback_routine(request, rows, 8).routine_blocks
    assert not generate_fallback_routine(request, rows, 8, doms_db={"triceps": 1}).routine_blocks


def test_repair_refuses_the_last_candidate_if_it_loads_a_severely_sore_secondary_muscle():
    output = LLMRoutineOutput(total_estimated_time=10, summary_title="가슴", rationale_summary=[],
                              exercises=[dict(exercise_id="30", exercise_name="바벨 벤치프레스",
                                              sets=2, target_reps=8, rest_time_sec=90, exercise_rationale="가슴")])
    assert validate_and_repair_routine_output(output, [row(secondary_muscle="triceps")], [], [],
                                              doms_db={"triceps": 3}) == (None, "emptyCandidate")


@pytest.mark.parametrize("trigger", ["lower back", "lower_back", "LOWER-BACK"])
def test_trigger_aliases(trigger):
    assert not score_candidate_exercises([row(pain_triggers=trigger)], ["chest"],
                                         pain_areas=[PainAreaEntry(body_part="허리")])


@pytest.mark.parametrize("note", ["무릎이 안 좋으니 스쿼트는 빼 주세요.", "왼쪽 무릎 통증", "left knee pain"])
def test_note_only_pain_is_filtered_before_model_and_fallback(note):
    request = RoutineRequest(target_muscles=["quadriceps"], user_note=note, time_available_min=30)
    rows = [dict(id=118, name_kr="맨몸 스쿼트", primary_muscle="quadriceps", equipment_req="BODYWEIGHT",
                 movement_type="COMPOUND", pain_triggers="knees")]
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", side_effect=RuntimeError) as model:
        result = generate_smart_routine(request, None)
    model.assert_not_called()
    assert result.status_reason_code == "emptyCandidate"
    assert not generate_fallback_routine(request, rows, 8).routine_blocks


@pytest.mark.parametrize("note", ["가슴 위주로 부탁해요", "가슴 통증 없음", "가슴에 근육통이 조금 있어요"])
def test_note_is_not_a_list_of_injuries(note):
    request = RoutineRequest(target_muscles=["chest"], user_note=note, time_available_min=30)
    assert generate_fallback_routine(request, [row()], 8).routine_blocks
