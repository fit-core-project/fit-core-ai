"""Catalog-based regression tests for pain exclusions, personalization and safe substitutes."""
from pathlib import Path

import pytest
from openpyxl import load_workbook
from sqlalchemy import text

from engines.candidate_ranker import score_candidate_exercises
from engines.db_queries import get_candidate_exercises
from engines.fallback import generate_fallback_routine
from engines.llm_parser import validate_and_repair_routine_output
from engines.post_validation_guard import audit_routine_output
from engines.prescription.targets import apply_deterministic_targets
from engines.schemas import PainAreaEntry, RecentSetRecord, RoutineRequest


@pytest.fixture(scope="module")
def catalog():
    book = load_workbook(Path(__file__).parents[1] / "scripts/exercise_tier.xlsx", read_only=True)
    rows = iter(book.worksheets[0].values)
    headers = next(rows)
    result = {str(row[0]): dict(zip(headers, row)) for row in rows}
    book.close()
    return result


@pytest.mark.parametrize("pain,ids", [("shoulder", ["75", "76", "77", "30"]),
                                       ("어깨", ["75", "76"]), ("knee", ["98", "105"])])
def test_pain_aliases_filter_db_guard_and_fallback(test_db, catalog, sample_llm_output, pain, ids):
    candidates = [catalog[i] for i in ids]
    areas = [PainAreaEntry(body_part=pain)]
    columns = list(candidates[0])
    test_db.execute(text(f"CREATE TABLE exercise_tier ({','.join(columns)}, substitute_exercise_ids)"))
    test_db.execute(text(f"INSERT INTO exercise_tier ({','.join(columns)}) VALUES "
                         f"({','.join(':' + k for k in columns)})"), candidates)
    muscles = [c["primary_muscle"] for c in candidates]
    assert not get_candidate_exercises(test_db, muscles, [], areas)
    assert not score_candidate_exercises(candidates, muscles, pain_areas=areas)
    sample_llm_output.exercises[0].exercise_id = ids[0]
    report = audit_routine_output(sample_llm_output, candidates, [], areas)
    assert report.violations[0].constraint == "pain_area"
    draft = generate_fallback_routine(RoutineRequest(time_available_min=45, pain_areas=areas), candidates, 12)
    assert (draft.generation_status, draft.status_reason_code, draft.routine_blocks) == ("failed", "emptyCandidate", [])


def test_same_catalog_name_different_ids_only_once_in_pool_fallback_and_guard(catalog, sample_llm_output):
    rows = [catalog["105"], catalog["127"]]
    ranked = score_candidate_exercises(rows, ["hamstring"], preferred_exercise_ids=["127"])
    assert [r["id"] for r in ranked] == [127]
    draft = generate_fallback_routine(RoutineRequest(time_available_min=45), rows, 12)
    assert len(draft.routine_blocks) == 1
    sample_llm_output.exercises = [sample_llm_output.exercises[0].model_copy(update={"exercise_id": str(c["id"])})
                                   for c in rows]
    output, _ = validate_and_repair_routine_output(sample_llm_output, rows, [], [])
    assert len(output.exercises) == 1


def test_disliked_movement_cannot_return_under_duplicate_id(catalog):
    rows = [catalog["105"], catalog["127"]]
    assert not score_candidate_exercises(rows, ["hamstring"], unpreferred_exercise_ids=["105"])


def test_short_fallback_prefers_preferred_safe_compound(catalog):
    rows = [catalog["75"], catalog["76"]]
    req = RoutineRequest(time_available_min=20, preferred_exercise_ids=["76"])
    ranked = score_candidate_exercises(rows, ["front-deltoids"], preferred_exercise_ids=["76"])
    draft = generate_fallback_routine(req, ranked, 3)
    assert draft.routine_blocks[0].exercise_id == "76"


def test_repair_cannot_reuse_weight_from_disallowed_lift(catalog, sample_llm_output):
    original = sample_llm_output.exercises[0]
    original.exercise_id = "30"
    original.target_weight_kg = 125
    result, _ = validate_and_repair_routine_output(sample_llm_output, [catalog["76"]], ["BARBELL"], [])
    assert result.exercises[0].exercise_id == "76"
    assert result.exercises[0].target_weight_kg is None


def test_low_readiness_does_not_increase_last_working_weight(sample_llm_output):
    exercise = sample_llm_output.exercises[0]
    exercise.movement_type = "COMPOUND"
    recent = [RecentSetRecord(exercise_id=exercise.exercise_id, exercise_name=exercise.exercise_name,
                              weight_kg=40, reps=8, rir=4)]
    plan = apply_deterministic_targets(sample_llm_output, "hypertrophy", recent, None, readiness_level="low")
    assert plan.exercises[0].target_weight_kg <= 40


def test_no_assumed_load_for_new_user_without_history(sample_llm_output):
    plan = apply_deterministic_targets(sample_llm_output, "hypertrophy", [], None)
    assert plan.exercises[0].target_weight_kg is None


def test_unknown_muscle_never_becomes_query_filter(test_db):
    assert get_candidate_exercises(test_db, ["nonsense-slug"], [], []) == []


def test_bad_target_rir_and_absurd_set_count_do_not_reach_prescriptions(sample_llm_output, mock_candidates):
    exercise = sample_llm_output.exercises[0]
    exercise.target_rir = -10
    exercise.sets = 500
    output, reason = validate_and_repair_routine_output(sample_llm_output, mock_candidates, [], [])
    assert output is None and reason == "schemaError"


def test_time_cap_applies_to_the_first_fallback_exercise(catalog):
    draft = generate_fallback_routine(RoutineRequest(time_available_min=8), [catalog["75"]], 5, goal="strength")
    assert draft.total_estimated_time <= 8
    assert draft.routine_blocks


def test_fallback_covers_push_before_repeating_chest(mock_candidates):
    rows = [{**mock_candidates[0], "id": str(i), "name_kr": f"가슴운동 {i}"} for i in range(6)]
    rows.extend([{**mock_candidates[0], "id": "p", "name_kr": "프레스", "primary_muscle": "front-deltoids"},
                 {**mock_candidates[1], "id": "t", "name_kr": "푸시다운", "primary_muscle": "triceps"}])
    req = RoutineRequest(time_available_min=30, target_split_label="push")
    draft = generate_fallback_routine(req, rows, 9)
    assert {b.primary_muscles[0] for b in draft.routine_blocks} == {"chest", "front-deltoids", "triceps"}
    assert [b.order for b in draft.routine_blocks] == list(range(1, len(draft.routine_blocks) + 1))
    assert draft.total_estimated_time <= 30
    assert draft.routine_blocks[-1].primary_muscles == ["triceps"]


def test_critic_catches_joint_alias_bypass(catalog):
    from engines.rule_critic import _check_hard_constraints_sanity, build_eval_context
    req = RoutineRequest(time_available_min=30, pain_areas=[PainAreaEntry(body_part="shoulder")])
    context = build_eval_context(req=req, db_target_muscles=["front-deltoids"], recent_sets=[])
    violations = _check_hard_constraints_sanity([{"exercise_id": "75"}], {"75": catalog["75"]}, context, 10)
    assert any("pain trigger" in v for v in violations)
