"""A valid model draft that is short of the requested exercise count is completed from unused safe candidates.

All rows are synthetic and everything goes through the public pipeline.
"""
from functools import partial
from itertools import product
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from sqlalchemy import text
from sqlalchemy.orm import Session

from engines.llm_parser import (
    guard_replacement_warning,
    is_guard_replacement_warning,
    validate_and_repair_routine_output,
)
from engines.prescription.adjustments import _calculate_max_total_sets, _target_exercise_count
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import (
    LLMExercisePlan,
    LLMRoutineOutput,
    LLMSubstitutionCandidate,
    PainAreaEntry,
    RoutineRequest,
    UserProfileContext,
)


def _row(cid, name, muscle, movement="COMPOUND", equipment="MACHINE", triggers=None, secondary=None):
    return {
        "id": cid, "name_kr": name, "name_en": None, "primary_muscle": muscle, "secondary_muscle": secondary,
        "equipment_req": equipment, "difficulty_tier": 2, "efficiency_tier": 3,
        "pain_triggers": triggers, "movement_type": movement,
    }


PUSH = [
    _row("bench", "바벨 벤치프레스", "chest", equipment="BARBELL"),
    _row("incline", "인클라인 덤벨 프레스", "chest", equipment="DUMBBELL"),
    _row("fly", "케이블 플라이", "chest", "ISOLATION", "CABLE"),
    _row("ohp", "오버헤드 프레스", "front-deltoids", equipment="BARBELL"),
    _row("raise", "프론트 레이즈", "front-deltoids", "ISOLATION", "DUMBBELL"),
    _row("dips", "머신 딥스", "triceps"),
    _row("pushdown", "케이블 푸시다운", "triceps", "ISOLATION", "CABLE"),
]
FULL_BODY = [
    _row("squat", "바벨 스쿼트", "quadriceps", equipment="BARBELL"),
    _row("bench", "바벨 벤치프레스", "chest", equipment="BARBELL"),
    _row("row", "시티드 로우", "upper-back"),
    _row("ohp", "오버헤드 프레스", "front-deltoids", equipment="BARBELL"),
    _row("rdl", "루마니안 데드리프트", "hamstring", equipment="BARBELL"),
    _row("thrust", "힙 쓰러스트", "gluteal"),
    _row("crunch", "케이블 크런치", "abs", "ISOLATION", "CABLE"),
]


def _draft(rows, picks, sets, rest=90, swaps=()):
    by_id = {str(row["id"]): row for row in rows}
    return LLMRoutineOutput(
        total_estimated_time=30, summary_title="테스트 루틴", rationale_summary=["테스트"], warnings=[],
        exercises=[
            LLMExercisePlan(
                exercise_id=cid, exercise_name=by_id[cid]["name_kr"], movement_type=by_id[cid]["movement_type"],
                primary_muscles=[by_id[cid]["primary_muscle"]], equipment_type=by_id[cid]["equipment_req"],
                target_reps=10, sets=sets, rest_time_sec=rest, target_rir=0, exercise_rationale="모델이 고른 운동",
                substitution_candidates=[
                    LLMSubstitutionCandidate(exercise_id=swap, exercise_name=swap, reason="대체") for swap in swaps
                ],
            )
            for cid in picks
        ],
    )


def _generate(rows, picks, *, sets=3, rest=90, swaps=(), minutes=45, split="push", profile=None, error=None,
              **request):
    req = RoutineRequest(target_split_label=split, time_available_min=minutes, **request)

    def answer(_):
        if error is not None:
            raise error
        return _draft(rows, picks, sets, rest, swaps)

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(answer)
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", return_value=llm):
        return generate_smart_routine(req, MagicMock(spec=Session), profile=profile, recent_sets=[])


def _sets(draft):
    return {block.exercise_id: len(block.prescription) for block in draft.routine_blocks}


def _muscles(draft):
    return {block.primary_muscles[0] for block in draft.routine_blocks}


# --- completion ----------------------------------------------------------------

def test_short_draft_reaches_the_requested_count():
    draft = _generate(PUSH, ["bench", "ohp", "pushdown"])
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert len(draft.routine_blocks) == _target_exercise_count(45) == 5
    assert {"bench", "ohp", "pushdown"} <= set(_sets(draft))
    assert draft.total_estimated_time <= 45


def test_missing_target_muscle_is_added_before_a_repeat():
    # The next chest press ranks higher in the pool, but this push day has no triceps work yet.
    draft = _generate(PUSH, ["bench", "ohp"], minutes=30)
    assert _muscles(draft) == {"chest", "front-deltoids", "triceps"}
    assert draft.total_estimated_time <= 30


def test_added_exercise_gets_its_own_prescription():
    draft = _generate(PUSH, ["bench", "ohp", "pushdown"])
    added = [block for block in draft.routine_blocks if block.exercise_id not in {"bench", "ohp", "pushdown"}]
    assert added
    for block in added:
        assert block.exercise_rationale and block.exercise_rationale != "모델이 고른 운동"
        assert len(block.prescription) >= 2
        assert {(s.target_rir, s.target_weight_kg) for s in block.prescription} == {(2, None)}  # not the model's RIR 0


def test_planned_sets_survive_a_binding_set_cap():
    # Two additions fill the 13-set cap; filling the rest of the hour must not take sets from the model's lifts.
    planned = ["squat", "bench", "row"]
    draft = _generate(FULL_BODY, planned, rest=120, minutes=60, split="full_body", goal="strength")
    sets = _sets(draft)
    assert len(sets) == 5
    assert all(sets[cid] >= 3 for cid in planned)
    assert sum(sets.values()) <= _calculate_max_total_sets(60, "strength")


def test_strength_session_keeps_its_sets_on_the_main_lifts():
    # Every push muscle is covered, so repeats would only dilute the few sets a strength hour allows.
    sets = _sets(_generate(PUSH, ["bench", "ohp", "dips"], rest=120, minutes=60, goal="strength"))
    assert set(sets) == {"bench", "ohp", "dips"}
    assert min(sets.values()) >= 4


def test_sets_left_under_the_cap_still_go_to_the_main_lifts():
    rows = [
        _row("bench", "바벨 벤치프레스", "chest", equipment="BARBELL"),
        _row("row", "시티드 로우", "upper-back"),
        _row("ext", "레그 익스텐션", "quadriceps", "ISOLATION"),
        _row("curl", "케이블 컬", "biceps", "ISOLATION", "CABLE"),
    ]
    draft = _generate(rows, ["bench", "row", "ext"], rest=180, minutes=60, goal="strength", split="custom",
                      target_muscles=["chest", "upper-back", "quadriceps", "biceps"])
    assert _sets(draft) == {"bench": 4, "row": 4, "ext": 3, "curl": 2}   # 13 = the cap for a strength hour


def test_exercise_reported_as_removed_for_time_is_not_added_back():
    draft = _generate(PUSH, ["bench", "ohp", "dips", "fly"], rest=180, minutes=30, equipment=["DUMBBELL"])
    assert any("케이블 플라이" in warning for warning in draft.warnings)
    assert set(_sets(draft)) == {"bench", "ohp", "dips", "pushdown"}


def test_added_exercise_is_no_longer_offered_as_a_substitution():
    draft = _generate(PUSH, ["bench", "ohp", "pushdown"], swaps=["incline", "fly"])
    assert "incline" in _sets(draft)
    bench = next(block for block in draft.routine_blocks if block.exercise_id == "bench")
    assert [swap.exercise_id for swap in bench.substitution_candidates] == ["fly"]


# --- limits --------------------------------------------------------------------

@pytest.mark.parametrize("goal", ["strength", "hypertrophy", "fatloss"])
@pytest.mark.parametrize("minutes", [15, 20, 30, 45, 60, 90])
@pytest.mark.parametrize("sets", [2, 4])
def test_time_set_and_count_limits_hold(goal, minutes, sets):
    draft = _generate(PUSH, ["bench", "ohp"], sets=sets, minutes=minutes, goal=goal)
    ids = [block.exercise_id for block in draft.routine_blocks]
    assert draft.generation_status == "success"
    assert draft.total_estimated_time <= minutes
    assert sum(_sets(draft).values()) <= _calculate_max_total_sets(minutes, goal)
    assert len(ids) == len(set(ids)) <= _target_exercise_count(minutes)


def test_long_enough_draft_is_left_alone():
    picks = ["bench", "ohp", "pushdown", "incline", "raise"]
    assert set(_sets(_generate(PUSH, picks))) == set(picks)


def test_no_spare_candidate_keeps_the_short_draft():
    draft = _generate([PUSH[0], PUSH[3], PUSH[6]], ["bench", "ohp", "pushdown"])
    assert draft.generation_status == "success"
    assert set(_sets(draft)) == {"bench", "ohp", "pushdown"}


# --- personal constraints --------------------------------------------------------

def test_only_safe_distinct_and_wanted_candidates_are_added():
    planned = [
        _row("thrust", "힙 쓰러스트", "gluteal"),
        _row("curl", "레그 컬", "hamstring", "ISOLATION"),
        _row("bridge", "글루트 브리지", "gluteal"),
    ]
    rejected = [
        _row("press", "레그 프레스", "quadriceps", triggers="knees"),            # request pain
        _row("rdl", "루마니안 데드리프트", "hamstring", triggers="lower-back"),    # profile pain
        _row("pull", "케이블 풀스루", "gluteal", equipment="CABLE"),              # blocked equipment
        _row("calf", "카프 레이즈", "calves", "ISOLATION"),                       # disliked
        _row("calf2", "카프-레이즈", "calves", "ISOLATION"),                      # disliked, other spelling
        _row("curl2", "레그컬", "hamstring", "ISOLATION"),                        # already planned, other spelling
        _row("adduct", "힙 어덕션", "adductor", "ISOLATION"),                     # moderate soreness
        _row("kick", "글루트 킥백", "gluteal", "ISOLATION", secondary="calves"),  # secondary muscle at DOMS 3
        _row("row", "시티드 로우", "upper-back"),                                 # not a target of this split
    ]
    allowed = _row("abduct", "힙 어브덕션", "abductors", "ISOLATION")
    profile = UserProfileContext(goal_type="hypertrophy", split_type="ppl",
                                 pain_areas=[PainAreaEntry(body_part="허리 디스크")])
    draft = _generate(
        [*planned, *rejected, allowed], ["thrust", "curl", "bridge"], split="legs", profile=profile,
        pain_areas=[PainAreaEntry(body_part="오른쪽 무릎 통증")], equipment=["CABLE"],
        unpreferred_exercise_ids=["calf"], doms_data={"adductor": 2, "calves": 3},
    )
    assert set(_sets(draft)) == {"thrust", "curl", "bridge", "abduct"}


@pytest.mark.parametrize("request_fields", [
    {"readiness_level": "low"},
    {"user_note": "어깨가 뻐근해서 오늘은 운동 3개만 할게요"},   # only the model reads the note
])
def test_intentionally_short_draft_is_respected(request_fields):
    picks = ["bench", "ohp", "pushdown"]
    assert set(_sets(_generate(PUSH, picks, **request_fields))) == set(picks)


@pytest.mark.parametrize("error", [RuntimeError("provider down"), TimeoutError()])
def test_provider_failure_is_never_reported_as_success(error):
    draft = _generate(PUSH, ["bench"], error=error)
    assert (draft.generation_status, draft.is_fallback) == ("fallback", True)
    assert draft.status_reason_code != "none"


# --- catalog query -----------------------------------------------------------------

def test_completion_uses_the_filtered_catalog(test_db):
    columns = ("id", "name_kr", "name_en", "primary_muscle", "secondary_muscle", "equipment_req", "difficulty_tier",
               "efficiency_tier", "pain_triggers", "movement_type", "substitute_exercise_ids")
    test_db.execute(text(f"CREATE TABLE exercise_tier ({', '.join(columns)})"))
    rows = [
        _row(1, "머신 체스트 프레스", "chest"),
        _row(2, "덤벨 숄더 프레스", "front-deltoids", equipment="DUMBBELL"),
        _row(3, "케이블 푸시다운", "triceps", "ISOLATION", "CABLE"),
        _row(4, "인클라인 덤벨 프레스", "chest", equipment="DUMBBELL"),
        _row(5, "푸시업", "chest", equipment="BODYWEIGHT", triggers="wrists"),
        {**_row(6, "바벨 벤치프레스", "chest", equipment="BARBELL"), "substitute_exercise_ids": "7"},
        _row(7, "시티드 로우", "upper-back"),   # reaches the pool as a substitute, but is no push exercise
    ]
    for row in rows:
        test_db.execute(
            text(f"INSERT INTO exercise_tier VALUES ({', '.join(':' + column for column in columns)})"),
            {"substitute_exercise_ids": None, **row},
        )
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _: _draft(rows, ["1", "2", "3"], 3))
    req = RoutineRequest(target_split_label="push", time_available_min=45, equipment=["BARBELL"],
                         pain_areas=[PainAreaEntry(body_part="손목 통증")])
    with patch("engines.routine_pipeline.get_llm", return_value=llm):
        draft = generate_smart_routine(req, test_db, profile=None, recent_sets=[])
    assert draft.generation_status == "success"
    assert set(_sets(draft)) == {"1", "2", "3", "4"}


# --- requested groups in a full or tight session ---------------------------------------

CHEST_HEAVY = [
    *FULL_BODY,
    _row("incline", "인클라인 덤벨 프레스", "chest", equipment="DUMBBELL"),
    _row("decline", "디클라인 머신 프레스", "chest"),
    _row("fly", "케이블 플라이", "chest", "ISOLATION", "CABLE"),
    _row("pec", "펙덱 플라이", "chest", "ISOLATION"),
]
PICKED = ["chest", "upper-back", "quadriceps", "calves"]   # chosen one by one in the muscle picker
PICKED_ROWS = [
    _row("bench", "바벨 벤치프레스", "chest", equipment="BARBELL"),
    _row("incline", "인클라인 덤벨 프레스", "chest", equipment="DUMBBELL"),
    _row("row", "시티드 로우", "upper-back"),
    _row("squat", "바벨 스쿼트", "quadriceps", equipment="BARBELL"),
    _row("press", "레그 프레스", "quadriceps"),
]
FULL_PICK = [row["id"] for row in PICKED_ROWS]             # five exercises, the count for 45 minutes
CALF = _row("calf", "카프 레이즈", "calves", "ISOLATION")


def _serve(rows, output, *, minutes=45, split="push", seen=None, **request):
    """Run the public pipeline on a hand-made model answer."""
    req = RoutineRequest(target_split_label=split, time_available_min=minutes, **request)

    def answer(prompt):
        if seen is not None:
            seen.append(prompt.to_string())
        return output

    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(answer)
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", return_value=llm):
        return generate_smart_routine(req, MagicMock(spec=Session), profile=None, recent_sets=[])


def test_full_session_swaps_repeats_for_missing_groups():
    draft = _generate(CHEST_HEAVY, ["bench", "incline", "decline", "fly", "pec"], split="full_body")
    assert draft.generation_status == "success"
    assert len(draft.routine_blocks) == len(_muscles(draft)) == 5
    assert draft.total_estimated_time <= 45
    assert sum(_sets(draft).values()) <= _calculate_max_total_sets(45, "hypertrophy")


def test_every_directly_picked_muscle_counts():
    draft = _generate([*PICKED_ROWS, CALF], FULL_PICK, split="custom", target_muscles=PICKED)
    assert _muscles(draft) == set(PICKED)
    assert len(draft.routine_blocks) == 5


def test_picked_muscle_outside_the_prompt_pool_is_still_covered():
    # Bigger lifts take all 12 prompt slots, so the model never saw a calf exercise.
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    seen = []
    draft = _serve([*PICKED_ROWS, *extra, CALF], _draft(PICKED_ROWS, FULL_PICK, 3), split="custom",
                   target_muscles=PICKED, seen=seen)
    assert "calf" in _sets(draft)
    assert "ID: calf," not in seen[0]   # the prompt itself is unchanged


def test_quality_critic_knows_the_candidate_from_outside_the_pool(monkeypatch):
    monkeypatch.setenv("ENABLE_RULE_CRITIC_TELEMETRY", "true")
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    with patch("engines.routine_telemetry.emit_routine_quality_telemetry") as emit:
        draft = _generate([*PICKED_ROWS, *extra, CALF], FULL_PICK, split="custom", target_muscles=PICKED)
    assert "calf" in _sets(draft)
    payload = emit.call_args.args[0]
    assert (payload["hard_violation_count"], payload["candidate_count"]) == (0, 13)


def test_swap_takes_only_an_eligible_candidate():
    rejected = [
        _row("calf1", "스탠딩 카프 레이즈", "calves", "ISOLATION", triggers="knees"),           # pain
        _row("calf2", "케이블 카프 레이즈", "calves", "ISOLATION", "CABLE"),                    # blocked equipment
        _row("calf3", "시티드 카프 레이즈", "calves", "ISOLATION"),                             # disliked
        _row("calf4", "동키 카프 레이즈", "calves", "ISOLATION", secondary="hamstring"),        # DOMS 3 as secondary
    ]
    limits = dict(split="custom", target_muscles=PICKED, equipment=["CABLE"], unpreferred_exercise_ids=["calf3"],
                  pain_areas=[PainAreaEntry(body_part="무릎 통증")], doms_data={"hamstring": 3})
    allowed = _row("calf5", "덤벨 카프 레이즈", "calves", "ISOLATION", "DUMBBELL")
    ids = set(_sets(_generate([*PICKED_ROWS, *rejected, allowed], FULL_PICK, **limits)))
    assert "calf5" in ids and len(ids) == 5
    assert set(_sets(_generate([*PICKED_ROWS, *rejected], FULL_PICK, **limits))) == set(FULL_PICK)


@pytest.mark.parametrize("preferred,replaced", [
    (["press", "incline"], "squat"),
    (["bench", "incline", "squat", "press"], None),
])
def test_preferred_exercise_is_never_swapped_out(preferred, replaced):
    draft = _generate([*PICKED_ROWS, CALF], FULL_PICK, split="custom", target_muscles=PICKED,
                      preferred_exercise_ids=preferred)
    expected = set(FULL_PICK) if replaced is None else {*FULL_PICK, "calf"} - {replaced}
    assert set(_sets(draft)) == expected


@pytest.mark.parametrize("request_fields", [
    {"readiness_level": "low"},
    {"user_note": "종아리가 뭉쳐서 오늘은 빼 주세요"},
])
def test_full_session_is_not_changed_against_note_or_readiness(request_fields):
    draft = _generate([*PICKED_ROWS, CALF], FULL_PICK, split="custom", target_muscles=PICKED, **request_fields)
    assert set(_sets(draft)) == set(FULL_PICK)


def test_note_also_keeps_out_the_candidate_the_model_never_saw():
    # Short enough for the parser's own time fill, which does not know about the note.
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    draft = _generate([*PICKED_ROWS, *extra, CALF], ["bench", "row", "squat"], minutes=60, split="custom",
                      target_muscles=PICKED, user_note="종아리가 뭉쳐서 오늘은 빼 주세요")
    assert "calf" not in _sets(draft)


PULL_PICKED = ["chest", "upper-back", "trapezius", "forearm"]
HIGH_PULL = _row("highpull", "바벨 하이풀", "trapezius", equipment="BARBELL")


def test_shorter_candidate_is_added_before_anything_is_swapped():
    # The high pull does not fit as a fourth exercise. Swapping it in at three sets would leave no room for forearms.
    rows = [PUSH[0], PUSH[2], PICKED_ROWS[2], HIGH_PULL,
            _row("shrug", "케이블 슈러그", "trapezius", "ISOLATION", "CABLE"),
            _row("wrist", "리스트 컬", "forearm", "ISOLATION", "DUMBBELL")]
    output = _draft(rows, ["bench", "fly", "row"], 3)
    output.exercises[2].sets = 2
    draft = _serve(rows, output, minutes=30, split="custom", target_muscles=PULL_PICKED)
    assert _muscles(draft) == set(PULL_PICKED)
    assert draft.total_estimated_time <= 30


def test_every_repeat_is_tried_as_the_swap_position():
    # The compound newcomer is too long for the slot of the fly, but fits in the slot of the bench press.
    rows = [PUSH[0], PUSH[2], _row("ext", "레그 익스텐션", "quadriceps", "ISOLATION"), PICKED_ROWS[2], HIGH_PULL]
    output = _draft(rows, ["bench", "fly", "ext", "row"], 3)
    output.exercises[1].sets = output.exercises[3].sets = 2
    targets = ["chest", "upper-back", "quadriceps", "trapezius"]
    draft = _serve(rows, output, minutes=30, split="custom", target_muscles=targets)
    assert _muscles(draft) == set(targets)
    assert draft.total_estimated_time <= 30


def test_preferred_exercise_lost_to_the_models_rest_times_returns():
    draft = _generate(PUSH, ["bench", "ohp", "dips", "fly"], rest=180, minutes=30, preferred_exercise_ids=["fly"])
    assert set(_sets(draft)) == {"bench", "ohp", "dips", "fly"}
    assert not any("케이블 플라이" in warning for warning in draft.warnings)


def test_preference_for_another_spelling_protects_the_exercise():
    other_spelling = {**_row("press2", "레그프레스", "quadriceps"), "efficiency_tier": 7}
    draft = _generate([*PICKED_ROWS, other_spelling, CALF], FULL_PICK, split="custom", target_muscles=PICKED,
                      preferred_exercise_ids=["press2"])
    assert set(_sets(draft)) == {*FULL_PICK, "calf"} - {"squat"}


def test_empty_note_wording_is_not_a_request():
    # The prompt writes the same word when there is no note at all.
    draft = _generate(PUSH, ["bench", "ohp", "pushdown"], user_note=" 없음 ")
    assert len(draft.routine_blocks) == 5


def test_sets_above_three_make_room_for_missing_groups():
    planned = ["squat", "bench", "row"]
    draft = _generate(FULL_BODY, planned, sets=5, rest=60, split="full_body")
    assert len(draft.routine_blocks) == len(_muscles(draft)) == 5
    assert all(_sets(draft)[cid] >= 3 for cid in planned)
    assert draft.total_estimated_time <= 45


def test_group_lost_to_the_final_time_trim_gets_a_shorter_exercise():
    # Fits with the model's 60 s rest, not with the 120 s the server prescribes for compound lifts.
    draft = _generate(PUSH, ["bench", "ohp", "dips"], sets=2, rest=60, minutes=20)
    assert set(_sets(draft)) == {"bench", "ohp", "pushdown"}
    assert draft.total_estimated_time <= 20
    assert any("머신 딥스" in warning for warning in draft.warnings)


def test_only_exercise_for_a_group_returns_when_it_fits_after_all():
    # The model's 180 s rest pushed it out, but the server prescribes 75 s for it.
    draft = _generate([PUSH[0], PUSH[3], PUSH[6]], ["bench", "ohp", "pushdown"], sets=2, rest=180, minutes=20)
    assert set(_sets(draft)) == {"bench", "ohp", "pushdown"}
    assert draft.total_estimated_time <= 20
    assert not any("케이블 푸시다운" in warning for warning in draft.warnings)


@pytest.mark.parametrize("level,covered", [(1, True), (2, False)])
def test_mildly_sore_missing_group_gets_light_work_only(level, covered):
    draft = _generate(PUSH, ["bench", "ohp"], minutes=30, doms_data={"triceps": level})
    assert ("triceps" in _muscles(draft)) is covered
    assert all(len(b.prescription) <= 2 for b in draft.routine_blocks if b.primary_muscles == ["triceps"])


GRID_SPLITS = {
    "push": ["chest", "front-deltoids", "triceps"],
    "legs": ["quadriceps", "hamstring", "gluteal"],
    "full_body": ["chest", "upper-back", "front-deltoids", "quadriceps", "hamstring", "gluteal", "abs"],
    "custom": PICKED,
}


@pytest.mark.parametrize("goal", ["strength", "hypertrophy", "fatloss"])
@pytest.mark.parametrize("minutes", [20, 30, 45, 60, 90])
@pytest.mark.parametrize("split", sorted(GRID_SPLITS))
def test_no_repeat_is_left_while_a_requested_group_is_missing(split, minutes, goal):
    groups = GRID_SPLITS[split]
    rows = [
        _row(f"{muscle}-{kind}", f"{muscle} {kind}", muscle, kind, equipment)
        for muscle in groups for kind, equipment in (("COMPOUND", "MACHINE"), ("ISOLATION", "CABLE"))
    ]
    picks = [row["id"] for row in rows][:_target_exercise_count(minutes)]   # two per group, so later groups miss out
    draft = _generate(rows, picks, split=split, minutes=minutes, goal=goal,
                      target_muscles=groups if split == "custom" else [])
    assert draft.generation_status == "success"
    assert _muscles(draft) == set(groups) or len(draft.routine_blocks) == len(_muscles(draft))
    assert draft.total_estimated_time <= minutes
    assert sum(_sets(draft).values()) <= _calculate_max_total_sets(minutes, goal)


# --- one bad value does not discard the model's routine ---------------------------------

@pytest.mark.parametrize("field,value", [
    ("target_reps", 0), ("rest_time_sec", -30), ("rest_time_sec", 3600),
    ("target_rir", 9), ("target_rir", -1), ("sets", 0), ("sets", 1000),
])
def test_unusable_number_is_replaced_by_the_server(field, value):
    picks = ["bench", "ohp", "pushdown"]
    output = _draft(PUSH, picks, 3)
    for exercise in output.exercises:
        exercise.target_rir = 2
        setattr(exercise, field, value)
    draft = _serve(PUSH, output)
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert set(picks) <= set(_sets(draft))
    assert draft.total_estimated_time <= 45
    for block in draft.routine_blocks:
        assert 1 <= len(block.prescription) <= 5
        assert all((s.target_rir, s.target_reps > 0, 0 < s.target_rest_sec <= 180) == (2, True, True)
                   for s in block.prescription)


# --- the validator alone decides whether an invalid pick is repaired or the draft gives way to the fallback

GHOST = _row("ghost", "유령 프레스", "chest")   # never in the catalog
GHOSTS = [{**GHOST, "id": f"ghost{i}"} for i in range(5)]
CORE_PUSH = [PUSH[0], PUSH[3], PUSH[6]]
INVALID_PICKS = [   # row the model picked, request that rules it out
    (GHOST, {}),
    (_row("squat", "바벨 스쿼트", "quadriceps", triggers="knees"),
     {"pain_areas": [PainAreaEntry(body_part="오른쪽 무릎 통증")]}),
    (_row("smith", "스미스 머신 프레스", "chest", equipment="SMITH_MACHINE"), {"equipment": ["SMITH_MACHINE"]}),
]


def _repair_warnings(draft):
    return [warning for warning in draft.warnings if is_guard_replacement_warning(warning)]


def _assert_repaired(draft, safe_rows):
    """A success made of safe rows only, no movement twice, and the user is told about the repair."""
    assert (draft.generation_status, draft.status_reason_code, draft.is_fallback) == ("success", "none", False)
    names = {row["id"]: row["name_kr"] for row in safe_rows}
    assert draft.routine_blocks
    assert set(_sets(draft)) <= set(names)
    assert len(_sets(draft)) == len({block.exercise_name for block in draft.routine_blocks}) == len(draft.routine_blocks)
    assert all(block.exercise_name == names[block.exercise_id] and block.prescription for block in draft.routine_blocks)
    assert _repair_warnings(draft)
    assert not _reports_discarded_draft(draft)


def _reports_discarded_draft(draft):
    return any("조건에 맞지 않는 운동이 있어" in warning and "AI 루틴을 쓰지 않" in warning for warning in draft.warnings)


def _assert_safe_fallback(draft, safe_rows):
    assert (draft.generation_status, draft.status_reason_code, draft.is_fallback) == ("fallback", "schemaError", True)
    # A complete routine the app can show, from the safe rows only.
    names = {row["id"]: row["name_kr"] for row in safe_rows}
    assert draft.routine_blocks
    assert set(_sets(draft)) <= set(names)
    assert len(_sets(draft)) == len(draft.routine_blocks)
    assert [block.order for block in draft.routine_blocks] == list(range(1, len(draft.routine_blocks) + 1))
    assert all(block.exercise_name == names[block.exercise_id] and block.prescription for block in draft.routine_blocks)
    assert 0 < draft.total_estimated_time <= 45
    assert sum(_sets(draft).values()) <= _calculate_max_total_sets(45, "hypertrophy")
    # Nothing of the discarded draft is shown, the user is told why, and the provider is not blamed for it.
    assert draft.summary_title != "테스트 루틴"
    assert all(block.exercise_rationale != "모델이 고른 운동" for block in draft.routine_blocks)
    assert not any(block.substitution_candidates for block in draft.routine_blocks)
    assert _reports_discarded_draft(draft)
    assert not any(is_guard_replacement_warning(warning) for warning in draft.warnings)
    assert not any("연결" in line for line in draft.rationale_summary)


@pytest.mark.parametrize("others,position,replacements", [
    (["bench", "ohp", "pushdown"], 0, ["bench", "ohp", "pushdown"]),
    (["bench", "ohp", "pushdown"], 1, ["ohp", "pushdown"]),
    (["bench", "ohp", "pushdown"], 2, ["pushdown"]),
    (["pushdown", "ohp", "bench"], 1, ["bench"]),
])
@pytest.mark.parametrize("bad_row,limits", INVALID_PICKS)
def test_invalid_pick_may_take_an_exercise_planned_for_later(bad_row, limits, others, position, replacements):
    # The valid picks use up the pool. The validator gives the invalid one an exercise that is planned later, and
    # when that one comes it is a repeat: replaced in turn, or dropped once nothing is left.
    catalog = [*CORE_PUSH, bad_row] if limits else CORE_PUSH
    picks = [*others[:position], bad_row["id"], *others[position:]]
    draft = _serve(catalog, _draft([*CORE_PUSH, bad_row], picks, 3), **limits)
    _assert_repaired(draft, CORE_PUSH)
    assert set(_sets(draft)) == {"bench", "ohp", "pushdown"}
    names = {row["id"]: row["name_kr"] for row in CORE_PUSH}
    assert draft.warnings == [guard_replacement_warning(names[cid]) for cid in replacements]


@pytest.mark.parametrize("bad_row,limits", INVALID_PICKS)
def test_invalid_pick_after_the_pool_is_used_up_discards_the_whole_draft(bad_row, limits):
    catalog = [*CORE_PUSH, bad_row] if limits else CORE_PUSH
    picks = ["bench", "ohp", "pushdown", bad_row["id"]]
    draft = _serve(catalog, _draft([*CORE_PUSH, bad_row], picks, 3), **limits)
    _assert_safe_fallback(draft, CORE_PUSH)
    assert set(_sets(draft)) == {"bench", "ohp", "pushdown"}


@pytest.mark.parametrize("picks", [
    ["ghost", "bench", "ghost2"], ["bench", "ghost", "ghost"],
    ["bench", "bench", "ghost"],   # the validator goes in order, so the repeat gets the spare one first
])
def test_one_spare_candidate_covers_only_the_first_pick_that_needs_it(picks):
    rows = [PUSH[0], GHOST, {**GHOST, "id": "ghost2"}]
    _assert_safe_fallback(_serve([PUSH[0], PUSH[3]], _draft(rows, picks, 3)), [PUSH[0], PUSH[3]])


@pytest.mark.parametrize("pool_size", [1, 2, 3])
def test_every_pick_order_ends_the_way_the_validator_decides(monkeypatch, pool_size):
    # Every draft one pick longer than the pool, made of valid picks, repeats and unknown ids in any order.
    pool, unknown = CORE_PUSH[:pool_size], GHOSTS[:2]
    decisions = []

    def validator(output, *args, **kwargs):
        result = validate_and_repair_routine_output(output, *args, **kwargs)
        decisions.append(([exercise.exercise_id for exercise in output.exercises], *result))
        return result

    monkeypatch.setattr("engines.llm_parser.validate_and_repair_routine_output", validator)
    outcomes = set()
    for picks in product([row["id"] for row in [*pool, *unknown]], repeat=pool_size + 1):
        decisions.clear()
        draft = _serve(pool, _draft([*pool, *unknown], picks, 3))
        assert [seen for seen, _, _ in decisions] == [list(picks)]   # asked once, about the draft as it was written
        _, validated, reason = decisions[0]
        outcomes.add((draft.generation_status, reason))
        if validated is None:
            _assert_safe_fallback(draft, pool)
            continue
        assert {exercise.exercise_id for exercise in validated.exercises} <= set(_sets(draft)), picks
        assert _repair_warnings(draft) == validated.warnings, picks
        if any(pick.startswith("ghost") for pick in picks):
            _assert_repaired(draft, pool)
        assert draft.generation_status == "success" and len(_sets(draft)) == len(draft.routine_blocks), picks
    assert outcomes == {("success", "none"), ("fallback", "emptyCandidate")}


@pytest.mark.parametrize("picks,minutes,reason", [
    (["bench", "ghost"], 45, "emptyCandidate"),   # no candidate left for the unknown id
    (["ghost", "bench"], 6, "schemaError"),       # repaired, but six minutes hold a single set
])
def test_guard_and_the_validators_own_reason_are_logged(caplog, picks, minutes, reason):
    with caplog.at_level("WARNING"):
        draft = _serve([PUSH[0]], _draft([PUSH[0], GHOST], picks, 3), minutes=minutes)
    assert draft.is_fallback
    assert sum("위반 감지" in message for message in caplog.messages) == 1
    assert "[Guard] constraint=hallucination" in caplog.messages
    assert any(f"(reason={reason})" in message for message in caplog.messages)


@pytest.mark.parametrize("picks,repaired", [(["bench", "ghost"], False), (["ghost", "bench"], True)])
def test_schema_repair_path_follows_the_same_policy(picks, repaired):
    raw = _draft([PUSH[0], GHOST], picks, 3).model_dump_json()
    draft = _generate([PUSH[0]], [], error=OutputParserException("bad output", llm_output=raw))
    (_assert_repaired if repaired else _assert_safe_fallback)(draft, [PUSH[0]])


def test_fallback_for_a_mixed_draft_does_not_depend_on_that_draft():
    # The valid picks carry unusual sets, rest and substitutions, none of which may reach the replacement routine.
    rows = [*CORE_PUSH, *GHOSTS]
    mixed = _serve(CORE_PUSH, _draft(rows, ["pushdown", "bench", "ohp", "ghost0"], 5, rest=30, swaps=["bench"]))
    unusable = _serve(CORE_PUSH, _draft(GHOSTS, [row["id"] for row in GHOSTS], 1))
    model_down = _generate(CORE_PUSH, [], error=RuntimeError("provider down"))
    assert mixed.model_dump(exclude={"routine_draft_id"}) == unusable.model_dump(exclude={"routine_draft_id"})
    assert mixed.routine_blocks == model_down.routine_blocks != []


def test_fallback_for_a_mixed_draft_is_recorded_as_one(monkeypatch):
    monkeypatch.setenv("ENABLE_RULE_CRITIC_TELEMETRY", "true")
    with patch("engines.routine_telemetry.emit_routine_quality_telemetry") as emit:
        _serve(CORE_PUSH, _draft([*CORE_PUSH, GHOST], ["bench", "ohp", "pushdown", "ghost"], 3))
    payload = emit.call_args.args[0]
    assert (payload["fallback_used"], payload["fallback_reason"]) == (True, "validation_failed")
    assert (payload["repair_count"], payload["hard_violation_count"]) == (0, 0)


@pytest.mark.parametrize("picks", [
    ["ghost", "bench"], ["bench", "ghost"],
    # The unknown id comes before the repeat and gets the spare exercise. The repeat is dropped.
    ["bench", "ghost", "bench"], ["ghost", "bench", "bench"],
])
def test_invalid_pick_with_a_replacement_is_swapped_with_a_warning(picks):
    draft = _serve([PUSH[0], PUSH[3]], _draft([PUSH[0], GHOST], picks, 3))
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert set(_sets(draft)) == {"bench", "ohp"}
    assert draft.warnings == [guard_replacement_warning("오버헤드 프레스")]
    bench = next(block for block in draft.routine_blocks if block.exercise_id == "bench")
    assert bench.exercise_rationale == "모델이 고른 운동"   # the valid pick keeps its own place


def test_rejected_id_does_not_return_as_a_supplemental_candidate():
    # "calf" is a safe catalog row outside the prompt pool, so the model can only have made the id up.
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    rows = [*PICKED_ROWS, *extra, CALF]
    draft = _serve(rows, _draft(rows, [*FULL_PICK[:4], "calf"], 3), split="custom", target_muscles=PICKED)
    assert draft.generation_status == "success"
    assert "calf" not in _sets(draft)
    assert any(is_guard_replacement_warning(warning) for warning in draft.warnings)


def test_supplemental_candidate_is_no_replacement_for_a_rejected_id():
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    pool = [*PICKED_ROWS, *extra[:7]]   # exactly the 12 prompt slots, all of them picked
    rows = [*pool, CALF]
    picks = [*(row["id"] for row in pool), "calf"]
    draft = _serve(rows, _draft(rows, picks, 3), split="custom", target_muscles=PICKED)
    _assert_safe_fallback(draft, pool)   # without "calf", which only the completion may use


def test_rejected_id_stays_out_after_the_repair_used_later_picks():
    # The same picks with "calf" first are repaired. Calves are still missing then, and "calf" is the only extra row.
    extra = [_row(f"{muscle}{i}", f"{muscle} 머신 {i}", muscle) for muscle in PICKED[:3] for i in range(5)]
    pool = [*PICKED_ROWS, *extra[:7]]
    rows = [*pool, CALF]
    picks = ["calf", *(row["id"] for row in pool)]
    draft = _serve(rows, _draft(rows, picks, 3), split="custom", target_muscles=PICKED)
    _assert_repaired(draft, pool)


# --- a draft without anything usable is discarded for the rule-based routine -------------

NOTHING_USABLE = {   # safe rows, rows the model picked, request
    "hallucination": (CORE_PUSH, GHOSTS, {}),
    "pain": (
        [_row("curl", "레그 컬", "hamstring", "ISOLATION")],
        [_row("squat", "바벨 스쿼트", "quadriceps", triggers="knees"),
         _row("press", "레그 프레스", "quadriceps", triggers="knees")],
        {"split": "legs", "pain_areas": [PainAreaEntry(body_part="오른쪽 무릎 통증")]}),
    "equipment": (
        [PUSH[0]],
        [_row("smith", "스미스 머신 프레스", "chest", equipment="SMITH_MACHINE"),
         _row("smith2", "스미스 숄더 프레스", "front-deltoids", equipment="SMITH_MACHINE")],
        {"equipment": ["SMITH_MACHINE"]}),
    "severe soreness": ([PUSH[6]], PUSH[:2], {"doms_data": {"chest": 3}}),
}


@pytest.mark.parametrize("through_schema_repair", [False, True])
@pytest.mark.parametrize("case", sorted(NOTHING_USABLE))
def test_draft_without_any_usable_pick_becomes_the_safe_fallback(case, through_schema_repair):
    safe, bad, request_fields = NOTHING_USABLE[case]
    rows = safe if case == "hallucination" else [*bad, *safe]
    output = _draft(bad, [row["id"] for row in bad], 3)
    if through_schema_repair:
        error = OutputParserException("bad output", llm_output=output.model_dump_json())
        draft = _generate(rows, [], error=error, **request_fields)
    else:
        draft = _serve(rows, output, **request_fields)
    _assert_safe_fallback(draft, safe)
    assert set(_sets(draft)) == {row["id"] for row in safe}


def test_validator_limit_on_invalid_picks_leads_to_the_safe_fallback(monkeypatch):
    # Both ghosts have a replacement here, but the validator refuses to repair that many.
    monkeypatch.setattr("engines.llm_parser.validate_and_repair_routine_output",
                        partial(validate_and_repair_routine_output, max_repairs=1))
    draft = _serve(PUSH, _draft([PUSH[0], *GHOSTS], ["bench", "ghost0", "ghost1"], 3))
    _assert_safe_fallback(draft, PUSH)


def test_unusable_picks_are_replaced_while_the_pool_has_one_for_each():
    draft = _serve(CORE_PUSH, _draft(GHOSTS, ["ghost0", "ghost1", "ghost2"], 3))
    assert (draft.generation_status, draft.is_fallback) == ("success", False)
    assert set(_sets(draft)) == {row["id"] for row in CORE_PUSH}
    assert sum(is_guard_replacement_warning(warning) for warning in draft.warnings) == 3


@pytest.mark.parametrize("picks", [["ghost0", "ghost1"], ["bench", "ghost0"], ["ghost0", "bench"]])
def test_unusable_draft_still_fails_when_the_fallback_has_nothing_to_offer(picks):
    # Five minutes are only the warm-up, so not even one set of the safe candidate fits.
    draft = _serve([PUSH[0]], _draft([PUSH[0], *GHOSTS], picks, 3), minutes=5)
    assert (draft.generation_status, draft.status_reason_code, draft.is_fallback) == ("failed", "emptyCandidate", False)
    assert draft.routine_blocks == []
    assert not _reports_discarded_draft(draft)   # there is no replacement routine to announce
    # The answer names the real obstacle, the same one as without any draft.
    model_down = _generate([PUSH[0]], [], error=RuntimeError("provider down"), minutes=5)
    assert draft.model_dump(exclude={"routine_draft_id"}) == model_down.model_dump(exclude={"routine_draft_id"})


@pytest.mark.parametrize("pick,reported", [("ghost0", True), ("bench", False)])
def test_invalid_pick_is_reported_even_when_the_draft_fails_for_another_reason(pick, reported):
    # The bad pick has a replacement, but six minutes hold a single set and a success needs two.
    draft = _serve(PUSH, _draft([*PUSH, *GHOSTS], [pick], 3), minutes=6)
    assert (draft.generation_status, draft.status_reason_code, draft.is_fallback) == ("fallback", "schemaError", True)
    assert _sets(draft) == {"bench": 1}
    assert _reports_discarded_draft(draft) is reported


# --- text about the exercise list --------------------------------------------------------

def _with_text(rows, picks, *lines, title="밀기 루틴", warnings=(), sets=3):
    return _draft(rows, picks, sets).model_copy(
        update={"summary_title": title, "rationale_summary": list(lines), "warnings": list(warnings)})


@pytest.mark.parametrize("line", [
    "운동 3개로 구성했습니다.",
    "총 3개의 운동을 골랐습니다.",
    "세 가지 운동으로 가슴부터 자극합니다.",
    "3종목으로 45분에 맞췄습니다.",
    "운동은 총 세 개입니다.",
    "총 3개로 구성했습니다.",
    "가슴 운동 1개, 어깨 운동 1개, 삼두 운동 1개입니다.",
    "복합 운동 2개를 먼저 배치했습니다.",
    "총 3개의 밀기 운동으로 구성했습니다.",
    "운동 개수는 3개로 맞췄습니다.",
])
def test_summary_does_not_keep_the_old_exercise_count(line):
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp", "pushdown"], line, "휴식은 충분히 잡았습니다."))
    assert len(draft.routine_blocks) == 5
    assert draft.rationale_summary == ["최종 루틴은 운동 5개로 구성했습니다.", "휴식은 충분히 잡았습니다."]


@pytest.mark.parametrize("line", [
    "운동당 3세트를 배치했습니다.",
    "운동 3개월 차에 맞춘 강도입니다.",
    "3개 부위를 고르게 자극합니다.",
    "45분 안에 끝나도록 운동 순서를 정했습니다.",
])
def test_text_without_an_exercise_count_is_untouched(line):
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp", "pushdown"], line))
    assert draft.rationale_summary == [line]


def test_only_the_stale_sentence_is_replaced():
    line = "운동 3개로 구성했습니다. 어깨 부담을 줄이도록 순서를 정했습니다."
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp", "pushdown"], line))
    assert draft.rationale_summary == ["최종 루틴은 운동 5개로 구성했습니다. 어깨 부담을 줄이도록 순서를 정했습니다."]


@pytest.mark.parametrize("title,expected", [
    ("핵심 운동 3개 밀기 루틴", "핵심 운동 5개 밀기 루틴"),
    ("3종목 밀기 루틴", "5종목 밀기 루틴"),
    ("가슴 운동 3개 루틴", "맞춤 운동 루틴"),    # a number for one part cannot be corrected safely
    ("밀기 루틴", "밀기 루틴"),
])
def test_title_follows_the_final_count(title, expected):
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp", "pushdown"], "밀기 중심입니다.", title=title))
    assert draft.summary_title == expected


def test_number_word_is_replaced_and_not_the_word_before_it():
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp"], "밀기 중심입니다.", title="핵심 운동 모두 두 개 루틴"))
    assert draft.summary_title == f"핵심 운동 모두 {len(draft.routine_blocks)} 개 루틴"


def test_numbers_in_safety_advice_are_never_rewritten():
    # Three is also the number of exercises the model picked, but this sentence is about some of them only.
    warnings = ["어깨에 부담이 가는 운동 3개는 통증이 있으면 건너뛰세요.", "통증이 있으면 운동은 3개만 하세요."]
    draft = _serve(PUSH, _with_text(PUSH, ["bench", "ohp", "pushdown"], "밀기 중심입니다.", warnings=warnings))
    assert len(draft.routine_blocks) == 5
    assert draft.warnings == warnings


def test_text_does_not_say_an_added_muscle_was_left_out():
    output = _with_text(PUSH, ["bench", "ohp"], "삼두는 다음 세션으로 미뤘습니다.", warnings=[
        "시간이 짧아 삼두 운동은 제외했습니다. 통증이 있으면 멈추세요.", "시간상 삼두 운동은 생략했습니다.",
        "삼두 부담이 큰 동작은 제외했습니다."])
    draft = _serve(PUSH, output, minutes=30)
    assert "triceps" in _muscles(draft)
    assert draft.rationale_summary == [f"최종 루틴은 운동 {len(draft.routine_blocks)}개로 구성했습니다."]
    assert draft.warnings == ["통증이 있으면 멈추세요.", "삼두 부담이 큰 동작은 제외했습니다."]


def test_count_is_corrected_when_the_server_removes_exercises():
    output = _with_text(PUSH, ["bench", "incline", "ohp", "dips"], "운동 4개로 구성했습니다.")
    draft = _serve(PUSH, output, minutes=20)
    assert len(draft.routine_blocks) < 4
    assert draft.rationale_summary == [f"최종 루틴은 운동 {len(draft.routine_blocks)}개로 구성했습니다."]


def test_text_about_a_swapped_out_exercise_is_replaced():
    output = _with_text(PICKED_ROWS, FULL_PICK, "운동 5개로 구성했습니다.", "하체는 레그 프레스로 마무리합니다.",
                        "등은 시티드 로우로 채웠습니다.")
    draft = _serve([*PICKED_ROWS, CALF], output, split="custom", target_muscles=PICKED)
    assert "press" not in _sets(draft)
    assert draft.rationale_summary == [
        "운동 5개로 구성했습니다.", "최종 루틴은 운동 5개로 구성했습니다.", "등은 시티드 로우로 채웠습니다."]


def test_text_is_untouched_when_the_exercise_list_is():
    picks = ["bench", "ohp", "pushdown", "incline", "raise"]
    draft = _serve(PUSH, _with_text(PUSH, picks, "가슴 운동 2개를 포함해 운동 5개로 구성했습니다."))
    assert set(_sets(draft)) == set(picks)
    assert draft.rationale_summary == ["가슴 운동 2개를 포함해 운동 5개로 구성했습니다."]
