"""Catalog edges: rows without name_kr, one movement spelled two ways, neck and English pain wording.

All rows are synthetic and only public functions are called.
"""
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from engines.candidate_ranker import format_candidates_for_prompt, score_candidate_exercises
from engines.fallback import generate_fallback_routine
from engines.llm_parser import validate_and_repair_routine_output
from engines.muscle_mapping import expand_korean_pain_areas
from engines.post_validation_guard import audit_routine_output
from engines.registry import MUSCLE_SLUGS
from engines.routine_pipeline import generate_smart_routine
from engines.schemas import LLMExercisePlan, LLMRoutineOutput, PainAreaEntry, RoutineRequest


def _row(cid, name_kr, name_en=None, muscle="upper-back", triggers=None, equipment="MACHINE", tier=3):
    return {
        "id": cid, "name_kr": name_kr, "name_en": name_en, "primary_muscle": muscle, "secondary_muscle": None,
        "equipment_req": equipment, "difficulty_tier": 2, "efficiency_tier": tier,
        "pain_triggers": triggers, "movement_type": "COMPOUND",
    }


def _pain(*parts):
    return [PainAreaEntry(body_part=part) for part in parts]


def _added(wording):
    return [area.body_part for area in expand_korean_pain_areas(_pain(wording))[1:]]


def _pool(rows, **kwargs):
    return score_candidate_exercises(rows, ["upper-back"], **kwargs)


def _output(*rows):
    return LLMRoutineOutput(
        total_estimated_time=30, summary_title="테스트 루틴", rationale_summary=["테스트"], warnings=[],
        exercises=[
            LLMExercisePlan(
                exercise_id=row["id"], exercise_name="테스트", movement_type="COMPOUND",
                primary_muscles=[row["primary_muscle"]], equipment_type=row["equipment_req"],
                target_reps=10, sets=3, rest_time_sec=90, target_rir=2, exercise_rationale="테스트",
            )
            for row in rows
        ],
    )


def _fallback_draft(rows, *pain):
    """The whole pipeline with the model down, so the rule-based fallback answers."""
    req = RoutineRequest(target_split_label="custom", target_muscles=["upper-back"],
                         time_available_min=45, pain_areas=_pain(*pain))
    with patch("engines.routine_pipeline.get_candidate_exercises", return_value=rows), \
         patch("engines.routine_pipeline.get_llm", side_effect=RuntimeError("no llm in unit tests")):
        return generate_smart_routine(req, MagicMock(spec=Session), profile=None, recent_sets=[])


# --- one movement, two spellings ----------------------------------------------

SAME_MOVEMENT = [
    ("랫 풀다운", "랫풀다운"),
    ("랫 풀-다운", "랫 풀다운"),
    ("랫 풀–다운", "랫 풀다운"),
    ("T-바 로우", "T.바 로우"),
    ("T. 바 로우", "T.바 로우"),
    ("랫 풀다운 - 와이드", "랫 풀다운-와이드"),
    ("랫 풀다운 - 와이드", "랫 풀다운 (와이드)"),
    ("시티드 로우 (와이드)", "시티드 로우 와이드"),
    ("시티드 로우（와이드）", "시티드 로우 [와이드]"),
    ("바벨/덤벨 로우", "바벨·덤벨 로우"),
    ("바벨ㆍ덤벨 로우", "바벨, 덤벨 로우"),
    ("인클라인 로우 (45°)", "인클라인 로우 45°"),
    ("풀업 (+10kg)", "풀업 + 10 kg"),
    ("풀업 −10kg", "풀업 -10kg"),
    ("LAT 풀다운", "lat 풀다운"),
]
DIFFERENT_MOVEMENTS = [
    ("풀업 +10kg", "풀업 -10kg"),
    ("풀업 +10kg", "풀업 10kg"),
    ("풀업 (+)", "풀업 (-)"),
    ("풀업 (-)", "풀업"),
    ("풀업 + 밴드", "풀업 - 밴드"),
    ("푸시업+", "푸시업"),
    ("인클라인 로우 30°", "인클라인 로우 45°"),
    ("벤치 로우 -15°", "벤치 로우 15°"),
    ("벤치 로우 15-30°", "벤치 로우 1530°"),
    ("덤벨 로우 2.5kg", "덤벨 로우 25kg"),
    ("덤벨 로우 80%", "덤벨 로우 80"),
    ("1/2 풀업", "12 풀업"),
    ("풀업 1 (5)", "풀업 15"),
    ("시티드 로우 (와이드)", "시티드 로우 (내로우)"),
]


@pytest.mark.parametrize("first,second", SAME_MOVEMENT)
def test_spelling_variants_share_one_pool_slot(first, second):
    rows = [_row("a", first), _row("b", second)]
    assert [row["id"] for row in _pool(rows)] == ["a"]
    assert [row["id"] for row in _pool(rows, preferred_exercise_ids=["b"])] == ["b"]


@pytest.mark.parametrize("first,second", DIFFERENT_MOVEMENTS)
def test_modifiers_keep_variants_apart(first, second):
    assert {row["id"] for row in _pool([_row("a", first), _row("b", second)])} == {"a", "b"}


def test_disliked_movement_cannot_return_under_another_spelling():
    rows = [_row("a", "랫 풀다운"), _row("b", "랫 풀-다운"), _row("c", "시티드 로우")]
    assert [row["id"] for row in _pool(rows, unpreferred_exercise_ids=["a"])] == ["c"]


def test_unsafe_spelling_does_not_hide_the_safe_one():
    rows = [_row("a", "랫 풀다운", triggers="shoulders", tier=1), _row("b", "랫 풀-다운")]
    assert [row["id"] for row in _pool(rows, pain_areas=_pain("shoulder"))] == ["b"]


def test_repair_and_fallback_serve_one_spelling():
    rows = [_row("a", "랫 풀다운"), _row("b", "랫 풀-다운")]
    output, reason = validate_and_repair_routine_output(_output(*rows), rows, [], [])
    assert (reason, [exercise.exercise_id for exercise in output.exercises]) == ("none", ["a"])
    draft = generate_fallback_routine(RoutineRequest(time_available_min=45), rows, 12)
    assert [block.exercise_id for block in draft.routine_blocks] == ["a"]


# --- rows without name_kr -----------------------------------------------------

@pytest.mark.parametrize("missing", [None, "", "  "])
def test_row_without_korean_name_shows_its_english_name(missing):
    rows = [_row("a", missing, "Lat Pulldown"), _row("b", missing, "Seated Row")]
    pool = _pool(rows)
    assert [(row["id"], row["name_kr"]) for row in pool] == [("a", "Lat Pulldown"), ("b", "Seated Row")]
    for candidates in (pool, rows):
        assert "- Lat Pulldown (ID: a," in format_candidates_for_prompt(candidates)
    draft = _fallback_draft(rows)
    assert draft.generation_status == "fallback"
    assert {block.exercise_id for block in draft.routine_blocks} == {"a", "b"}


def test_absent_korean_name_column_is_handled_like_an_empty_one():
    row = {key: value for key, value in _row("a", None, "Lat Pulldown").items() if key != "name_kr"}
    assert _pool([row])[0]["name_kr"] == "Lat Pulldown"
    assert "- Lat Pulldown (ID: a," in format_candidates_for_prompt([row])


def test_prompt_lists_a_row_without_any_name_by_id():
    assert "- a (ID: a," in format_candidates_for_prompt([_row("a", None)])


def test_missing_korean_name_is_taken_from_the_same_english_name():
    rows = [_row("a", "랫 풀다운", "Lat Pulldown"), _row("b", None, "Lat Pull-down", tier=1)]
    assert [(row["id"], row["name_kr"]) for row in _pool(rows)] == [("b", "랫 풀다운")]
    assert _pool(rows, unpreferred_exercise_ids=["a"]) == []


@pytest.mark.parametrize("others", [
    [_row("a", "덤벨 로우", "Row", equipment="DUMBBELL")],             # other equipment
    [_row("a", "시티드 로우", "Row"), _row("c", "하이 로우", "Row")],   # two Korean names to choose from
])
def test_missing_korean_name_is_never_guessed(others):
    pool = _pool([*others, _row("b", None, "Row")])
    assert {row["id"]: row["name_kr"] for row in pool}["b"] == "Row"
    assert len(pool) == len(others) + 1


# --- neck pain ----------------------------------------------------------------

NECK_ROW = _row("n", "넥 익스텐션", muscle="neck")
NECK_TRIGGER_ROW = _row("t", "슈러그 로우", triggers="neck")
SAFE_ROW = _row("s", "시티드 로우")


@pytest.mark.parametrize("wording", [
    "목 통증", "목이 아파요", "목통증", "뒷목이 뻐근함", "목덜미", "목뒤가 당김", "목의 통증", "거북목 증후군",
    "일자목", "경추 통증", "목디스크", "목 디스크", "경추 디스크", "왼쪽 목 결림", "옆목 통증", "목염좌",
    "화/목 운동 후 목 통증", "neck pain", "Stiff neck", "pain in my neck", "cervical disc",
])
def test_neck_wording_is_enforced(wording):
    assert _added(wording) == ["neck"]
    rows = [NECK_ROW, NECK_TRIGGER_ROW, SAFE_ROW]
    assert [row["id"] for row in _pool(rows, pain_areas=_pain(wording))] == ["s"]
    assert [v.exercise_id for v in audit_routine_output(_output(*rows), rows, [], _pain(wording)).violations] == ["n", "t"]
    assert [block.exercise_id for block in _fallback_draft(rows, wording).routine_blocks] == ["s"]


@pytest.mark.parametrize("wording,added", [
    ("목요일부터 무릎 통증", ["무릎"]),
    ("화/목 운동 후 무릎 통증", ["무릎"]),
    ("월, 수, 목에 운동하면 허리 통증", ["허리"]),
    ("목·금 운동 후 어깨 통증", ["어깨"]),
    ("화/목 무릎 통증 없음", ["무릎"]),        # only those days are denied
    ("어깨와 목, 금요일 통증", ["어깨", "neck"]),
    ("목표 달성 후 어깨 통증", ["어깨"]),
    ("목욕 후 허리 통증", ["허리"]),
    ("목적 없음", []),
    ("종목 변경", []),
    ("목소리", []),
    ("손목 통증", ["손목"]),
    ("팔목 통증", ["손목"]),
    ("발목 통증", ["발목"]),
    ("목 통증 없음", []),
    ("목디스크 없음", []),
    ("목이랑 어깨가 아파요", ["어깨", "neck"]),
    ("목 디스크, 허리 디스크", ["neck", "허리"]),
    ("necklace", []),
])
def test_words_containing_the_neck_syllable_are_not_neck_pain(wording, added):
    assert _added(wording) == added


def test_neck_pain_does_not_spread_to_neighbouring_muscles():
    rows = [_row("u", "로우"), _row("z", "슈러그", muscle="trapezius"), _row("d", "프레스", muscle="front-deltoids")]
    assert len(_pool(rows, pain_areas=_pain("목 통증"))) == 3


# --- English pain phrases -----------------------------------------------------

@pytest.mark.parametrize("wording,added", [
    ("left knee pain", ["knee"]),
    ("Both knees hurt", ["knees"]),
    ("lower back pain", ["lower-back"]),
    ("low back pain", ["lower-back"]),
    ("upper back strain", ["upper-back"]),
    ("upper and lower back pain", ["upper-back", "lower-back"]),
    ("lower/upper back", ["upper-back", "lower-back"]),
    ("my back hurts", ["back"]),
    ("my pain is back and shoulder", ["back", "shoulder"]),
    ("bicep tendonitis", ["biceps"]),
    ("kneecap pain", ["knee"]),
    ("sore shoulder and wrist", ["shoulder", "wrist"]),
    ("tight hamstrings", ["hamstring"]),
    ("calf strain", ["calves"]),
    ("knee통증", ["knee"]),
    ("no knee pain but shoulder pain", ["shoulder"]),
    ("no pain in left knee, right one hurts", ["knee"]),   # the leftover clause may be the same part
])
def test_english_phrase_names_the_part(wording, added):
    assert _added(wording) == added


@pytest.mark.parametrize("wording,added", [
    ("knee pain is back", ["knee"]),
    ("knee pain came back", ["knee"]),
    ("back of the knee", ["knee"]),
    ("knee pain after back squats", ["knee"]),
    ("wrist pain after hip-hop class", ["wrist"]),
    ("no knee pain", []),
    ("no pain in my knee", []),
    ("left knee: no pain", []),
    ("no knee or hip pain", []),
    ("feedback session", []),
])
def test_english_wording_without_that_pain_adds_nothing(wording, added):
    assert _added(wording) == added


@pytest.mark.parametrize("name", [*sorted(MUSCLE_SLUGS), "shoulder", "shoulders", "knee", "knees", "wrists", "elbow",
                                  "hips", "ankles", "back", "lowerback", "lower back", "lower_back"])
def test_names_the_filter_already_knows_are_left_alone(name):
    areas = _pain(name)
    assert expand_korean_pain_areas(areas) == areas


@pytest.mark.parametrize("slug", sorted(MUSCLE_SLUGS))
def test_every_catalog_muscle_is_found_inside_a_phrase(slug):
    assert _added(f"sore {slug.replace('-', ' ')} today") == [slug]


def test_english_phrase_filters_every_layer():
    rows = [_row("k", "레그 프레스", triggers="knees"), SAFE_ROW]
    areas = _pain("left knee pain")
    assert [row["id"] for row in _pool(rows, pain_areas=areas)] == ["s"]
    assert [v.constraint for v in audit_routine_output(_output(rows[0]), rows, [], areas).violations] == ["pain_area"]
    draft = generate_fallback_routine(RoutineRequest(time_available_min=45, pain_areas=areas), rows, 12)
    assert [block.exercise_id for block in draft.routine_blocks] == ["s"]
    assert [block.exercise_id for block in _fallback_draft(rows, "left knee pain").routine_blocks] == ["s"]
