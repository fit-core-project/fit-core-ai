"""
Routine generation pipeline orchestrator.

This module currently exceeds the 100-line threshold, but the size is
intentional for now: it contains orchestration only, while domain logic is
delegated to focused modules.

Structure:
- generate_smart_routine: end-to-end orchestration (public).
- _fallback: delegates fallback routine response generation.
- _finalize_success: converts a successful LLM output into a draft response.
- _complete_draft: covers requested muscles a valid draft misses and fills it up to the exercise count.
- _refresh_summary: corrects the model's text after the server changed the exercise list.
- _deterministic_or_fallback: applies deterministic prescription and time checks.
- _validate_or_fallback: validates/repairs LLM output before deterministic handling; a draft the validator
  cannot repair is discarded as a whole for a flagged fallback routine.

Domain logic is delegated to candidate_ranker, prompt_builder, prescription.*,
llm_parser, fallback, muscle_mapping, and llm_router.

Revisit trigger: if the LLM interaction block (around line 210-249) grows more
complex or takes on a separate responsibility, consider splitting it into
pipeline_llm.py.
"""
import asyncio
import logging
import os
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError
from sqlalchemy.orm import Session

from .candidate_pool_policy import get_candidate_pool_size
from .candidate_ranker import (
    _candidate_is_safe,
    _identity_keys,
    format_candidates_for_prompt,
    movement_key,
    score_candidate_exercises,
    unique_movements,
)
from .db_queries import get_candidate_exercises
from .fallback import (
    _debug_print_draft,
    _debug_print_llm_output,
    _debug_print_prompt,
    build_routine_draft,
    generate_fallback_routine,
)
from .korean_text_guard import _MUSCLE_LABELS, _SUMMARY_FALLBACK
from .llm_router import StatusReasonCode, classify_llm_error, get_llm, map_llm_error, resolve_llm_provider
from .llm_parser import (
    SchemaRepairError,
    _coverage_targets,
    catalog_display_name,
    classify_validation_error,
    guard_replacement_warning,
    normalize_llm_response,
    extract_raw_llm_output_from_exception,
    parse_json_candidate,
    trim_routine_to_time_budget,
)
from .log_redaction import sanitize_exception_for_log, summarize_text_for_log
from .muscle_mapping import expand_korean_pain_areas, get_mapped_targets, routine_restrictions, split_label_to_muscles
from .prescription.adjustments import _calculate_max_total_sets, _target_exercise_count
from .prescription.estimator import estimate_routine_time_min
from .prescription.params import GOAL_PARAMS, _goal_key
from .prescription.targets import apply_deterministic_targets
from .prompt_builder import _format_request_pain_areas, build_system_prompt
from .schemas import (
    LLMExercisePlan,
    LLMRoutineOutput,
    RecentSetRecord,
    RoutineDraftResponse,
    RoutineRequest,
    UserProfileContext,
)
from .temperature_policy import resolve_generation_temperature
from .routine_telemetry import classify_fallback_reason, observe_routine_quality

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"true", "1", "yes", "on"}


def _local_raw_json_invoke_flag_enabled() -> bool:
    return os.getenv("ENABLE_LOCAL_RAW_JSON_INVOKE", "").strip().lower() in _TRUE_VALUES


def _should_use_local_raw_json_invoke() -> bool:
    return (
        _local_raw_json_invoke_flag_enabled()
        and resolve_llm_provider().effective_provider == "local"
    )


def _extract_llm_message_content(message) -> str:
    content, _shape = _extract_llm_message_content_with_shape(message)
    return content


def _content_length_bucket(value: str) -> str:
    length = len(value or "")
    if length == 0:
        return "empty"
    if length < 100:
        return "short_lt_100"
    if length < 1000:
        return "medium_lt_1000"
    return "long_gte_1000"


def _safe_metadata_category(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) <= 64 and all(char.isalnum() or char in "_.:-" for char in text):
        return text
    return "present"


def _text_from_content_blocks(blocks: list[Any]) -> str:
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def _extract_response_metadata(message) -> dict[str, Any]:
    metadata = getattr(message, "response_metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _extract_llm_message_content_with_shape(message) -> tuple[str, dict[str, Any]]:
    response_class = type(message).__name__
    content_value = getattr(message, "content", None)
    content_present = content_value is not None
    content_type = type(content_value).__name__ if content_present else "missing"
    text: Optional[str] = None

    if isinstance(content_value, str):
        text = content_value
    elif isinstance(content_value, list):
        text = _text_from_content_blocks(content_value)
    else:
        nested_message = getattr(message, "message", None)
        nested_content = getattr(nested_message, "content", None) if nested_message is not None else None
        if isinstance(nested_content, str):
            text = nested_content
            content_present = True
            content_type = "message.content:str"
        elif isinstance(nested_content, list):
            text = _text_from_content_blocks(nested_content)
            content_present = True
            content_type = "message.content:list"
        else:
            text_method = getattr(message, "text", None)
            if callable(text_method):
                try:
                    method_text = text_method()
                    if isinstance(method_text, str):
                        text = method_text
                        content_present = True
                        content_type = "text_method:str"
                except Exception:
                    text = None

    if text is None:
        text = ""

    metadata = _extract_response_metadata(message)
    usage_metadata = getattr(message, "usage_metadata", None)
    shape = {
        "raw_invoke_response_class": response_class,
        "raw_invoke_content_present": content_present,
        "raw_invoke_content_type": content_type,
        "raw_invoke_content_length_bucket": _content_length_bucket(text),
        "raw_invoke_content_stripped_empty": not bool(text.strip()),
        "raw_invoke_has_response_metadata": bool(metadata),
        "raw_invoke_finish_reason": _safe_metadata_category(
            metadata.get("finish_reason") or metadata.get("done_reason")
        ),
        "raw_invoke_done_reason": _safe_metadata_category(
            metadata.get("done_reason") or metadata.get("done")
        ),
        "raw_invoke_error_category": "present" if metadata.get("error") else None,
        "raw_invoke_usage_present": usage_metadata is not None,
    }
    return text, shape


def _invoke_local_raw_json_output_with_shape(prompt, llm, invoke_kwargs: dict) -> tuple[LLMRoutineOutput, dict[str, Any]]:
    raw_resp = (prompt | llm).invoke(invoke_kwargs)
    raw_text, shape = _extract_llm_message_content_with_shape(raw_resp)
    return normalize_llm_response(raw_text), shape


def _invoke_local_raw_json_output(prompt, llm, invoke_kwargs: dict) -> LLMRoutineOutput:
    output, _shape = _invoke_local_raw_json_output_with_shape(prompt, llm, invoke_kwargs)
    return output


def _safe_positive_int_env(name: str) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _rendered_prompt_char_count(prompt, invoke_kwargs: dict) -> int:
    try:
        messages = prompt.format_messages(**invoke_kwargs)
    except Exception:
        return 0
    return sum(len(str(message)) for message in messages)


def _fallback(
    req: RoutineRequest,
    ranked_candidates: List[dict],
    max_total_sets: int,
    doms_db: Dict[str, int],
    goal: str,
    status_reason_code: StatusReasonCode,
    recent_sets: Optional[List[RecentSetRecord]],
    profile: Optional[UserProfileContext],
) -> RoutineDraftResponse:
    return generate_fallback_routine(
        req,
        ranked_candidates,
        max_total_sets,
        doms_db,
        goal=goal,
        status_reason_code=status_reason_code,
        recent_sets=recent_sets,
        profile=profile,
    )


def _get_feedback_adjustments_if_enabled(
    db,
    user_id: Optional[str],
    candidates: List[dict],
) -> Optional[dict]:
    adjustments, _, _ = _get_feedback_adjustments_with_status(db, user_id, candidates)
    return adjustments


def _get_feedback_adjustments_with_status(
    db,
    user_id: Optional[str],
    candidates: List[dict],
) -> tuple[Optional[dict], bool, Optional[str]]:
    from .feedback_aggregation import (
        get_feedback_adjustments,
        get_feedback_aware_ranking_enabled,
    )

    if not get_feedback_aware_ranking_enabled():
        return None, False, None

    exercise_ids = [
        exercise_id
        for candidate in candidates
        if (exercise_id := str(candidate.get("id") or "").strip().lower())
    ]
    if not exercise_ids:
        return None, False, None

    try:
        return get_feedback_adjustments(
            db,
            user_id=user_id,
            exercise_ids=exercise_ids,
        ), False, None
    except Exception as exc:
        err = sanitize_exception_for_log(exc)
        logger.warning(
            "[FeedbackRanker] adjustment fetch failed type=%s category=%s",
            err['type'],
            err['category'],
        )
        return None, True, err["category"]


def _compute_feedback_stats(
    ranked: List[dict],
    adjustments: Optional[dict],
) -> dict:
    if not adjustments:
        return {"adjusted": 0, "positive": 0, "negative": 0, "abs_avg": 0.0}

    values: List[float] = []
    for candidate in ranked:
        candidate_id = str(candidate.get("id") or "").strip().lower()
        if not candidate_id:
            continue
        adjustment = adjustments.get(candidate_id)
        if adjustment is None:
            continue
        raw = getattr(adjustment, "blended_adjustment", adjustment)
        try:
            value = max(-10.0, min(10.0, float(raw)))
        except (TypeError, ValueError):
            continue
        if value != 0.0:
            values.append(value)

    if not values:
        return {"adjusted": 0, "positive": 0, "negative": 0, "abs_avg": 0.0}

    return {
        "adjusted": len(values),
        "positive": sum(1 for value in values if value > 0),
        "negative": sum(1 for value in values if value < 0),
        "abs_avg": round(sum(abs(value) for value in values) / len(values), 3),
    }


def _finalize_success(
    output: LLMRoutineOutput,
    label: str,
) -> RoutineDraftResponse:
    draft = build_routine_draft(output, "success", "none", False)
    _debug_print_draft(label, draft)
    return draft


# Working sets for an exercise the server puts in. The time fill may still raise them.
_COMPLETION_SETS = 2
# A planned exercise only gives up sets above this to pay for one the routine lacks.
_KEPT_SETS = 3
# Share of the session the time fill aims for, same as prescription.adjustments._fill_available_time.
_FILL_TARGET = 0.85
# What the prompt shows the model when the user wrote no note.
_NO_NOTE = "없음"
# Same wording as llm_parser.trim_routine_to_time_budget.
_LEFT_OUT_FOR_TIME = "시간 예산에 맞추기 위해 {} 운동을 제외했습니다."


def _complete_draft(
    validated: LLMRoutineOutput,
    req: RoutineRequest,
    ranked_candidates: List[dict],
    max_total_sets: int,
    doms_db: Dict[str, int],
    goal: str,
    db_target_muscles: List[str],
    prescribe: Callable[..., LLMRoutineOutput],
) -> LLMRoutineOutput:
    """Cover requested muscles a valid draft misses, then add exercises up to the count the prompt asked for.

    A missing muscle gets its own exercise or, when there is no room, the place of a repeated one or of a
    replacement that trains no requested muscle. Returns the same object when nothing changes. Low readiness keeps the session short on purpose, and only the model
    reads the free-text note, so such a draft may be exactly what the user asked for.
    """
    readiness = (req.readiness_level or "normal").strip().lower()
    if readiness == "low" or (req.user_note or "").strip() not in ("", _NO_NOTE):
        return validated

    completed = validated.model_copy(deep=True)
    # The server's rest times differ from the model's hints, so settle what fits before looking for gaps.
    settled = prescribe(completed, fill_time=False)
    if not trim_routine_to_time_budget(settled, req.time_available_min):
        return validated
    kept_sets = {exercise.exercise_id: exercise.sets for exercise in settled.exercises}
    completed.exercises = [e for e in completed.exercises if e.exercise_id in kept_sets]
    completed.warnings = settled.warnings
    for exercise in completed.exercises:
        exercise.sets = kept_sets[exercise.exercise_id]

    target_count = _target_exercise_count(req.time_available_min)
    picked_directly = not split_label_to_muscles(req.target_split_label or "")
    requested = set(db_target_muscles if picked_directly else _coverage_targets(db_target_muscles))
    preferred = {eid.strip().lower() for eid in req.preferred_exercise_ids}
    preferred_ids = {str(c["id"]) for c in ranked_candidates if _identity_keys(c) & preferred}

    def muscle(candidate: dict) -> str:
        return str(candidate.get("primary_muscle") or "").strip()

    def trained(exercise: LLMExercisePlan) -> str:
        return (exercise.primary_muscles or [""])[0].strip()

    def name(candidate: dict) -> str:
        return catalog_display_name(candidate, str(candidate["id"]))

    def is_missing(candidate: dict) -> bool:
        return muscle(candidate) in requested and not counts[muscle(candidate)]

    def is_open(candidate: dict) -> bool:
        missing = is_missing(candidate)
        if not missing and (len(completed.exercises) >= target_count or not repeats_open):
            return False
        # Sore muscles get no optional work; a missing group may get light work at level 1.
        secondary = str(candidate.get("secondary_muscle") or "").split(",")
        if (muscle(candidate) not in db_target_muscles
                or doms_db.get(muscle(candidate), 0) > (1 if missing else 0)
                or any(doms_db.get(part.strip(), 0) >= 3 for part in secondary)):
            return False
        # The model may have told the user that this one was left out. The server's own notes do not keep it out: a
        # time trim can be undone, a replacement was put in, and either may be about an exercise with a longer name.
        return not any(name(candidate) in w for w in completed.warnings if w not in server_notes)

    def is_trimmed(candidate: dict) -> bool:
        """The user was told that this one was left out for time, and did not ask for it."""
        return (str(candidate["id"]) not in preferred_ids
                and _LEFT_OUT_FOR_TIME.format(name(candidate)) in completed.warnings)

    def is_stand_in(exercise: LLMExercisePlan) -> bool:
        """The validator put it in for an invalid pick, although it trains none of the requested muscles."""
        return (trained(exercise) not in db_target_muscles
                and guard_replacement_warning(exercise.exercise_name) in completed.warnings)

    def plan(candidate: dict) -> LLMExercisePlan:
        return LLMExercisePlan(
            exercise_id=str(candidate["id"]),
            exercise_name=name(candidate),
            movement_pattern=candidate.get("movement_pattern"),
            movement_type=candidate.get("movement_type"),
            primary_muscles=[muscle(candidate)],
            equipment_type=candidate.get("equipment_req"),
            target_reps=10,  # reps, rest and weight are set by the deterministic prescription
            sets=_COMPLETION_SETS,
            rest_time_sec=90,
            exercise_rationale="운동 수와 목표 부위를 채우도록, 서버가 걸러낸 안전한 후보에서 추가한 운동입니다.",
        )

    def within_limits(routine: List[LLMExercisePlan]) -> bool:
        planned = prescribe(completed.model_copy(update={"exercises": routine}), fill_time=False).exercises
        return (estimate_routine_time_min(planned) <= req.time_available_min
                and sum(e.sets for e in planned) <= max_total_sets)

    def placed(candidate: dict, index: int) -> Optional[List[LLMExercisePlan]]:
        """The routine with the candidate at `index` (past the end: added), inside both limits, or None."""
        routine = [exercise.model_copy() for exercise in completed.exercises]
        others = routine[:index] + routine[index + 1:]
        routine[index:index + 1] = [plan(candidate)]
        while not within_limits(routine):
            donor = max(reversed(others), key=lambda e: e.sets, default=None)
            if donor is None or donor.sets <= _KEPT_SETS or (is_strength and repeats_open):
                return None
            donor.sets -= 1
        return routine

    def has_unused_room() -> bool:
        """Give the planned lifts every set the time fill would, and tell whether that still leaves room."""
        filled = prescribe(completed).exercises
        if (len(filled) < len(completed.exercises)
                or sum(e.sets for e in filled) + _COMPLETION_SETS > max_total_sets
                or estimate_routine_time_min(filled) >= int(req.time_available_min * _FILL_TARGET)):
            return False
        for exercise, full in zip(completed.exercises, filled):
            exercise.sets = full.sets
        return True

    def attempts() -> Iterator[Tuple[dict, int]]:
        """Candidates with a position, best first: add a missing muscle, swap one in, then add anything else."""
        exercises = completed.exercises
        # Least-used muscle first, main split muscles before minor ones, preferred ones, then pool rank.
        options = sorted((c for c in spare if is_open(c)), key=lambda c: (
            counts[muscle(c)], muscle(c) not in requested, str(c["id"]) not in preferred_ids))
        missing = [c for c in options if is_missing(c)]
        has_room = len(exercises) < target_count
        if has_room:
            yield from ((c, len(exercises)) for c in missing)
        # Swap out a stand-in for another muscle first, then from the most repeated muscle, accessory work before
        # compound lifts, the last one first.
        replaceable = sorted(
            (i for i, e in enumerate(exercises)
             if (counts[trained(e)] > 1 or is_stand_in(e)) and e.exercise_id not in preferred_ids),
            key=lambda i: (
                is_stand_in(exercises[i]), counts[trained(exercises[i])],
                (exercises[i].movement_type or "").upper() != "COMPOUND", i),
            reverse=True,
        )
        yield from ((c, i) for c in missing for i in replaceable)
        if has_room:
            # What the user was told is left out for time comes back only when nothing else fits.
            yield from ((c, len(exercises)) for c in sorted(options, key=is_trimmed) if not is_missing(c))

    safe = [c for c in ranked_candidates if _candidate_is_safe(c, req.equipment, req.pain_areas)]
    spare = [c for c in unique_movements(safe) if str(c["id"]) not in kept_sets]
    server_notes = {
        note for c in safe for note in (_LEFT_OUT_FOR_TIME.format(name(c)), guard_replacement_warning(name(c)))}
    former_sets: Dict[str, int] = {}
    changes = 0
    # The few sets a strength session allows belong to the main lifts. A repeat only gets what they cannot use, for
    # example when pain and equipment leave one muscle whose lifts are all at their highest set count.
    is_strength = _goal_key(goal) == "strength"
    repeats_open = not is_strength
    while True:
        counts = Counter(trained(e) for e in completed.exercises)
        found = next(((c, i, routine) for c, i in attempts() if (routine := placed(c, i))), None)
        if found is None:
            if repeats_open or not has_unused_room():
                break
            repeats_open = True
            continue
        repeats_open = not is_strength
        candidate, index, routine = found
        spare.remove(candidate)
        if index < len(completed.exercises) and doms_db.get(muscle(candidate), 0) <= 0:
            former_sets[str(candidate["id"])] = completed.exercises[index].sets
        # A repair note about an exercise that just lost its place now describes the new one.
        outdated = {guard_replacement_warning(n) for n in (
            {e.exercise_name for e in completed.exercises} - {e.exercise_name for e in routine})}
        completed.exercises = routine
        completed.warnings = [
            guard_replacement_warning(name(candidate)) if w in outdated else w
            for w in completed.warnings if w != _LEFT_OUT_FOR_TIME.format(name(candidate))
        ]
        changes += 1
    if not changes:
        return validated
    routine_ids = {exercise.exercise_id for exercise in completed.exercises}
    for exercise in completed.exercises:
        # A swapped-in exercise gets the sets of the one it replaced, as far as they fit.
        while exercise.sets < former_sets.get(exercise.exercise_id, 0):
            exercise.sets += 1
            if not within_limits(completed.exercises):
                exercise.sets -= 1
                break
        # Swapping to an exercise that is now in the routine would repeat it.
        exercise.substitution_candidates = [
            s for s in exercise.substitution_candidates if s.exercise_id not in routine_ids
        ]
    logger.info("[Completion] added or swapped in %d exercise(s)", changes)
    return completed


_KOREAN_NUMBERS = {
    "한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
}
_NUMBER = rf"(?:(?<![\d.~-])\d+|(?<![가-힣])(?:{'|'.join(_KOREAN_NUMBERS)}))"
# Words that make a number cover only part of the routine: "가슴 운동 2개", "3개의 복합 운동".
_PART = "가슴|등|어깨|이두|삼두|팔|전완|복부|복근|코어|상체|하체|허벅지|둔근|엉덩이|종아리|승모근|복합|고립|보조"
# "운동 3개", "운동 수는 총 세 개", "3종목", "3개의 운동", "총 3개로 구성"; not "운동 3개월" or "운동 1개당".
# "3개의 밀기 운동" also counts exercises, but the word in between may again mean only a part of them.
_EXERCISE_COUNT = re.compile(
    rf"(?:(?P<part>{_PART})\s*)?(?:운동|동작|종목)(?:\s*(?:개수|갯수|수|종류|구성))?(?:은|는|이|가|을|를)?\s*"
    rf"(?:(?:총|모두)\s*)?(?P<after>{_NUMBER})\s*(?:개|가지|종)(?!월|당|씩|\s*세트)"
    rf"|(?P<before>{_NUMBER})\s*(?:종목|(?:개|가지|종)(?!월|\s*(?:세트|부위|근육))(?:로?\s*구성|의?\s*"
    rf"(?:(?:핵심|주요|기본|안전한)\s*|(?P<kind>(?:{_PART})\s*|[가-힣]+(?<![을를은는에로서])\s+))?(?:운동|동작|종목)))(?!당)"
)


def _refresh_summary(final: LLMRoutineOutput, model_output: LLMRoutineOutput) -> None:
    """Correct what the model wrote about its own exercise list once the server has changed that list."""
    model_ids = {exercise.exercise_id for exercise in model_output.exercises}
    final_ids = {exercise.exercise_id for exercise in final.exercises}
    if model_ids == final_ids and len(model_output.exercises) == len(final_ids):
        return
    planned, total = len(model_output.exercises), len(final.exercises)
    removed = {e.exercise_name.strip() for e in model_output.exercises if e.exercise_id not in final_ids}
    removed -= {"", *(e.exercise_name for e in final.exercises)}
    # "삼두는 다음 세션으로 미뤘습니다" about a muscle that only the server's exercises train.
    new_muscles = {m for e in final.exercises if e.exercise_id not in model_ids for m in e.primary_muscles}
    new_muscles -= {m for e in final.exercises if e.exercise_id in model_ids for m in e.primary_muscles}
    labels = sorted({_MUSCLE_LABELS[m].split()[-1] for m in new_muscles if m in _MUSCLE_LABELS})
    # "등" and "목" alone are too short to be sure that the muscle is meant.
    subjects = "|".join(label + r"\s*(?:운동|부위|근육)" + ("?" if len(label) > 1 else "") for label in labels)
    left_out = re.compile(
        rf"(?<![가-힣])(?:{subjects})(?:은|는|을|를|이|가|도)\s(?:(?![을를]\s)[^.!?]){{0,20}}?(?:제외|생략|빼|뺐|미뤘|미뤄|넣지)"
    ) if labels else None

    def sentences(text: str) -> List[str]:
        return re.split(r"(?<=[.!?])\s+", text)

    def denies_new_muscle(text: str) -> bool:
        return left_out is not None and left_out.search(text) is not None

    def claimed(match: re.Match) -> int:
        number = match["after"] or match["before"]
        return _KOREAN_NUMBERS.get(number) or int(number)

    def is_stale(text: str) -> bool:
        return denies_new_muscle(text) or any(name in text for name in removed) or any(
            m["part"] or m["kind"] or claimed(m) != total for m in _EXERCISE_COUNT.finditer(text))

    def recount(match: re.Match) -> str:
        """Only a number that matches the model's whole list can be corrected in place."""
        if match["part"] or match["kind"] or claimed(match) != planned:
            return match[0]
        start, end = match.span("after" if match["after"] else "before")
        return match.string[match.start():start] + str(total) + match.string[end:match.end()]

    title = _EXERCISE_COUNT.sub(recount, final.summary_title)
    final.summary_title = _SUMMARY_FALLBACK if is_stale(title) else title
    correct = f"최종 루틴은 운동 {total}개로 구성했습니다."
    final.rationale_summary = list(dict.fromkeys(
        " ".join(dict.fromkeys(correct if is_stale(s) else s for s in sentences(line)))
        for line in final.rationale_summary
    ))
    # Warnings may carry safety advice: numbers stay as written, and only a model sentence saying that a
    # muscle was left out is dropped once the routine trains it.
    warnings = [
        " ".join(s for s in sentences(w) if not denies_new_muscle(s))
        if w in model_output.warnings and denies_new_muscle(w) else w
        for w in final.warnings
    ]
    final.warnings = [warning for warning in warnings if warning]


def _raise_planned_sets(
    planned: LLMRoutineOutput,
    filled: LLMRoutineOutput,
    time_available_min: int,
    max_total_sets: int,
) -> None:
    """Raise planned sets toward the time-filled ones, one per exercise per round, within both budgets.

    The time fill can overshoot the set cap, and the cap then takes sets from other exercises. Starting
    from the plan keeps every planned set and still uses the room that is left.
    """
    wanted = {exercise.exercise_id: exercise.sets for exercise in filled.exercises}
    raised = True
    while raised:
        raised = False
        for exercise in planned.exercises:
            if sum(e.sets for e in planned.exercises) >= max_total_sets:
                return
            if exercise.sets >= wanted.get(exercise.exercise_id, 0):
                continue
            exercise.sets += 1
            if estimate_routine_time_min(planned.exercises) > time_available_min:
                exercise.sets -= 1
            else:
                raised = True


def _deterministic_or_fallback(
    validated: LLMRoutineOutput,
    req: RoutineRequest,
    ranked_candidates: List[dict],
    max_total_sets: int,
    doms_db: Dict[str, int],
    goal: str,
    db_target_muscles: List[str],
    recent_sets: Optional[List[RecentSetRecord]],
    profile: Optional[UserProfileContext],
    output_label: str,
    draft_label: str,
    model_output: LLMRoutineOutput,
    extra_candidates: Sequence[dict] = (),
    on_time_budget_exceeded: Optional[Callable[[], None]] = None,
) -> RoutineDraftResponse:
    def prescribe(draft: LLMRoutineOutput, fill_time: bool = True) -> LLMRoutineOutput:
        return apply_deterministic_targets(
            draft,
            goal=goal,
            recent_sets=recent_sets,
            profile=profile,
            readiness_level=req.readiness_level,
            target_split_label=req.target_split_label,
            target_muscles=db_target_muscles,
            doms_db=doms_db,
            time_available_min=req.time_available_min if fill_time else None,
            max_total_sets=max_total_sets if fill_time else None,
        )

    draft = _complete_draft(
        validated, req, [*ranked_candidates, *extra_candidates], max_total_sets, doms_db, goal, db_target_muscles,
        prescribe,
    )
    deterministic = prescribe(draft)
    # Filling the time can also push a routine over the set cap, which then takes a whole exercise out again.
    if draft is not validated or len(deterministic.exercises) < len(draft.exercises):
        planned = prescribe(draft, fill_time=False)
        _raise_planned_sets(planned, deterministic, req.time_available_min, max_total_sets)
        deterministic = planned
    _debug_print_llm_output(output_label, deterministic)
    if estimate_routine_time_min(deterministic.exercises) > req.time_available_min:
        logger.warning("[AI post-deterministic] routine exceeds time budget -> trying trim")
        if not trim_routine_to_time_budget(deterministic, req.time_available_min):
            logger.warning("[AI post-deterministic] trim failed -> fallback")
            if on_time_budget_exceeded is not None:
                on_time_budget_exceeded()
            return _fallback(
                req,
                ranked_candidates,
                max_total_sets,
                doms_db,
                goal,
                "schemaError",
                recent_sets,
                profile,
            )
        # The trim takes out whole exercises, so it can free more time than it had to.
        _raise_planned_sets(deterministic, prescribe(deterministic), req.time_available_min, max_total_sets)
    _refresh_summary(deterministic, model_output)
    return _finalize_success(deterministic, draft_label)


# The longest rest the server prescribes itself.
_MAX_REST_SEC = max(params["rest_sec"] for params in GOAL_PARAMS.values())
# Must not contain llm_parser.GUARD_REPLACEMENT_WARNING_MARKER: telemetry would count it as a repair.
_DRAFT_DISCARDED = (
    "AI가 고른 운동 중에 조건에 맞지 않는 운동이 있어, AI 루틴을 쓰지 않고 안전한 후보로 기본 루틴을 새로 만들었습니다."
)


def _with_usable_numbers(output: LLMRoutineOutput) -> LLMRoutineOutput:
    """Replace numbers no routine can use, so that one of them does not discard the whole draft.

    Reps and rest are only hints: the deterministic prescription overwrites them after validation.
    """
    usable = output.model_copy(deep=True)
    for exercise in usable.exercises:
        exercise.target_reps = max(1, exercise.target_reps)
        exercise.rest_time_sec = min(max(0, exercise.rest_time_sec), _MAX_REST_SEC)
        if exercise.target_rir is not None and not 0 <= exercise.target_rir <= 5:
            exercise.target_rir = 2
        if not 1 <= exercise.sets <= 100:
            exercise.sets = _COMPLETION_SETS
    return usable


def _validate_or_fallback(
    output: LLMRoutineOutput,
    req: RoutineRequest,
    ranked_candidates: List[dict],
    max_total_sets: int,
    doms_db: Dict[str, int],
    goal: str,
    db_target_muscles: List[str],
    recent_sets: Optional[List[RecentSetRecord]],
    profile: Optional[UserProfileContext],
    normalized: bool = False,
    extra_candidates: Sequence[dict] = (),
    on_validation_failed: Optional[Callable[[], None]] = None,
    on_time_budget_exceeded: Optional[Callable[[], None]] = None,
) -> RoutineDraftResponse:
    from .llm_parser import validate_and_repair_routine_output

    # The validator alone decides between repair and fallback. It audits and logs guard violations itself, and it may
    # give an invalid pick an exercise planned for later and settle the repeat when that one comes.
    validated, repair_reason = validate_and_repair_routine_output(
        _with_usable_numbers(output),
        ranked_candidates,
        req.equipment,
        req.pain_areas,
        doms_db=doms_db,
        max_total_sets=max_total_sets,
        time_available_min=req.time_available_min,
        target_muscles=db_target_muscles,
        readiness_level=req.readiness_level,
    )
    # The pool holds only safe candidates, so every id from outside it was rejected.
    rejected_ids = {e.exercise_id for e in output.exercises} - {str(c["id"]) for c in ranked_candidates}
    if validated is None:
        if on_validation_failed is not None:
            on_validation_failed()
        # The whole draft goes, valid picks included, and the routine is built from the pool alone. The pool is still
        # safe: blame the draft, not the candidates. The fallback answers failed/emptyCandidate when none of them fits.
        logger.warning("[AI post-validation] output unrecoverable (reason=%s) -> fallback", repair_reason)
        fallback = _fallback(
            req, ranked_candidates, max_total_sets, doms_db, goal, "schemaError", recent_sets, profile)
        if rejected_ids and fallback.is_fallback:
            fallback.warnings = [_DRAFT_DISCARDED, *fallback.warnings]
        return fallback
    # An id the guard rejected must not come back as the server's own addition.
    rejected_keys = {eid.strip().lower() for eid in rejected_ids}
    extra_candidates = [c for c in extra_candidates if not _identity_keys(c) & rejected_keys]
    return _deterministic_or_fallback(
        validated,
        req,
        ranked_candidates,
        max_total_sets,
        doms_db,
        goal,
        db_target_muscles,
        recent_sets,
        profile,
        "NORMALIZED DETERMINISTIC OUTPUT" if normalized else "DETERMINISTIC OUTPUT",
        "FINAL NORMALIZED DRAFT RESPONSE" if normalized else "FINAL DRAFT RESPONSE",
        output,
        extra_candidates=extra_candidates,
        on_time_budget_exceeded=on_time_budget_exceeded,
    )


def _merge_profile_pain_areas(req: RoutineRequest, profile: Optional[UserProfileContext]) -> RoutineRequest:
    """Long-term injuries saved on the profile are hard filters too, not just prompt text."""
    if not profile or not profile.pain_areas:
        return req
    seen = {p.body_part.strip().lower() for p in req.pain_areas}
    extra = [p for p in profile.pain_areas if p.body_part and p.body_part.strip().lower() not in seen]
    if not extra:
        return req
    logger.info("[매핑] profile pain area count=%d", len(extra))
    return req.model_copy(update={"pain_areas": [*req.pain_areas, *extra]})


def _identified_candidates(candidates: List[dict], req: RoutineRequest) -> List[dict]:
    """Retain a catalog id only when none of its rows conflict with the user's restrictions."""
    first: dict[str, dict] = {}
    blocked: set[str] = set()
    for candidate in candidates:
        raw_id = candidate.get("id")
        cid = "" if raw_id is None else str(raw_id).strip()
        if not cid:
            continue
        # Unnamed rows still contribute safety metadata for every alias of the ID.
        if any(str(candidate.get(k) or "").strip() for k in ("name_kr", "name_en")):
            first.setdefault(cid, candidate)
        if not _candidate_is_safe(candidate, req.equipment, req.pain_areas):
            blocked.add(cid)
    return [row for cid, row in first.items() if cid not in blocked]


def generate_smart_routine(
    req: RoutineRequest,
    db: Session,
    profile: Optional[UserProfileContext] = None,
    recent_sets: Optional[List[RecentSetRecord]] = None,
) -> RoutineDraftResponse:
    req = _merge_profile_pain_areas(req, profile)
    # The prompt keeps the user's own wording; filters, repair and fallback also get enforceable names.
    prompt_pain_areas = req.pain_areas
    restrictions = routine_restrictions(req.pain_areas, req.doms_data, req.user_note or "")
    req = req.model_copy(update={"pain_areas": expand_korean_pain_areas(restrictions)})
    split_muscles = split_label_to_muscles(req.target_split_label) if req.target_split_label else []
    if split_muscles:
        db_target_muscles = split_muscles
        logger.info("[매핑] split_label=%s -> %s", req.target_split_label, db_target_muscles)
    elif req.target_muscles:
        # "custom" (FE muscle picker) and other unmapped labels carry the real targets in target_muscles.
        _, db_target_muscles = get_mapped_targets(req.target_muscles)
        logger.info("[매핑] target count=%d", len(db_target_muscles))
    else:
        db_target_muscles = []
        logger.info("[매핑] 타겟 근육 없음 -> 빈 후보 리스트로 진행")

    doms_db = req.doms_data
    goal = req.goal or (profile.goal_type if profile else "hypertrophy")
    pain_areas = req.pain_areas
    logger.info("[매핑] doms count=%d", len(doms_db))

    candidates = _identified_candidates(
        get_candidate_exercises(db, db_target_muscles, req.equipment, pain_areas), req
    )
    candidate_pool_size = get_candidate_pool_size()
    from .feedback_aggregation import get_feedback_aware_ranking_enabled

    feedback_enabled = get_feedback_aware_ranking_enabled()
    feedback_query_latency_ms: Optional[int] = None
    feedback_query_failed = False
    feedback_query_error_category: Optional[str] = None
    feedback_started = time.perf_counter()
    feedback_adjustments, feedback_query_failed, feedback_query_error_category = _get_feedback_adjustments_with_status(
        db,
        req.user_id,
        candidates,
    )
    if feedback_enabled:
        feedback_query_latency_ms = round((time.perf_counter() - feedback_started) * 1000)

    def rank(top_n: int) -> List[dict]:
        return score_candidate_exercises(
            candidates,
            db_target_muscles,
            doms_db=doms_db,
            blocked_equipment=req.equipment,
            pain_areas=pain_areas,
            recent_sets=recent_sets,
            preferred_exercise_ids=req.preferred_exercise_ids,
            unpreferred_exercise_ids=req.unpreferred_exercise_ids,
            top_n=top_n,
            feedback_adjustments=feedback_adjustments,
        )

    ranked_candidates = rank(candidate_pool_size)
    feedback_stats = _compute_feedback_stats(ranked_candidates, feedback_adjustments)
    feedback_adjusted_candidate_count = feedback_stats["adjusted"]
    feedback_positive_count = feedback_stats["positive"]
    feedback_negative_count = feedback_stats["negative"]
    feedback_abs_adjustment_avg = feedback_stats["abs_avg"]
    max_total_sets = _calculate_max_total_sets(req.time_available_min, goal)
    target_exercise_count = _target_exercise_count(req.time_available_min)
    candidate_payload = format_candidates_for_prompt(ranked_candidates)
    label_map = {
        1: "약간 근육통 (볼륨 20% 감소)",
        2: "매우 근육통 (가벼운 자극 1~2세트만)",
        3: "통증/부상 우려 (해당 부위 운동 금지)",
    }
    doms_instructions = (
        "\n".join(f"- {part}: {label_map.get(level, '')}" for part, level in doms_db.items())
        if doms_db
        else "현재 근육통 없음. 정상 볼륨으로 진행."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", build_system_prompt(profile, recent_sets)),
        ("human", "User note: {user_note}\nUse only the request context and ranked candidates above."),
    ])
    invoke_kwargs = {
        "goal": goal,
        "max_sets": max_total_sets,
        "doms_instructions": doms_instructions,
        "candidate_exercises": candidate_payload,
        "user_note": req.user_note or "없음",
        "time_available_min": req.time_available_min,
        "target_exercise_count": target_exercise_count,
        "readiness_level": req.readiness_level or "normal",
        "unavailable_equipment": ", ".join(req.equipment) if req.equipment else "none",
        "target_split_label": req.target_split_label or "none",
        "target_muscles": ", ".join(db_target_muscles) if db_target_muscles else "none",
        "current_pain_areas": _format_request_pain_areas(prompt_pain_areas),
        "candidate_count": len(ranked_candidates),
    }
    _debug_print_prompt(prompt, invoke_kwargs)
    prompt_char_count = _rendered_prompt_char_count(prompt, invoke_kwargs)
    prompt_approx_tokens = (prompt_char_count + 3) // 4 if prompt_char_count else 0
    local_llm_num_predict = _safe_positive_int_env("LOCAL_LLM_NUM_PREDICT")
    local_llm_num_ctx = _safe_positive_int_env("LOCAL_LLM_NUM_CTX")

    # The prompt pool only guarantees room for major muscles. Keep the candidates for every other muscle the user
    # picked directly, best first: the best one may be too long or also load a sore muscle. Only the completion may
    # use them, because repair does not know about the note.
    extra_candidates: List[dict] = []
    unpooled = set() if split_muscles else (
        set(db_target_muscles) - {str(c.get("primary_muscle") or "").strip() for c in ranked_candidates})
    if ranked_candidates and unpooled:
        extra_candidates = [
            c for c in rank(len(candidates)) if str(c.get("primary_muscle") or "").strip() in unpooled]
    # The ranker keeps one spelling of a movement, so a preference may name a row that is no longer listed.
    preferred = {eid.strip().lower() for eid in req.preferred_exercise_ids}
    preferred_moves = {movement_key(c) for c in candidates if _identity_keys(c) & preferred}
    req = req.model_copy(update={"preferred_exercise_ids": [
        *req.preferred_exercise_ids,
        *(str(c["id"]) for c in [*ranked_candidates, *extra_candidates] if movement_key(c) in preferred_moves),
    ]})

    reason: StatusReasonCode = "networkError"
    generation_temp = resolve_generation_temperature(req.readiness_level)
    generation_latency_ms: Optional[int] = None
    schema_repair_latency_ms: Optional[int] = None
    llm_error_type: Optional[str] = None
    schema_repair_attempted = False
    schema_repair_succeeded = False
    parse_failure_subtype: Optional[str] = None
    schema_validation_error_category: Optional[str] = None
    schema_validation_field_names: list[str] = []
    repair_failure_reason: Optional[str] = None
    raw_output_recovery_attempted = False
    raw_output_recovery_succeeded = False
    raw_output_recovery_source: Optional[str] = None
    raw_output_recovery_failed_reason: Optional[str] = None
    json_decode_error_category: Optional[str] = None
    json_decode_recovery_attempted = False
    json_decode_recovery_succeeded = False
    json_decode_recovery_strategy: Optional[str] = None
    local_raw_json_invoke_enabled = _local_raw_json_invoke_flag_enabled()
    local_raw_json_invoke_used = False
    local_raw_json_invoke_succeeded = False
    local_raw_json_invoke_failed_reason: Optional[str] = None
    structured_output_bypassed = False
    raw_invoke_response_class: Optional[str] = None
    raw_invoke_content_present = False
    raw_invoke_content_type: Optional[str] = None
    raw_invoke_content_length_bucket: Optional[str] = None
    raw_invoke_content_stripped_empty = False
    raw_invoke_has_response_metadata = False
    raw_invoke_finish_reason: Optional[str] = None
    raw_invoke_done_reason: Optional[str] = None
    raw_invoke_error_category: Optional[str] = None
    raw_invoke_usage_present = False
    validation_failed = False
    time_budget_exceeded = False

    def _mark_validation_failed() -> None:
        nonlocal validation_failed
        validation_failed = True

    def _mark_time_budget_exceeded() -> None:
        nonlocal time_budget_exceeded
        time_budget_exceeded = True

    def _observe(response: RoutineDraftResponse) -> RoutineDraftResponse:
        fallback_used = response.is_fallback or response.generation_status == "fallback"
        fallback_reason = classify_fallback_reason(
            fallback_used=fallback_used,
            llm_error_type=llm_error_type,
            schema_repair_attempted=schema_repair_attempted,
            schema_repair_succeeded=schema_repair_succeeded,
            validation_failed=validation_failed,
            time_budget_exceeded=time_budget_exceeded,
        )
        served_ids = {block.exercise_id for block in response.routine_blocks}
        return observe_routine_quality(
            response=response,
            req=req,
            # An extra candidate counts only when it was served; the critic must not take it for an unknown id.
            ranked_candidates=[*ranked_candidates, *(c for c in extra_candidates if str(c["id"]) in served_ids)],
            db_target_muscles=db_target_muscles,
            recent_sets=recent_sets,
            max_total_sets=max_total_sets,
            candidate_pool_size=candidate_pool_size,
            candidate_payload=candidate_payload,
            prompt_char_count=prompt_char_count,
            prompt_approx_tokens=prompt_approx_tokens,
            generation_temperature=generation_temp,
            local_llm_num_predict=local_llm_num_predict,
            local_llm_num_ctx=local_llm_num_ctx,
            generation_latency_ms=generation_latency_ms,
            schema_repair_latency_ms=schema_repair_latency_ms,
            fallback_reason=fallback_reason,
            llm_error_type=llm_error_type,
            schema_repair_attempted=schema_repair_attempted,
            schema_repair_succeeded=schema_repair_succeeded,
            parse_failure_subtype=parse_failure_subtype,
            schema_validation_error_category=schema_validation_error_category,
            schema_validation_field_names=schema_validation_field_names,
            repair_failure_reason=repair_failure_reason,
            raw_output_recovery_attempted=raw_output_recovery_attempted,
            raw_output_recovery_succeeded=raw_output_recovery_succeeded,
            raw_output_recovery_source=raw_output_recovery_source,
            raw_output_recovery_failed_reason=raw_output_recovery_failed_reason,
            json_decode_error_category=json_decode_error_category,
            json_decode_recovery_attempted=json_decode_recovery_attempted,
            json_decode_recovery_succeeded=json_decode_recovery_succeeded,
            json_decode_recovery_strategy=json_decode_recovery_strategy,
            local_raw_json_invoke_enabled=local_raw_json_invoke_enabled,
            local_raw_json_invoke_used=local_raw_json_invoke_used,
            local_raw_json_invoke_succeeded=local_raw_json_invoke_succeeded,
            local_raw_json_invoke_failed_reason=local_raw_json_invoke_failed_reason,
            structured_output_bypassed=structured_output_bypassed,
            raw_invoke_response_class=raw_invoke_response_class,
            raw_invoke_content_present=raw_invoke_content_present,
            raw_invoke_content_type=raw_invoke_content_type,
            raw_invoke_content_length_bucket=raw_invoke_content_length_bucket,
            raw_invoke_content_stripped_empty=raw_invoke_content_stripped_empty,
            raw_invoke_has_response_metadata=raw_invoke_has_response_metadata,
            raw_invoke_finish_reason=raw_invoke_finish_reason,
            raw_invoke_done_reason=raw_invoke_done_reason,
            raw_invoke_error_category=raw_invoke_error_category,
            raw_invoke_usage_present=raw_invoke_usage_present,
            feedback_enabled=feedback_enabled,
            feedback_adjusted_candidate_count=feedback_adjusted_candidate_count,
            feedback_positive_count=feedback_positive_count,
            feedback_negative_count=feedback_negative_count,
            feedback_abs_adjustment_avg=feedback_abs_adjustment_avg,
            feedback_query_latency_ms=feedback_query_latency_ms,
            feedback_query_failed=feedback_query_failed,
            feedback_query_error_category=feedback_query_error_category,
        )

    if not ranked_candidates:
        # Nothing the LLM may pick from: answer failed/emptyCandidate without an LLM round trip.
        logger.info("[Pipeline] no safe candidates -> emptyCandidate without LLM call")
        return _observe(_fallback(
            req, ranked_candidates, max_total_sets, doms_db, goal, "emptyCandidate", recent_sets, profile,
        ))

    try:
        llm = get_llm("routine", temperature=generation_temp)
        use_local_raw_json_invoke = _should_use_local_raw_json_invoke()
        generation_started = time.perf_counter()
        try:
            if use_local_raw_json_invoke:
                local_raw_json_invoke_used = True
                structured_output_bypassed = True
                try:
                    raw_resp = (prompt | llm).invoke(invoke_kwargs)
                    raw_text, raw_shape = _extract_llm_message_content_with_shape(raw_resp)
                    raw_invoke_response_class = raw_shape["raw_invoke_response_class"]
                    raw_invoke_content_present = raw_shape["raw_invoke_content_present"]
                    raw_invoke_content_type = raw_shape["raw_invoke_content_type"]
                    raw_invoke_content_length_bucket = raw_shape["raw_invoke_content_length_bucket"]
                    raw_invoke_content_stripped_empty = raw_shape["raw_invoke_content_stripped_empty"]
                    raw_invoke_has_response_metadata = raw_shape["raw_invoke_has_response_metadata"]
                    raw_invoke_finish_reason = raw_shape["raw_invoke_finish_reason"]
                    raw_invoke_done_reason = raw_shape["raw_invoke_done_reason"]
                    raw_invoke_error_category = raw_shape["raw_invoke_error_category"]
                    raw_invoke_usage_present = raw_shape["raw_invoke_usage_present"]
                    response = normalize_llm_response(raw_text)
                    local_raw_json_invoke_succeeded = True
                except SchemaRepairError as raw_e:
                    local_raw_json_invoke_failed_reason = raw_e.repair_failure_reason or raw_e.parse_failure_subtype
                    parse_failure_subtype = raw_e.parse_failure_subtype or parse_failure_subtype
                    schema_validation_error_category = (
                        raw_e.schema_validation_error_category or schema_validation_error_category
                    )
                    schema_validation_field_names = (
                        raw_e.schema_validation_field_names or schema_validation_field_names
                    )
                    repair_failure_reason = raw_e.repair_failure_reason
                    json_decode_error_category = raw_e.json_decode_error_category or json_decode_error_category
                    json_decode_recovery_attempted = (
                        raw_e.json_decode_recovery_attempted or json_decode_recovery_attempted
                    )
                    json_decode_recovery_succeeded = (
                        raw_e.json_decode_recovery_succeeded or json_decode_recovery_succeeded
                    )
                    json_decode_recovery_strategy = raw_e.json_decode_recovery_strategy or json_decode_recovery_strategy
                    raise OutputParserException("local raw JSON invoke failed") from raw_e
            else:
                response = (prompt | llm.with_structured_output(LLMRoutineOutput)).invoke(invoke_kwargs)
        finally:
            generation_latency_ms = round((time.perf_counter() - generation_started) * 1000)
        _debug_print_llm_output("LLM STRUCTURED OUTPUT", response)
        draft = _validate_or_fallback(
            response,
            req,
            ranked_candidates,
            max_total_sets,
            doms_db,
            goal,
            db_target_muscles,
            recent_sets,
            profile,
            extra_candidates=extra_candidates,
            on_validation_failed=_mark_validation_failed,
            on_time_budget_exceeded=_mark_time_budget_exceeded,
        )
        return _observe(draft)
    except (asyncio.TimeoutError, httpx.TimeoutException) as e:
        llm_error_type = classify_llm_error(e)
        reason = map_llm_error(e)
        logger.warning("[AI 실패 - TIMEOUT] %s -> fallback 루틴으로 전환", sanitize_exception_for_log(e))
    except (OutputParserException, ValidationError) as e:
        llm_error_type = classify_llm_error(e)
        schema_repair_attempted = True
        if isinstance(e, ValidationError):
            schema_validation_error_category, schema_validation_field_names = classify_validation_error(e)
            parse_failure_subtype = "pydantic_validation_error"
        elif parse_failure_subtype is None:
            original_raw_text, _original_source = extract_raw_llm_output_from_exception(e)
            parse_failure_subtype = parse_json_candidate(original_raw_text or "").subtype
        logger.warning("[AI - SCHEMA 오류] 정제 어댑터로 복구 시도... (%s)", type(e).__name__)
        try:
            repair_llm = get_llm("routine", temperature=0)
            raw_output_recovery_attempted = True
            raw_text, raw_output_recovery_source = extract_raw_llm_output_from_exception(e)
            if raw_text:
                raw_output_recovery_succeeded = True
            else:
                raw_output_recovery_failed_reason = "no_raw_content"
                logger.warning("[정제 어댑터] raw 텍스트 없음 -> LLM 비구조화 재호출")
                raw_resp = (prompt | repair_llm).invoke(invoke_kwargs)
                raw_text = raw_resp.content if hasattr(raw_resp, "content") else str(raw_resp)
                if raw_text and raw_text.strip():
                    raw_output_recovery_succeeded = True
                    raw_output_recovery_source = "raw_retry"
                    raw_output_recovery_failed_reason = None
                else:
                    raw_output_recovery_source = "none"
                    raw_output_recovery_failed_reason = "no_raw_content"
                raw_summary = summarize_text_for_log(raw_text)
                logger.info(
                    "[정제 어댑터] raw LLM output 수신 %s",
                    {
                        "redacted": True,
                        "llm_output_char_count": raw_summary["char_count"],
                        "llm_output_approx_tokens": raw_summary["approx_tokens"],
                    },
                )
            raw_output_recovery_source = raw_output_recovery_source or "none"
            repair_started = time.perf_counter()
            try:
                pre_parse_result = parse_json_candidate(raw_text or "")
                json_decode_error_category = pre_parse_result.json_decode_error_category
                json_decode_recovery_attempted = pre_parse_result.json_decode_recovery_attempted
                json_decode_recovery_succeeded = pre_parse_result.json_decode_recovery_succeeded
                json_decode_recovery_strategy = pre_parse_result.json_decode_recovery_strategy
                normalized = normalize_llm_response(raw_text, llm=repair_llm)
            finally:
                schema_repair_latency_ms = round((time.perf_counter() - repair_started) * 1000)
            _debug_print_llm_output("NORMALIZED LLM OUTPUT", normalized)
            draft = _validate_or_fallback(
                normalized,
                req,
                ranked_candidates,
                max_total_sets,
                doms_db,
                goal,
                db_target_muscles,
                recent_sets,
                profile,
                normalized=True,
                extra_candidates=extra_candidates,
                on_validation_failed=_mark_validation_failed,
                on_time_budget_exceeded=_mark_time_budget_exceeded,
            )
            if not validation_failed and not draft.is_fallback and draft.generation_status != "fallback":
                schema_repair_succeeded = True
            return _observe(draft)
        except Exception as norm_e:
            reason = map_llm_error(e)
            if isinstance(norm_e, SchemaRepairError):
                parse_failure_subtype = norm_e.parse_failure_subtype or parse_failure_subtype
                schema_validation_error_category = (
                    norm_e.schema_validation_error_category or schema_validation_error_category
                )
                schema_validation_field_names = norm_e.schema_validation_field_names or schema_validation_field_names
                repair_failure_reason = norm_e.repair_failure_reason
                json_decode_error_category = norm_e.json_decode_error_category or json_decode_error_category
                json_decode_recovery_attempted = (
                    norm_e.json_decode_recovery_attempted or json_decode_recovery_attempted
                )
                json_decode_recovery_succeeded = (
                    norm_e.json_decode_recovery_succeeded or json_decode_recovery_succeeded
                )
                json_decode_recovery_strategy = norm_e.json_decode_recovery_strategy or json_decode_recovery_strategy
            else:
                repair_failure_reason = type(norm_e).__name__
            logger.warning("[정제 어댑터] 복구 실패: %s -> fallback 루틴으로 전환", sanitize_exception_for_log(norm_e))
    except Exception as e:
        llm_error_type = classify_llm_error(e)
        reason = map_llm_error(e)
        logger.warning("[AI 실패 - %s] %s -> fallback 루틴으로 전환", reason.upper(), sanitize_exception_for_log(e))

    draft = _fallback(req, ranked_candidates, max_total_sets, doms_db, goal, reason, recent_sets, profile)
    return _observe(draft)
