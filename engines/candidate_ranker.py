"""후보 운동 점수화 및 프롬프트 포맷터."""
import re
import unicodedata
from typing import Dict, List, Optional

from .schemas import PainAreaEntry, RecentSetRecord
from .registry import LARGE_MUSCLE_SLUGS, ACCESSORY_MUSCLE_SLUGS, LOADED_EQUIPMENT_TOKENS
from .muscle_mapping import expand_korean_pain_areas, routine_restrictions


def _normalize_tokens(raw: Optional[str]) -> set[str]:
    if not raw:
        return set()
    return {token.strip().upper() for token in str(raw).split(",") if token.strip()}


def _is_loadable_equipment(raw: Optional[str]) -> bool:
    return bool(_normalize_tokens(raw) & LOADED_EQUIPMENT_TOKENS)


def _is_bodyweight_only(raw: Optional[str]) -> bool:
    tokens = _normalize_tokens(raw)
    return bool(tokens) and tokens <= {"BODYWEIGHT"}


# Joint names are pain inputs only. Exercise and target names stay in the spreadsheet vocabulary.
_PAIN_GROUPS = {
    "shoulder": {"shoulder", "shoulders", "어깨", "front-deltoids", "back-deltoids"},
    "knee": {"knee", "knees", "무릎"},
    "wrist": {"wrist", "wrists", "손목", "forearm"},
    "elbow": {"elbow", "elbows", "팔꿈치", "biceps", "triceps", "forearm"},
    "hip": {"hip", "hips", "고관절", "gluteal", "adductor", "abductors"},
    "lower-back": {"lower-back", "lowerback", "허리"},
    "back": {"back", "등", "upper-back", "lower-back"},
    "ankle": {"ankle", "ankles", "발목", "calves"},
    "neck": {"neck", "목"},
}


def pain_trigger_tokens(pain_areas: List[PainAreaEntry]) -> set[str]:
    tokens = set()
    # Expanding here keeps wording such as "목 통증" or "knee pain" enforced in every layer.
    for area in expand_korean_pain_areas(pain_areas):
        part = area.body_part.strip().lower().replace("_", "-").replace(" ", "-")
        if not part:
            continue
        tokens.add(part)
        for group in _PAIN_GROUPS.values():
            # A specific muscle slug only excludes itself, not its entire anatomical region.
            if part in group and part not in LARGE_MUSCLE_SLUGS | ACCESSORY_MUSCLE_SLUGS:
                tokens.update(group)
    return tokens


def pain_conflicts(candidate: dict, tokens: set[str]) -> set[str]:
    triggers = {re.sub(r"[\s_-]+", "-", part.strip().lower()) for key in ("pain_triggers", "primary_muscle", "secondary_muscle")
                for part in str(candidate.get(key) or "").split(",")}
    return triggers & tokens


_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
# "푸시-업", "풀다운 - 와이드", "T.바", "Farmer's": a mark between two letters is spelling, not a sign or a
# decimal point. Spaces around it do not matter; next to a digit, a bracket or the end it stays.
_WORD_JOINER = re.compile(r"(?<=[^\W\d_])\s*['’.\-]\s*(?=[^\W\d_])")
# Layout only. Anything else ("+", "-", "°", "%", "~") may tell two variants apart, so it stays.
_LAYOUT = re.compile(r"[\s\u200b\ufeff()\[\]{}「」『』【】〈〉《》,;:/_·•‧・\u119e]+")


def _drop_layout(match: re.Match) -> str:
    text = match.string
    before, after = text[match.start() - 1:match.start()], text[match.end():match.end() + 1]
    if before.isdigit() and after.isdigit():  # "1/2" is not "12"
        return "".join(match[0].split()) or " "
    return ""


def _name_key(name: Optional[str]) -> str:
    text = unicodedata.normalize("NFKC", str(name or "")).casefold().translate(_DASHES)
    return _LAYOUT.sub(_drop_layout, _WORD_JOINER.sub("", text))


def movement_key(candidate: dict) -> str:
    return (_name_key(candidate.get("name_kr")) or _name_key(candidate.get("name_en"))
            or "".join(str(candidate["id"]).casefold().split()))


def _with_shown_name(candidate: dict) -> dict:
    """The prompt and the fallback read name_kr directly, so a row without one shows its name_en."""
    if str(candidate.get("name_kr") or "").strip() or not str(candidate.get("name_en") or "").strip():
        return candidate
    return {**candidate, "name_kr": str(candidate["name_en"]).strip()}


def _borrow_korean_names(candidates: List[dict]) -> List[dict]:
    """Name a row without name_kr after the one Korean name its name_en and equipment have elsewhere."""
    def english_identity(candidate: dict) -> tuple:
        return _name_key(candidate.get("name_en")), frozenset(_normalize_tokens(candidate.get("equipment_req")))

    korean: Dict[tuple, Dict[str, str]] = {}
    for candidate in candidates:
        if _name_key(candidate.get("name_kr")) and _name_key(candidate.get("name_en")):
            names = korean.setdefault(english_identity(candidate), {})
            names.setdefault(_name_key(candidate["name_kr"]), candidate["name_kr"])
    named = []
    for candidate in candidates:
        names = {} if _name_key(candidate.get("name_kr")) else korean.get(english_identity(candidate), {})
        named.append({**candidate, "name_kr": next(iter(names.values()))} if len(names) == 1 else candidate)
    return named


def unique_movements(candidates: List[dict]) -> List[dict]:
    # Keep the best ranked row for each user-visible exercise, before limiting pool size.
    seen = set()
    unique = []
    for candidate in candidates:
        key = movement_key(candidate)
        if key not in seen:
            unique.append(_with_shown_name(candidate))
            seen.add(key)
    return unique


def _identity_keys(candidate: dict) -> set[str]:
    return {str(candidate[key]).strip().lower() for key in ("id", "name_en", "name_kr") if candidate.get(key)}


def _candidate_is_safe(
    candidate: dict,
    blocked_equipment: List[str],
    pain_areas: List[PainAreaEntry],
) -> bool:
    blocked = {item.strip().upper() for item in blocked_equipment}
    candidate_equipment = _normalize_tokens(candidate.get("equipment_req")) - {"BODYWEIGHT"}
    if candidate_equipment & blocked:
        return False

    return not pain_conflicts(candidate, pain_trigger_tokens(pain_areas))


def score_candidate_exercises(
    candidates: List[dict],
    target_muscles: List[str],
    doms_db: Optional[Dict[str, int]] = None,
    blocked_equipment: Optional[List[str]] = None,
    pain_areas: Optional[List[PainAreaEntry]] = None,
    recent_sets: Optional[List[RecentSetRecord]] = None,
    preferred_exercise_ids: Optional[List[str]] = None,
    unpreferred_exercise_ids: Optional[List[str]] = None,
    top_n: int = 12,
    feedback_adjustments: Optional[dict] = None,
) -> List[dict]:
    """후보 운동을 deterministic하게 점수화해 상위 N개를 반환한다."""
    target_set = set(target_muscles)
    scored: List[dict] = []

    doms = doms_db or {}
    blocked_equipment = blocked_equipment or []
    pain_areas = routine_restrictions(pain_areas or [], doms)
    preferred_set = {eid.strip().lower() for eid in (preferred_exercise_ids or [])}
    unpreferred_set = {eid.strip().lower() for eid in (unpreferred_exercise_ids or [])}
    recent_names = {
        record.exercise_name.strip().lower()
        for record in (recent_sets or [])
        if record.exercise_name
    }

    candidates = _borrow_korean_names(candidates)
    disliked = {movement_key(c) for c in candidates if _identity_keys(c) & unpreferred_set}
    for candidate in candidates:
        candidate_keys = _identity_keys(candidate)
        if movement_key(candidate) in disliked or not _candidate_is_safe(candidate, blocked_equipment, pain_areas):
            continue

        score = 0
        reasons: List[str] = list(candidate.get("score_reasons") or [])
        if "mapped substitute for unavailable equipment" in reasons:
            score += 12

        efficiency = int(candidate.get("efficiency_tier") or 7)
        score += max(0, 8 - efficiency) * 10
        reasons.append(f"efficiency {efficiency}")

        movement_type = str(candidate.get("movement_type") or "").upper()
        if movement_type == "COMPOUND":
            score += 30
            reasons.append("compound priority")
        elif movement_type == "ISOLATION":
            score += 5
            reasons.append("isolation support")

        equipment_req = candidate.get("equipment_req")
        if _is_loadable_equipment(equipment_req):
            score += 18
            reasons.append("loadable equipment priority")
        elif _is_bodyweight_only(equipment_req):
            score -= 18
            reasons.append("bodyweight deprioritized")

        primary = str(candidate.get("primary_muscle") or "").strip()
        secondary = {
            part.strip()
            for part in str(candidate.get("secondary_muscle") or "").split(",")
            if part.strip()
        }
        if primary and primary in target_set:
            score += 20
            reasons.append("primary target match")
        if secondary & target_set:
            score += 8
            reasons.append("secondary target match")
        if primary in LARGE_MUSCLE_SLUGS:
            score += 10
            reasons.append("large muscle priority")
        elif primary in ACCESSORY_MUSCLE_SLUGS:
            score -= 4
            reasons.append("accessory volume guard")

        doms_level = doms.get(primary, 0)
        if doms_level >= 3:
            continue
        if doms_level == 2:
            score -= 25
            reasons.append("doms moderate penalty")
        elif doms_level == 1:
            score -= 10
            reasons.append("doms mild penalty")

        recent_key_candidates = {
            str(candidate.get("name_kr") or "").strip().lower(),
            str(candidate.get("name_en") or "").strip().lower(),
            str(candidate.get("id") or "").strip().lower(),
        }
        if recent_key_candidates & recent_names:
            score -= 6
            reasons.append("recent repetition penalty")

        if candidate_keys & preferred_set:
            score += 20
            reasons.append("user preferred exercise")

        if feedback_adjustments is not None:
            candidate_id = str(candidate.get("id") or "").strip().lower()
            feedback_score = _resolve_feedback_score(feedback_adjustments.get(candidate_id))
            if feedback_score != 0.0:
                score += int(round(feedback_score))
                reasons.append(f"feedback adj {feedback_score:+.1f}")

        scored.append({
            **candidate,
            "score": score,
            "score_reasons": reasons,
        })

    ranked = sorted(
        scored,
        key=lambda ex: (
            -ex["score"],
            int(ex.get("efficiency_tier") or 99),
            str(ex.get("id") or ""),
        ),
    )
    return _select_diverse_pool(unique_movements(ranked), target_muscles, top_n)


# Each target muscle keeps this many pool slots (when it has candidates), so a
# large-muscle bonus cannot fill a push pool with chest only.
_MIN_POOL_SLOTS_PER_TARGET = 2


def _select_diverse_pool(ranked: List[dict], target_muscles: List[str], top_n: int) -> List[dict]:
    if len(ranked) <= top_n:
        return ranked
    from .llm_parser import _coverage_targets  # same muscles the repair step tries to cover

    targets = list(dict.fromkeys(_coverage_targets(list(target_muscles))))
    per_target = _MIN_POOL_SLOTS_PER_TARGET if targets and len(targets) * _MIN_POOL_SLOTS_PER_TARGET <= top_n else 1
    reserved: set = set()
    for muscle in targets:
        picks = [i for i, ex in enumerate(ranked) if str(ex.get("primary_muscle") or "").strip() == muscle]
        reserved.update(picks[:per_target])
        if len(reserved) >= top_n:
            break
    chosen = set(list(sorted(reserved))[:top_n])
    for i in range(len(ranked)):
        if len(chosen) >= top_n:
            break
        chosen.add(i)
    return [ranked[i] for i in sorted(chosen)]


def _resolve_feedback_score(adjustment) -> float:
    if adjustment is None:
        return 0.0
    raw = getattr(adjustment, "blended_adjustment", adjustment)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(-10.0, min(10.0, value))


def format_candidates_for_prompt(candidates: List[dict]) -> str:
    if not candidates:
        return "선택된 후보 운동이 없습니다."
    lines = []
    for ex in candidates:
        secondary = str(ex.get("secondary_muscle") or "none").strip()
        pain_triggers = str(ex.get("pain_triggers") or "none").strip()
        equipment = str(ex.get("equipment_req") or "unknown").strip()
        reasons = "; ".join(ex.get("score_reasons", [])) or "server ranked"
        lines.append(
            f"- {_with_shown_name(ex).get('name_kr') or ex['id']} (ID: {ex['id']}, score={ex.get('score', 0)}, "
            f"movement_type={ex.get('movement_type') or 'UNKNOWN'}, "
            f"primary={ex.get('primary_muscle') or 'unknown'}, secondary={secondary}, "
            f"equipment={equipment}, pain_triggers={pain_triggers}, reason={reasons})"
        )
    return "\n".join(lines)
