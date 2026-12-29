"""DB 조회 함수 — user_profiles, workout_sets, exercise_tier.

exercise_tier alone may come from a configured read-only file instead (engines/exercise_catalog.py).
"""
from typing import Any, Dict, List, Optional, Set

from sqlalchemy.orm import Session
from sqlalchemy import text

from .registry import MUSCLE_SLUGS
from .candidate_ranker import pain_conflicts, pain_trigger_tokens
from .exercise_catalog import COLUMNS, configured_catalog
from .schemas import UserProfileContext, RecentSetRecord, PainAreaEntry


def get_user_profile_context(db: Session, user_id: str) -> Optional[UserProfileContext]:
    import json

    row = db.execute(
        text("""
            SELECT goal_type, split_type, split_label, experience_level,
                   strength_baseline, equipment_access, pain_areas
            FROM user_profiles
            WHERE user_id = :uid
        """),
        {"uid": user_id}
    ).fetchone()

    if row is None:
        return None

    r = dict(row._mapping)

    def _parse(val):
        if isinstance(val, str):
            return json.loads(val)
        return val if val is not None else {}

    def _parse_list(val):
        parsed = _parse(val)
        return parsed if isinstance(parsed, list) else []

    def _parse_strength_baseline(val):
        parsed = _parse(val)
        if isinstance(parsed, dict):
            return parsed
        if not isinstance(parsed, list):
            return {}

        baseline: Dict[str, Dict[str, Any]] = {}
        for item in parsed:
            if not isinstance(item, dict):
                continue
            exercise_id = item.get("exerciseId") or item.get("exercise_id")
            exercise_name = item.get("exerciseNameSnapshot") or item.get("exercise_name_snapshot")
            weight = item.get("workingWeightKg") or item.get("working_weight_kg") or item.get("weight_kg")
            reps = item.get("reps")
            if not weight or not reps:
                continue
            value = {
                "exercise_id": str(exercise_id) if exercise_id else None,
                "exercise_name_snapshot": exercise_name,
                "weight_kg": float(weight),
                "reps": int(reps),
            }
            if exercise_id:
                baseline[str(exercise_id)] = value
            if exercise_name:
                baseline[str(exercise_name)] = value
        return baseline

    return UserProfileContext(
        goal_type=r["goal_type"],
        split_type=r["split_type"],
        split_label=r.get("split_label"),
        experience_level=r.get("experience_level"),
        strength_baseline=_parse_strength_baseline(r.get("strength_baseline")),
        equipment_access=_parse_list(r.get("equipment_access")),
        pain_areas=_parse_list(r.get("pain_areas")),
    )


def get_recent_sets(db: Session, user_id: str, limit: int = 90) -> List[RecentSetRecord]:
    """최근 3회 세션의 working 세트를 최신 순으로 반환한다."""
    session_rows = db.execute(
        text("""
            SELECT workout_session_id
            FROM workout_sessions
            WHERE user_id = :uid
            ORDER BY workout_date DESC
            LIMIT 3
        """),
        {"uid": user_id}
    ).fetchall()

    if not session_rows:
        return []

    session_ids = [r[0] for r in session_rows]
    sid_placeholders = ", ".join([f":sid{i}" for i in range(len(session_ids))])
    params: dict = {f"sid{i}": sid for i, sid in enumerate(session_ids)}
    params["limit"] = limit

    catalog = configured_catalog()
    if catalog is not None:
        return _recent_sets_with_catalog(db, sid_placeholders, params, catalog)

    rows = db.execute(
        text(f"""
            SELECT ws.exercise_id, ws.exercise_name_snapshot, et.primary_muscle,
                   ws.weight_kg, ws.reps, ws.rir, ws.rpe, ws.is_failure,
                   et.equipment_req, et.movement_type
            FROM workout_sets ws
            LEFT JOIN exercise_tier et
              ON CAST(et.id AS CHAR CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci = ws.exercise_id COLLATE utf8mb4_unicode_ci
                 OR et.name_kr COLLATE utf8mb4_unicode_ci = ws.exercise_name_snapshot COLLATE utf8mb4_unicode_ci
                 OR et.name_en COLLATE utf8mb4_unicode_ci = ws.exercise_name_snapshot COLLATE utf8mb4_unicode_ci
            WHERE ws.workout_session_id IN ({sid_placeholders})
              AND ws.set_type = 'working'
            ORDER BY ws.created_at DESC
            LIMIT :limit
        """),
        params
    ).fetchall()

    return _recent_set_records(rows)


def _recent_sets_with_catalog(
    db: Session, sid_placeholders: str, params: dict, catalog: List[dict]
) -> List[RecentSetRecord]:
    """The same history when the catalog is a file, which SQL cannot join.

    Each set stays one record. The id decides before the name, because a few catalog rows share a name.
    """
    rows = db.execute(
        text(f"""
            SELECT exercise_id, exercise_name_snapshot, weight_kg, reps, rir, rpe, is_failure
            FROM workout_sets
            WHERE workout_session_id IN ({sid_placeholders})
              AND set_type = 'working'
            ORDER BY created_at DESC
            LIMIT :limit
        """),
        params
    ).fetchall()

    def name_key(value) -> str:
        return str(value or "").strip().casefold()

    by_id = {str(row["id"]): row for row in catalog}
    by_name: Dict[str, dict] = {}
    for key in ("name_kr", "name_en"):
        for row in catalog:
            by_name.setdefault(name_key(row[key]), row)

    joined = []
    for exercise_id, name, *performed in rows:
        match = by_id.get(str(exercise_id).strip()) or by_name.get(name_key(name)) or {}
        joined.append((exercise_id, name, match.get("primary_muscle"), *performed,
                       match.get("equipment_req"), match.get("movement_type")))
    return _recent_set_records(joined)


def _recent_set_records(rows) -> List[RecentSetRecord]:
    return [
        RecentSetRecord(
            exercise_id=str(r[0]) if r[0] is not None else None,
            exercise_name=r[1],
            primary_muscle=str(r[2]) if r[2] is not None else None,
            weight_kg=float(r[3]) if r[3] is not None else None,
            reps=int(r[4]),
            rir=float(r[5]) if r[5] is not None else None,
            rpe=float(r[6]) if r[6] is not None else None,
            is_failure=bool(r[7]) if r[7] is not None else False,
            equipment_type=str(r[8]) if r[8] is not None else None,
            movement_type=str(r[9]) if r[9] is not None else None,
        )
        for r in rows
    ]


def get_candidate_exercises(
    db: Session,
    target_muscles: List[str],
    unavailable_equipment: List[str],
    pain_areas: List[PainAreaEntry],
) -> List[dict]:
    """
    근육 부위 필터 + 통증 부위 제외 + 사용 불가 장비 블랙리스트 필터.
    - unavailable_equipment: 블랙리스트 방식 (기존 화이트리스트에서 변경)
    - BODYWEIGHT는 unavailable_equipment 여부와 무관하게 항상 허용
    """
    target_muscles = [m for m in target_muscles if m in MUSCLE_SLUGS]
    if not target_muscles:
        return []

    pain_tokens = pain_trigger_tokens(pain_areas)
    catalog = configured_catalog()
    if catalog is not None:
        rows = sorted((row for row in catalog if row["primary_muscle"] in target_muscles),
                      key=lambda row: row["efficiency_tier"])
    else:
        rows = _select_exercises(db, "primary_muscle", target_muscles, "ORDER BY efficiency_tier ASC")

    blocked = {e.strip().upper() for e in unavailable_equipment}

    candidates = []
    substitute_ids: Set[str] = set()
    for row_dict in rows:
        if pain_conflicts(row_dict, pain_tokens):
            continue
        equip_str = row_dict.get("equipment_req")
        if _is_equipment_allowed(equip_str, blocked):
            candidates.append(row_dict)
            continue

        substitute_ids.update(_parse_id_tokens(row_dict.get("substitute_exercise_ids")))

    for candidate in candidates:
        if str(candidate.get("id")) in substitute_ids:
            candidate["score_reasons"] = ["mapped substitute for unavailable equipment"]

    existing_ids = {str(candidate.get("id")) for candidate in candidates}
    missing_substitute_ids = substitute_ids - existing_ids
    if missing_substitute_ids:
        if catalog is not None:
            substitutes = [row for row in catalog if str(row["id"]) in missing_substitute_ids]
        else:
            substitutes = _select_exercises(db, "CAST(id AS CHAR)", sorted(missing_substitute_ids))
        for row_dict in substitutes:
            if (
                _is_equipment_allowed(row_dict.get("equipment_req"), blocked)
                and not pain_conflicts(row_dict, pain_tokens)
            ):
                row_dict["score_reasons"] = ["mapped substitute for unavailable equipment"]
                candidates.append(row_dict)

    return candidates


def _select_exercises(db: Session, column: str, values: List[str], order: str = "") -> List[dict]:
    placeholders = ", ".join(f":v{i}" for i in range(len(values)))
    query = text(f"SELECT {', '.join(COLUMNS)} FROM exercise_tier WHERE {column} IN ({placeholders}) {order}")
    rows = db.execute(query, {f"v{i}": value for i, value in enumerate(values)}).fetchall()
    return [dict(row._mapping) for row in rows]


def _parse_id_tokens(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    return {token.strip() for token in str(raw).split(",") if token.strip()}


def _is_equipment_allowed(raw: Optional[str], blocked: Set[str]) -> bool:
    if raw is None:
        return True
    exercise_equip = {e.strip().upper() for e in str(raw).split(",") if e.strip()}
    non_bw = exercise_equip - {"BODYWEIGHT"}
    return not non_bw or not (non_bw & blocked)
