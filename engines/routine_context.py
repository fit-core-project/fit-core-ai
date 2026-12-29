"""Strict parser for the private routineContext object of POST /api/ai/generate-routine.

When exercises come from the catalog file, the backend sends the profile and recent sets that this
server otherwise reads from its database. Everything here is personal data: it is parsed for one
request and never logged, stored or quoted in an error.
"""
from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .schemas import RecentSetRecord, UserProfileContext

_KEYS = {"version", "actorId", "profile", "recentSets"}
_MAX_RECENT_SETS = 90
_MAX_ITEMS = 500

# This text becomes part of a prompt template. Braces would be read as template variables, and
# line breaks could imitate a prompt section.
_CHAR = r"[^{}\x00-\x1f\x7f-\x9f\u2028\u2029]"
_Text = Annotated[str, Field(max_length=255, pattern=rf"^{_CHAR}*$")]
_Name = Annotated[str, Field(max_length=255, pattern=rf"^{_CHAR}*[^{{}}\s\x00-\x1f\x7f-\x9f]{_CHAR}*$")]
_Number = Annotated[float, Field(ge=0, le=10_000)]
_Count = Annotated[int, Field(ge=0, le=10_000)]
_Id = _Text | Annotated[int, Field(ge=0, lt=2**63)]


class _Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _PainArea(_Wire):
    # Sending both names is an error: the second one counts as an unknown key.
    body_part: _Name = Field(validation_alias=AliasChoices("body_part", "area"))
    side: _Text | None = None
    severity: _Text | None = None


class _Profile(_Wire):
    goal_type: _Name
    split_type: _Name
    split_label: _Text | None = None
    experience_level: _Text | None = None
    strength_baseline: Any = None
    equipment_access: Annotated[list[_Text], Field(max_length=_MAX_ITEMS)] | None = None
    pain_areas: Annotated[list[_PainArea], Field(max_length=_MAX_ITEMS)] | None = None


class _RecentSet(_Wire):
    exercise_id: _Text | None = None
    exercise_name: _Name
    primary_muscle: _Text | None = None
    weight_kg: _Number | None = None
    reps: _Count
    rir: _Number | None = None
    rpe: _Number | None = None
    is_failure: bool | None = None
    equipment_type: _Text | None = None
    movement_type: _Text | None = None


class _Lift(_Wire):
    """One stored baseline entry. Its JSON has camelCase keys and may hold more than is used here."""
    model_config = ConfigDict(extra="ignore")

    exerciseId: _Id | None = None
    exercise_id: _Id | None = None
    exerciseNameSnapshot: _Text | None = None
    exercise_name_snapshot: _Text | None = None
    workingWeightKg: _Number | None = None
    working_weight_kg: _Number | None = None
    weight_kg: _Number | None = None
    reps: _Count | None = None


class _Baseline(_Wire):
    lifts: (Annotated[list[_Lift], Field(max_length=_MAX_ITEMS)]
            | Annotated[dict[_Name, _Lift], Field(max_length=_MAX_ITEMS)])


class RoutineContextError(ValueError):
    """The context was missing, malformed or for another user. It carries no detail on purpose."""


def _strength_baseline(raw: Any) -> dict[str, dict[str, Any]]:
    """The normalization of db_queries, except that every entry is rebuilt from its known fields."""
    if isinstance(raw, str):
        raw = json.loads(raw)
    if raw is None:
        return {}
    lifts = _Baseline(lifts=raw).lifts
    baseline: dict[str, dict[str, Any]] = {}
    for key, lift in lifts.items() if isinstance(lifts, dict) else ((None, lift) for lift in lifts):
        exercise_id = lift.exerciseId or lift.exercise_id
        name = lift.exerciseNameSnapshot or lift.exercise_name_snapshot
        weight = lift.workingWeightKg or lift.working_weight_kg or lift.weight_kg
        if not weight or not lift.reps:
            continue
        exercise_id = str(exercise_id) if exercise_id else None
        value = {"exercise_id": exercise_id, "exercise_name_snapshot": name, "weight_kg": weight, "reps": lift.reps}
        for index in (exercise_id, name) if key is None else (key,):
            if index:
                baseline[index] = value
    return baseline


def _parse(raw: Any, user_id: Any) -> tuple[UserProfileContext | None, list[RecentSetRecord]]:
    if type(raw) is not dict or raw.keys() != _KEYS:
        raise ValueError
    version, actor, sets = raw["version"], raw["actorId"], raw["recentSets"]
    if type(version) is not int or version != 1:  # True and 1.0 also equal 1
        raise ValueError
    if type(actor) is not str or type(user_id) is not str or not actor.strip() or actor != user_id:
        raise ValueError
    if type(sets) is not list or len(sets) > _MAX_RECENT_SETS:
        raise ValueError

    profile = None
    if raw["profile"] is not None:
        fields = _Profile.model_validate(raw["profile"]).model_dump(exclude_none=True)
        fields["strength_baseline"] = _strength_baseline(fields.get("strength_baseline"))
        profile = UserProfileContext(**fields)
    return profile, [
        RecentSetRecord(**_RecentSet.model_validate(item).model_dump(exclude_none=True)) for item in sets]


def parse_routine_context(raw: dict, user_id: str) -> tuple[UserProfileContext | None, list[RecentSetRecord]]:
    """Return the profile and recent sets of user_id, or raise RoutineContextError. Nothing is repaired.

    A matching actorId shows that the backend built both parts of the request for the same user. It does
    not authenticate the caller, which the internal token does.
    """
    try:
        return _parse(raw, user_id)
    except Exception:
        pass  # The original error quotes the rejected values, so it must not be chained either.
    raise RoutineContextError("Invalid routine context")
