"""The exercise catalog from an explicitly configured, read-only SQLite file.

Presence decides, not validity, as for the claim URL: once a file is configured, a file that fails a check
closes the routine and never selects the SQL table instead. Without one the routine reads exercise_tier from
DATABASE_URL as before, and paid readiness does not count that as ready.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import List, Optional

from .registry import MUSCLE_SLUGS

logger = logging.getLogger(__name__)

PATH_ENV = "FITCORE_AI_EXERCISE_CATALOG_PATH"
SHA256_ENV = "FITCORE_AI_EXERCISE_CATALOG_SHA256"
CATALOG_ROWS = 174
COLUMNS = (
    "id", "name_kr", "name_en", "primary_muscle", "secondary_muscle", "equipment_req", "difficulty_tier",
    "efficiency_tier", "pain_triggers", "movement_type", "substitute_exercise_ids",
)
# The safety filters read a missing equipment or pain value as "no restriction", so neither may be missing.
_REQUIRED_TEXT = ("name_kr", "name_en", "primary_muscle", "equipment_req", "pain_triggers", "movement_type")
_OPTIONAL_TEXT = ("secondary_muscle", "substitute_exercise_ids")
_MAX_BYTES = 8 * 1024 * 1024


class ExerciseCatalogError(RuntimeError):
    """Names the failed check only, never the path or the file contents."""


def _read(path: Path) -> bytes:
    with path.open("rb") as file:
        raw = file.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ExerciseCatalogError("file too large")
    return raw


def _is_valid(row: dict) -> bool:
    return (
        all(type(row[key]) is int and row[key] > 0 for key in ("id", "difficulty_tier", "efficiency_tier"))
        and all(isinstance(row[key], str) and row[key].strip() for key in _REQUIRED_TEXT)
        and all(row[key] is None or isinstance(row[key], str) for key in _OPTIONAL_TEXT)
        and row["primary_muscle"] in MUSCLE_SLUGS
    )


def load_catalog(path: Path, sha256: str) -> List[dict]:
    """Return every row of the file, or raise unless the file is exactly the expected one."""
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ExerciseCatalogError("checksum not configured")
    if not path.is_absolute():
        raise ExerciseCatalogError("path not absolute")
    try:
        raw = _read(path)
        if hashlib.sha256(raw).hexdigest() != sha256.lower():
            raise ExerciseCatalogError("checksum mismatch")
        # Read-only never creates a missing file. Immutable ignores a journal or WAL beside it, which the
        # checksum does not cover, and writes no lock or side file.
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            found = connection.execute(
                f"SELECT {', '.join(COLUMNS)} FROM exercise_tier ORDER BY id").fetchmany(CATALOG_ROWS + 1)
        if _read(path) != raw:
            raise ExerciseCatalogError("file changed while reading")
    except (OSError, ValueError, sqlite3.Error):
        raise ExerciseCatalogError("file unreadable") from None
    rows = [dict(zip(COLUMNS, row)) for row in found]
    if len(rows) != CATALOG_ROWS:
        raise ExerciseCatalogError("unexpected row count")
    if not all(map(_is_valid, rows)) or len({row["id"] for row in rows}) != CATALOG_ROWS:
        raise ExerciseCatalogError("malformed row")
    return rows


def configured_catalog() -> Optional[List[dict]]:
    """Verified rows, freshly read, or None when no file is configured and the SQL table applies."""
    if PATH_ENV not in os.environ and SHA256_ENV not in os.environ:
        return None
    try:
        return load_catalog(Path(os.environ.get(PATH_ENV, "")), os.environ.get(SHA256_ENV, ""))
    except ExerciseCatalogError as exc:
        logger.warning("[exercise catalog] routine closed: %s", exc)
        raise
