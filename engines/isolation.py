"""Isolated mode: a host without a database that refuses instead of falling back.

Presence decides, not validity, as for the claim URL. Any value closes the database, the SQL claims and the feedback
write, and only a complete configuration with the value "true" is allowed to start. Without the variable nothing changes.
"""
from __future__ import annotations

import os
import re

ENV = "FITCORE_AI_ISOLATED"


def isolated() -> bool:
    return ENV in os.environ


def startup_problems() -> list[str]:
    """What stops an isolated host from starting. Names the settings, never their values."""
    from engines.ai_budget import _SECRET
    from engines.exercise_catalog import ExerciseCatalogError, configured_catalog
    from engines.llm_router import resolve_llm_provider
    from engines.paid_readiness import _claim_url_is_valid

    try:
        catalog = configured_catalog() is not None
    except ExerciseCatalogError:
        catalog = False
    checks = {
        f"{ENV} must be exactly true": os.environ.get(ENV) == "true",
        "APP_ENV must be production": resolve_llm_provider().is_production,
        "FITCORE_AI_INTERNAL_TOKEN is missing or weak":
            bool(re.fullmatch(_SECRET, os.environ.get("FITCORE_AI_INTERNAL_TOKEN", ""))),
        "FITCORE_AI_CLAIM_URL is missing or not a private address": _claim_url_is_valid(),
        "the exercise catalog file is missing or fails its check": catalog,
        "DATABASE_URL must not be set": "DATABASE_URL" not in os.environ,
        "WHISPER_PRELOAD must be off": os.environ.get("WHISPER_PRELOAD", "").strip().lower() != "true",
    }
    return [problem for problem, passed in checks.items() if not passed]


def require_safe_start() -> None:
    if isolated() and (problems := startup_problems()):
        raise RuntimeError("Isolated mode refuses to start: " + "; ".join(problems))
