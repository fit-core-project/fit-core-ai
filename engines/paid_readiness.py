"""Private, read-only answer to whether a paid model call is configured to start now.

It reads settings and, for the routine only, verifies the configured exercise catalog file. It opens no
database, so it does not see whether DATABASE_URL has the profile and history tables a routine also reads.
It proves neither that the key is accepted nor that the claim service answers,
and it never authorizes a call: every paid request still needs its own reservation and claim.
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import JSONResponse

from engines import coach_composition, coach_plan_v2
from engines.ai_budget import _FEATURES, _authenticated, _claim_host
from engines.coach_plan import VERSION
from engines.exercise_catalog import ExerciseCatalogError, configured_catalog
from engines.llm_router import resolve_llm_provider
from engines.openai_runtime import _DEFAULTS, settings_for

_EXPIRES_AT = datetime(2027, 1, 12, 15, tzinfo=timezone.utc).timestamp()
# Keys of another provider and OpenAI admin keys share the prefix but cannot call a model here.
_OPENAI_KEY = re.compile(r"sk-(?!ant-|admin-)[A-Za-z0-9_-]{32,512}")
_ORDER = ("routine", "diet", "nlp", "supplement")

router = APIRouter()


def _claim_url_is_valid() -> bool:
    """The address rule of the signed claim client. Unset means local SQL claims, which are not ready."""
    return _claim_host() is not None


def _calls_canonical_model(feature: str) -> bool:
    if feature == "supplement" and os.getenv("SUPPLEMENT_DOCUMENTS_ONLY", "").strip().lower() == "true":
        return False  # Answers from documents and never calls a model.
    actual, canonical = settings_for(feature), _DEFAULTS[feature]
    # A separately approved isolated deployment may price WORKOUT (including the coach)
    # for another model. The signed claim still has to match the backend's exact model and caps.
    if feature == "nlp" and os.getenv("FITCORE_AI_ISOLATED") == "true" and actual.model != canonical.model:
        return (actual.model in {"gpt-5.4-mini", "gpt-5.4"}
                and actual.model == os.getenv("FITCORE_AI_APPROVED_NLP_MODEL")
                and actual.max_tokens == canonical.max_tokens)
    return (actual.model, actual.max_tokens) == (canonical.model, canonical.max_tokens)


def _has_its_data(feature: str) -> bool:
    """The routine needs a verified catalog file. Unset means the SQL table, which is not checked here."""
    if feature != "routine":
        return True
    try:
        return configured_catalog() is not None
    except ExerciseCatalogError:
        return False


def ready_features() -> list[str]:
    if not (resolve_llm_provider().is_production
            and os.getenv("FITCORE_AI_PAID_ENABLED", "").lower() == "true"
            and _OPENAI_KEY.fullmatch(os.getenv("OPENAI_API_KEY", "").strip())
            and _claim_url_is_valid()
            and time.time() < _EXPIRES_AT):
        return []
    return [_FEATURES[feature] for feature in _ORDER
            if _calls_canonical_model(feature) and _has_its_data(feature)]


@router.get("/internal/ai/paid-readiness", include_in_schema=False)
def paid_readiness(request: Request) -> JSONResponse:
    # The access middleware guards POST only, so this route checks the same token itself.
    if not _authenticated(request.headers):
        raise HTTPException(status_code=403, detail="Forbidden")
    ready = ready_features()
    headers = {"Cache-Control": "no-store"}
    payload = {"paidReady": bool(ready), "readyFeatures": ready}
    if _FEATURES["coach"] in ready:
        # The coach planner's contract version (CAPABILITY.md). A header, because a backend may read the body strictly.
        headers["X-Fitcore-Coach-Plan"] = str(VERSION)
        # A caller explicitly negotiating the planner contract also requires a typed
        # version in JSON. Leave all non-negotiated responses byte-for-byte compatible.
        if request.headers.getlist("x-fitcore-coach-plan") == [str(VERSION)]:
            payload["coachPlanVersion"] = VERSION
        # Version 2 is told by its own header alone. A host without its word list would refuse every such request.
        # Version 3 takes the same words, so it is offered exactly when version 2 is.
        if coach_plan_v2.TERMS:
            headers["X-Fitcore-Coach-Plan-V2"] = "1"
            if coach_composition.GUIDES:
                headers["X-Fitcore-Coach-Plan-V3"] = "1"
    return JSONResponse(payload, headers=headers)
