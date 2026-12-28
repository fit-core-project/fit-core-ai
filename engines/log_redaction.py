"""Helpers for keeping dev/debug logs free of raw user or model text."""

from __future__ import annotations

import math
import re
from typing import Any


_REDACTED = "[REDACTED]"

SAFE_DEV_LOG_FIELDS = {
    "event",
    "routine_draft_id",
    "candidate_pool_size",
    "candidate_count",
    "prompt_char_count",
    "prompt_approx_tokens",
    "local_llm_num_predict",
    "local_llm_num_ctx",
    "llm_output_char_count",
    "llm_output_approx_tokens",
    "parsed_exercise_count",
    "generation_status",
    "fallback_used",
    "fallback_reason",
    "llm_error_type",
    "schema_repair_attempted",
    "schema_repair_succeeded",
    "parse_failure_subtype",
    "schema_validation_error_category",
    "schema_validation_field_names",
    "repair_failure_reason",
    "raw_output_recovery_attempted",
    "raw_output_recovery_succeeded",
    "raw_output_recovery_source",
    "raw_output_recovery_failed_reason",
    "json_decode_error_category",
    "json_decode_recovery_attempted",
    "json_decode_recovery_succeeded",
    "json_decode_recovery_strategy",
    "local_raw_json_invoke_enabled",
    "local_raw_json_invoke_used",
    "local_raw_json_invoke_succeeded",
    "local_raw_json_invoke_failed_reason",
    "structured_output_bypassed",
    "raw_invoke_response_class",
    "raw_invoke_content_present",
    "raw_invoke_content_type",
    "raw_invoke_content_length_bucket",
    "raw_invoke_content_stripped_empty",
    "raw_invoke_has_response_metadata",
    "raw_invoke_finish_reason",
    "raw_invoke_done_reason",
    "raw_invoke_error_category",
    "raw_invoke_usage_present",
    "critic_score",
    "critic_grade",
    "error_type",
    "error_category",
    "char_count",
    "approx_tokens",
    "redacted",
}


def redact_free_text(value: str | None, replacement: str = _REDACTED) -> str:
    """Return a fixed marker for any free text value."""
    return replacement


def summarize_text_for_log(value: str | None) -> dict[str, Any]:
    """Return a count-only summary without preserving any original text."""
    char_count = len(value) if value is not None else 0
    return {
        "redacted": True,
        "char_count": char_count,
        "approx_tokens": math.ceil(char_count / 4) if char_count else 0,
    }


def sanitize_exception_for_log(exc: Exception | None) -> dict[str, str | None]:
    """Return exception metadata without the exception message or traceback."""
    if exc is None:
        return {"type": None, "category": "unknown"}

    category = "unknown"
    try:
        from engines.llm_router import classify_llm_error

        category = classify_llm_error(exc)
    except Exception:
        category = "unknown"

    return {
        "type": type(exc).__name__,
        "category": category,
    }


def sanitize_dev_log_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Allowlist structured dev-log fields and drop raw/free-text fields."""
    return {
        key: value
        for key, value in payload.items()
        if key in SAFE_DEV_LOG_FIELDS
    }


_CONTACT = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|(?<!\d)(?:\+82[- .]?0?|0)(?:1[016789]|2|[3-6]\d)[- .]?\d{3,4}[- .]?\d{4}(?!\d)"
    r"|(?<!\d)\d{6}[- ]?[1-8]\d{6}(?!\d)"
    r"|(?:sk-|Bearer\s+)[A-Za-z0-9_-]{12,}",
    re.IGNORECASE,
)


def redact_identifiers(text: str) -> str:
    """Remove common contact numbers, emails, national identifiers and tokens before inference."""
    return _CONTACT.sub(_REDACTED, text)
