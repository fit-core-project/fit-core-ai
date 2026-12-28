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


def _scrub_log_value(value: Any) -> Any:
    """An allowlisted key does not make its value safe: scrub text at any depth."""
    if isinstance(value, str):
        return redact_identifiers(value)
    if isinstance(value, BaseException):
        return type(value).__name__
    if isinstance(value, dict):
        return {_scrub_log_value(key): _scrub_log_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub_log_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_log_value(item) for item in value)
    return value


def sanitize_dev_log_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Allowlist structured dev-log fields and drop raw/free-text fields."""
    return {
        key: _scrub_log_value(value)
        for key, value in payload.items()
        if key in SAFE_DEV_LOG_FIELDS
    }


# Matching runs on a folded copy. Every entry maps one character to one character, so spans
# found there are valid in the original and text outside a match is never rewritten.
_LOOKALIKES = {
    **{0xFF01 + offset: 0x21 + offset for offset in range(94)},
    **dict.fromkeys([*range(0x2010, 0x2016), 0x2212], "-"),
    **dict.fromkeys([0x00A0, *range(0x2000, 0x200B), 0x202F, 0x3000], " "),
    **dict.fromkeys([0x201C, 0x201D], '"'),
    **dict.fromkeys([0x2018, 0x2019], "'"),
}

# The character before a value can belong to an escape such as \ub294, \n or %3D.
_ESCAPED = r"(?<=\\u[0-9a-fA-F]{4})|(?<=%[0-9a-fA-F]{2})"
_NUMBER_START = r"(?:(?<!\d)|" + _ESCAPED + r")"
_WORD_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt])|" + _ESCAPED + r")"
_SEP = r"(?: ?- ?|\)[ -]?|[. ])?"
_AREA = r"1[016789]|[3-6]\d|70|50[2-8]"
_MMDD = r"(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"

_CONTACT = re.compile(
    # A top-level domain never starts with a digit, unlike RPE notation such as 100kg@8.5.
    # The lookahead covers the same notation when the next sentence follows without a space.
    r"[\w.+-]{1,64}(?:@|%40)(?!(?i:rpe|rir)?\d{1,3}(?:\.\d{1,2})?(?:kg)?\.[가-힣])"
    r"[\w-]+(?:\.[\w-]+)*\.[^\W\d_][\w-]*"
    # Consumed and kept: JSON escapes, UUIDs (exercise and draft ids can contain phone-shaped
    # groups), dates (12-02 followed by 1830-1930 looks like a Seoul number), labelled barcodes.
    r"|(?P<keep>\\(?:u[0-9a-fA-F]{4}|[nrt])"
    r"|(?<![0-9A-Za-z])[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}(?![0-9A-Za-z])"
    r"|(?<!\d)(?:19|20)\d{2}[-./] ?\d{1,2}[-./] ?\d{1,2}(?!\d)"
    r"|(?i:바코드|barcode|gtin)\W{0,5}\d{13}(?!\d))"
    r"|(?<=://)[^\s/@]+(?=@)"
    # Resident/alien registration. Without a separator, the birth date and century digit must
    # agree, which spares long decimals, most 880 barcodes and most epoch milliseconds.
    r"|" + _NUMBER_START + r"\d{6}(?: ?- ?| )[1-8](?:\d{6}|\*{6})(?!\d)"
    r"|" + _NUMBER_START + r"(?<!\d\d\.)(?:(?!1[7-9])\d{2}" + _MMDD + r"[1256]"
    r"|[0-2]\d" + _MMDD + r"[3478])\d{6}(?!\d)"
    r"|" + _NUMBER_START + r"\d{2}-\d{2}-\d{6}-\d{2}(?![\d-])"  # driver's licence
    r"|" + _NUMBER_START + r"(?:(?:\+|00)82" + _SEP + r"\(?0?\)?(?:2|" + _AREA + r")"
    r"|0(?:(?<!\d\d[-/]0)2|" + _AREA + r")|82(?=[-\d])" + _SEP + r"1[016789])"
    + _SEP + r"\d{3,4}" + _SEP + r"\d{4}(?!\d)"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{12,}"
    # The left boundary keeps exercise slugs starting with desk-.
    r"|" + _WORD_START + r"(?:(?i:sk)-[A-Za-z0-9_-]{12,}"
    r"|eyJ[A-Za-z0-9_-]{8,1024}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+)?"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{30,}|A[KS]IA[A-Z0-9]{16})"
)

_DELIM = r"(?:\\*[\"'])?[ \t]*[:=][ \t]*"
_LOOSE = r"(?:[은는이가][ \t]*|[ \t]+)"
_NOT_NULL = r"(?!(?i:null|none|true|false)\b)"


def _value(bare: str) -> str:
    """A whole quoted string, including one inside escaped JSON, or else the bare form."""
    return r"(?P<q>\\*[\"'])?(?P<value>(?(q)(?:(?!(?P=q))(?:\\.|[^\\\n]))+|(?:" + bare + r")))"


_ID_FIELD = re.compile(
    r"(?:"
    r"(?:(?:주민(?:등록)?|외국인(?:등록)?|여권|면허(?:증)?|계좌|카드|사업자(?:등록)?|건강보험(?:증)?"
    r"|전화|휴대폰|휴대전화|핸드폰|폰) ?번호|연락처)(?:" + _DELIM + r"|" + _LOOSE + r"|(?=[\dA-Za-z+]))"
    r"|계좌 ?번호(?:" + _DELIM + r"|" + _LOOSE + r")[A-Za-z가-힣]{2,8}[ \t]+(?=\d)"  # bank name first
    r"|(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))"
    r"(?i:(?:(?:(?:tele|cell|mobile)[ _-]?)?phone|mobile|tel)(?:[ _-]?(?:number|no))?"
    r"|(?:passport|account|card|license|resident(?:[ _-]?registration)?)[ _-]?(?:number|no)|rrn)" + _DELIM +
    r")(?!(?:19|20)\d{2}[-./]\d{1,2}[-./]\d{1,2}(?![-./]?\d))"
    + _value(
        r"(?:\d{4}[ -]){3}\d{4}|\d{2,6} \d{2,6} \d{4,7}(?![\dA-Za-z])"
        r"|\+?[A-Za-z]{0,2}\d(?:[.-]?[\dA-Za-z]){5,}"
    )
)

# max_token=4096 is a setting, not a credential.
_NOT_COUNT = r"(?![은는이가]?\W{1,6}\d{1,6}(?:[\s,;}]|$))"
_SECRET_FIELD = re.compile(
    r"(?:"
    r"(?i:pass(?:word|wd|phrase|code)|pwd|(?<![A-Za-z])pw|secret|credential|authorization"
    r"|(?:api|access|private|secret)[ _-]?key|token" + _NOT_COUNT + r")" + _DELIM +
    r"|(?:비밀 ?번호|패스워드)(?:" + _DELIM + r"|" + _LOOSE + r")"
    # "비번" is also a day off, so a date after it is not a password. "인증 키" can be a height.
    r"|(?:비번|암호|토큰" + _NOT_COUNT + r"|(?i:api) ?키|인증키)(?:" + _DELIM + r"|[은는이가][ \t]*)"
    r"(?!(?:\d{4}[-/.])?\d{1,2}[-/.]\d{1,2}(?![\dA-Za-z-]))"
    r")" + _NOT_NULL
    + _value(r"(?:(?i:bearer|basic|digest) +)?[!#-&(-~]{4,}(?<![,;})])")
)

_COPULA = r"(?:입니다|이고|이며|이에요|예요|이라고|라고|인데)"
_COMPOUND_SURNAME = r"(?:남궁|황보|제갈|사공|선우|서문|독고|동방)"
_NAME_END = r"(?=(?:님|씨|" + _COPULA + r")?(?![가-힣]))"

# Labels that can only introduce a person. Generic "name" and "display_name" are absent on
# purpose: here they carry exercises, foods and products.
_PERSON_FIELD = re.compile(
    r"(?:"
    r"(?i:(?:user|full|real|legal|first|last|family|given|member|patient|customer|guardian|nick)[ _-]?name)" + _DELIM +
    r"|(?i:user|member|patient|customer|guardian)\\*[\"'][ \t]*:\s*\{[^{}]{0,200}?[\"']name" + _DELIM +
    r"|(?:(?<![가-힣])(?:성명|성함|예금주)|(?:회원|환자|고객|사용자|보호자) ?(?:명|이름|성함|성명))"
    r"(?:" + _DELIM + r"|[은는][ \t]+(?=[가-힣]{3,4}" + _COPULA + r"))"
    r"|(?<![가-힣])(?:제|내|저의|나의|본인) ?(?:이름|성함)(?:" + _DELIM + r"|은[ \t]+)"
    r"|(?i:my name is)[ \t]+"
    r")" + _NOT_NULL
    + _value(
        _COMPOUND_SURNAME + r" [가-힣]{1,2}" + _NAME_END +
        r"|[가-힣]{2,4}?" + _NAME_END +
        r"|[가-힣] [가-힣]{2}" + _NAME_END +
        r"|[가-힣]{2,}"
        r"|[A-Za-z][\w.@'-]*(?: [A-Z][A-Za-z.'-]*){0,2}"
    )
)

# A bare "이름" also labels foods and exercises. Require the start of a field, a very common
# surname with a three-syllable shape, and no serving, set or nutrition field right after it.
# Body weight alone ("홍길동 80kg") does not make it an item.
_AMOUNT = r"\d+(?:\.\d+)?[ \t]*"
_NAME_FIELD = re.compile(
    r"(?:^|\\n|[\n,;|/{(\[)\]\"'>.!?*•-])[ \t]*이름"
    r"(?:" + _DELIM + r"(?:\\*[\"'])?|은[ \t]+(?=[가-힣]{3,4}" + _COPULA + r"))"
    r"(?P<value>" + _COMPOUND_SURNAME + r"[가-힣]{1,2}|[김이박최정강조윤장임한오서신권황안송전홍][가-힣]{2})"
    + _NAME_END +
    r"(?!\\?[\"']?[\s,;/|]{0,4}\\?[\"']?(?:"
    r"(?:양|수량|용량|중량|무게|열량|칼로리|단백질|탄수화물|지방|나트륨|세트|횟수|반복|부위|장비|종류|분류|브랜드)" + _DELIM +
    r"|" + _AMOUNT + r"kg[ \t]*[x×*]"
    r"|(?:" + _AMOUNT + r"kg[ \t,/]*)?" + _AMOUNT +
    r"(?:g|mg|ml|kcal|그램|인분|컵|잔|공기|조각|그릇|봉지?|접시|줄|캔|병(?!동)|팩|큰술|스푼|세트|회(?!원|차)|개(?!월))))"
)

_SENSITIVE = (_CONTACT, _ID_FIELD, _SECRET_FIELD, _PERSON_FIELD, _NAME_FIELD)


def redact_identifiers(text: str) -> str:
    """Remove contact details, Korean identifiers, secrets and explicitly labelled names.

    Unlabelled names, addresses and spelled-out digits are out of scope: they cannot be told
    apart from exercise, food and quantity text without guessing.
    """
    folded = text.translate(_LOOKALIKES)
    spans = []
    for pattern in _SENSITIVE:
        group = "value" if "value" in pattern.groupindex else 0
        spans += [match.span(group) for match in pattern.finditer(folded) if match.lastgroup != "keep"]
    if not spans:
        return text
    parts, end = [], 0
    for start, stop in sorted(spans):
        if start >= end:
            # A numeric JSON value needs its own quotes. Quoted values already have them.
            as_number = (text[start:stop].isdigit()
                         and re.search(r'"\s*:\s*$', text[max(0, start - 128):start]))
            parts += [text[end:start], f'"{_REDACTED}"' if as_number else _REDACTED]
        end = max(end, stop)
    return "".join(parts) + text[end:]
