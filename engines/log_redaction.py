"""Helpers for keeping dev/debug logs free of raw user or model text."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left, bisect_right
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
    **dict.fromkeys([*range(0x2010, 0x2016), 0x2043, 0x2212, 0xFE63], "-"),
    **dict.fromkeys([0x00A0, *range(0x2000, 0x200B), 0x202F, 0x3000], " "),
    **dict.fromkeys([0x201C, 0x201D], '"'),
    **dict.fromkeys([0x2018, 0x2019], "'"),
    **dict.fromkeys([0x2236, 0xFE55], ":"),
    0xFE6B: "@",
}
# Middle dots and the Korean vowel typed as a dash are separators only between digits.
_DIGIT_JOINER = re.compile(r"(?<=\d)( ?)[·ㆍ・•‧∙⋅ㅡー─━]( ?)(?=\d)")
# Soft hyphens, zero-width characters and direction marks survive copy and paste unseen.
_INVISIBLE = frozenset(map(chr, [
    0x00AD, *range(0x200B, 0x2010), *range(0x202A, 0x202F), 0x2060, *range(0x2066, 0x206A), 0xFEFF,
]))
# Between two digits they count as a space, so that a date does not run into the time after it.
_INVISIBLE_GAP = re.compile(r"(?<=\d)[{0}]([{0}]*)(?=\d)".format("".join(sorted(_INVISIBLE))))

# The character before a value can belong to an escape such as \ub294, \n or %3D.
_ESCAPED = r"(?<=\\u[0-9a-fA-F]{4})|(?<=%[0-9a-fA-F]{2})"
_NUMBER_START = r"(?:(?<!\d)|" + _ESCAPED + r")"
_WORD_START = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt])|" + _ESCAPED + r")"
_SEP = r"(?: ?- ?|\)[ -]?|[. ])?"
_AREA = r"1[016789]|[3-6]\d|70|50[2-8]"
_MMDD = r"(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
_HHMM = r"(?:[01]\d|2[0-4])[0-5]\d"
# 010 read aloud, as in "공일공 일이삼사 오육칠팔" or "010에 1234에 5678". Only this prefix is
# specific enough: other spelled-out digits are also ordinary words and quantities.
_SPOKEN_DIGIT = r"[\d공영일이삼사오육륙칠팔구]"
_SPOKEN_SEP = r"(?: ?(?:에|다시|[-.]) ?| {1,2})?"
_DOT = r"(?:\.| ?(?:점|쩜|닷) ?)"
_DOMAIN = (r"[A-Za-z0-9-]{1,63}(?:" + _DOT + r"[A-Za-z0-9-]{1,63}){0,3}"
           + _DOT + r"[A-Za-z]{2,24}(?![A-Za-z0-9-])")

_CONTACT = re.compile(
    # A top-level domain never starts with a digit, unlike RPE notation such as 100kg@8.5.
    # The lookahead covers the same notation when the next sentence follows without a space.
    r"[\w.+-]{1,64}(?:@|%40)(?!(?i:rpe|rir)?\d{1,3}(?:\.\d{1,2})?(?:kg)?\.[가-힣])"
    r"[\w-]+(?:\.[\w-]+)*\.[^\W\d_][\w-]*"
    # 골뱅이 is also a food, so without a label it needs ASCII on both sides and a domain.
    r"|" + _WORD_START + r"[A-Za-z0-9._+-]{1,64}골뱅이" + _DOMAIN +
    r"|(?<=://)[^\s/@]+(?=@)"
    # Consumed and kept: JSON escapes, UUIDs (exercise and draft ids can contain phone-shaped
    # groups), dates (12-02 followed by 1830-1930 looks like a Seoul number), labelled barcodes,
    # and long decimals such as 123456.03333333333, which end like 033-3333-3333. Outside JSON a
    # short whole part needs a unit: "12.01012345678" can be item 12 of a list of numbers.
    r"|(?P<keep>\\(?:u[0-9a-fA-F]{4}|[nrt])"
    r"|(?<![0-9A-Za-z])[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}(?![0-9A-Za-z])"
    r"|(?<!\d)(?:19|20)\d{2}[-./] ?\d{1,2}[-./] ?\d{1,2}(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|1[0-2])[-./]02 (?=" + _HHMM + r" ?- ?" + _HHMM + r"(?!\d))"
    r"|(?:(?<![\d.])[1-9](?:\d{3,9}|\d{0,2}(?:,\d{3}){1,3})|(?<=\":) ?-?\d{1,3})\.\d{9,12}(?![\d.-])"
    r"|(?<![\d.])\d{1,3}\.\d{9,13}"
    r"(?=(?i: ?(?:[km]g|lbs?|kcal|[ckm]m|ml)|[gl])(?![A-Za-z])| ?(?:킬로|그램|칼로리|%))"
    r"|(?i:바코드|barcode|gtin)\W{0,5}\d{13}(?!\d))"
    # Resident/alien registration. Without a separator, the birth date and century digit must
    # agree, which spares long decimals, most 880 barcodes and most epoch milliseconds.
    r"|" + _NUMBER_START + r"\d{6}(?: ?- ?| )[1-8](?:\d{6}|\*{6})(?!\d)"
    r"|" + _NUMBER_START + r"(?<!\d\d\.)(?:(?!1[7-9])\d{2}" + _MMDD + r"[1256]"
    r"|[0-2]\d" + _MMDD + r"[3478])\d{6}(?!\d)"
    r"|" + _NUMBER_START + r"\d{2}-\d{2}-\d{6}-\d{2}(?![\d-])"  # driver's licence
    r"|" + _NUMBER_START + r"(?:(?:\+|00)82" + _SEP + r"\(?0?\)?(?:2|" + _AREA + r")"
    r"|0(?:(?<!\d\d[-/]0)2|" + _AREA + r")|82(?=[-\d])" + _SEP + r"1[016789])"
    + _SEP + r"\d{3,4}" + _SEP + r"\d{4}(?!\d)"
    r"|" + _NUMBER_START + r"[0공영][1일][0공영]" + _SPOKEN_SEP + _SPOKEN_DIGIT + r"{3,4}"
    + _SPOKEN_SEP + _SPOKEN_DIGIT + r"{4}(?!\d)"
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

# A spaced or spelled-out "@" is also effort notation or food, so these need an explicit label.
_EMAIL_FIELD = re.compile(
    r"(?:(?:이메일|메일)(?: ?주소)?|(?i:e-?mail(?:[ _-]?address)?))(?:" + _DELIM + r"|" + _LOOSE + r")"
    r"(?:\\*[\"'])?(?P<value>[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"
    r" ?(?:@|골뱅이|[(\[](?i:at)[)\]]) ?" + _DOMAIN + r")"
)

_HANDLE_FIELD = re.compile(
    r"(?:카카오톡|카톡|텔레그램|인스타(?:그램)?|(?i:kakao(?:talk)?|telegram|instagram))[ _-]?(?:아이디|(?i:id))"
    r"(?:" + _DELIM + r"|" + _LOOSE + r")(?:\\*[\"'])?" + _NOT_NULL +
    r"(?P<value>@?[A-Za-z][A-Za-z0-9_.-]+[A-Za-z0-9_])"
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

_SENSITIVE = (_CONTACT, _ID_FIELD, _EMAIL_FIELD, _HANDLE_FIELD, _SECRET_FIELD, _PERSON_FIELD, _NAME_FIELD)

# Tokens of standard JSON, plus the NaN and Infinity that Python writes. An unquoted marker is
# what this module leaves for a number in a list that is itself part of a string.
_JSON_OPEN = re.compile(r"(?P<mark>[\[{])")
_JSON_TOKEN = re.compile(
    r"[ \t\r\n]*(?:(?P<w>true|false|null|NaN|-?Infinity|" + re.escape(_REDACTED) + r")"
    r"|(?P<mark>[\[\]{},:])"
    r'|"(?P<s>[^"\\\x00-\x1f]*(?:\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*)"'
    r"|(?P<n>-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?))"
)
_JSON_VALUE = "[{snw"
# The source of one decoded character. Python joins a surrogate pair into one.
_JSON_CHARACTER = re.compile(
    r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.|[^\\]"
)
# How far an unquoted match can reach in a JSON string: up to an escaped line break or half an
# escape, and for a secret, which is ASCII, up to an escaped letter of another script.
_UNBROKEN = re.compile(r"(?:[^\\]|\\[^nrt])*")
_UNBROKEN_ASCII = re.compile(r"(?:[^\\]|\\(?!u(?!00))[^nrt])*")
_FRACTION = re.compile(r"\.0*[1-9]")

# For pieces of JSON: what precedes a numeric value, alone or in an array of numbers. The
# backslashes belong to the key's closing quote when the object is inside a JSON string.
_JSON_NUMBER = re.compile(r'(?<!\\)(\\*)"\s*:\s*(?:\[[\d\s,.eE+-]*)?\Z')


def _json_values(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int, str]]]:
    """Find the outermost complete JSON objects and arrays in a text, and the values in them.

    A value is the inside of a string ("s", keys included), a number ("n") or a nested object or
    array ("["). One pass with an explicit stack: the cost depends on length, not on depth.
    """
    documents, values, stack, expected, position = [], [], [], "", 0
    while True:
        token = (_JSON_TOKEN.match if stack else _JSON_OPEN.search)(text, position)
        kind = token and (token["mark"] or token.lastgroup)
        if stack and (not token or kind not in expected):
            stack = []  # Not JSON after all, although a part that was already closed still is.
            continue
        if not token:
            break
        position = token.end()
        if kind in "[{":
            stack.append((token.start("mark"), kind))
            expected = "s}" if kind == "{" else _JSON_VALUE + "]"
        elif kind == ":":
            expected = _JSON_VALUE
        elif kind == ",":
            expected = "s" if stack[-1][1] == "{" else _JSON_VALUE
        elif kind == "s" and expected[0] == "s":
            values.append((*token.span("s"), "s"))
            expected = ":"
        else:
            if kind in "]}":
                start, _ = stack.pop()
                values.append((start, position, "["))
                while documents and documents[-1][0] > start:
                    documents.pop()
                documents.append((start, position))
            elif kind != "w":
                values.append((*token.span(kind), kind))
            expected = ",}" if stack and stack[-1][1] == "{" else ",]"
    starts = [start for start, _ in documents]
    return documents, [value for value in sorted(values)
                       if (index := bisect_left(starts, value[0])) and value[1] <= documents[index - 1][1]]


def _marker(text: str, start: int, stop: int, floor: int = 0) -> str:
    """The marker, quoted if it replaces a number in a piece of JSON that starts after floor."""
    number = text[start:stop].isdigit() and _JSON_NUMBER.search(text, max(floor, start - 512), start)
    quote = number[1] + '"' if number else ""
    return quote + _REDACTED + quote


def _find_edits(text: str, nested: bool = False) -> list[tuple[int, int, str]] | None:
    """Replacements for every identifier, fitted so that complete JSON in the text stays valid.

    A match belongs to the JSON value it starts in: it ends there at the latest, and a number or
    array is replaced as a whole. JSON inside a JSON string is decoded, handled as a text of its
    own and escaped back; each level doubles the escapes, so there are few. None means that a
    nested text has no JSON in it.
    """
    documents, values = _json_values(text)
    if nested and not documents:
        return None
    edits, decoded = [], set()
    for begin, end, kind in values:
        raw = text[begin:end] if kind == "s" else ""
        if "[" in raw or "{" in raw:
            found = _find_edits(json.loads(f'"{raw}"'), nested=True)
            if found is not None:
                decoded.add(begin)
                source = [begin + char.start() for char in _JSON_CHARACTER.finditer(raw)] + [end]
                edits += [(source[start], source[stop], json.dumps(new)[1:-1]) for start, stop, new in found]

    starts = [start for start, _ in documents]
    begins = [value[0] for value in values]
    plain = _DIGIT_JOINER.sub(r"\1-\2", text.translate(_LOOKALIKES))
    for pattern in _SENSITIVE:
        group = "value" if "value" in pattern.groupindex else 0
        quotable = "q" in pattern.groupindex
        # A quoted value, such as a key block, spans the line breaks that were escapes before.
        folded = plain.replace("\n", "\r") if nested and quotable else plain
        position = 0
        while match := pattern.search(folded, position):
            origin, position = match.start(), match.end()
            if match.lastgroup == "keep":
                continue
            start, stop = match.span(group)
            index = bisect_left(starts, start) - 1
            if index < 0 or start >= documents[index][1]:
                # Prose. "ab[12]cd" is one password, but a match cannot end halfway a document.
                first, last = documents[bisect_left(starts, stop) - 1] if documents else (0, 0)
                if start <= first < stop < last:
                    stop = first if start < first and text.find('"', first, last) >= 0 else last
                    position = max(stop, origin + 1)
                edits.append((start, stop, _marker(text, start, stop)))
                continue

            slot = bisect_right(begins, start) - 1
            begin, end, kind = values[slot] if slot >= 0 else (0, 0, "")
            if start > end or (kind == "[" and start > begin):
                position = origin + 1  # Punctuation or a literal such as NaN
                continue
            if begin in decoded and origin >= begin:
                position = max(end, origin + 1)
                continue
            limit = end
            if kind == "s" and not (quotable and match["q"]):
                unbroken = _UNBROKEN_ASCII if pattern is _SECRET_FIELD else _UNBROKEN
                limit = min(end, unbroken.match(text, start, stop).end())
            if stop > limit:
                match = pattern.match(folded, origin, limit)
                if not match:
                    position = origin + 1
                    continue
                start, stop = match.span(group)
                position = match.end()
            if kind == "s":
                before = text[begin:start]
                start += (len(before) - len(before.rstrip("\\"))) % 2  # The b of an escaped \b
                edits.append((start, stop, _marker(text, start, stop, begin)))
            elif pattern is not _CONTACT or not _FRACTION.search(text, begin, end):
                # A list of bare numbers in a string is as likely prose, so it gets no quotes.
                first, last = documents[index]
                quote = "" if nested and text.find('"', first, last) < 0 else '"'
                edits.append((begin, end, quote + _REDACTED + quote))
    return edits


def _redact_once(text: str) -> str:
    visible = _INVISIBLE_GAP.sub(r" \1", text)
    edits = _find_edits(visible)
    if not _INVISIBLE.isdisjoint(visible):
        # Search again without them. The first pass still counts: removal can join a label to
        # the word before it.
        kept = [index for index, char in enumerate(visible) if char not in _INVISIBLE]
        edits += [(kept[start], kept[stop - 1] + 1, new)
                  for start, stop, new in _find_edits("".join(visible[index] for index in kept))]
    if not edits:
        return text
    parts, end = [], 0
    for start, stop, new in sorted(edits):
        if start >= end:
            parts += [text[end:start], new]
        end = max(end, stop)
    return "".join(parts) + text[end:]


def redact_identifiers(text: str) -> str:
    """Remove contact details, Korean identifiers, secrets and explicitly labelled names.

    Unlabelled names, addresses and spelled-out digits other than a 010 number are out of
    scope: they cannot be told apart from exercise, food and quantity text without guessing.
    Complete JSON objects and arrays in the text stay valid.
    """
    # A marker can complete a match, as in "password=[1234, 5678]cd" or with one label inside
    # another. Repeat until nothing changes, which normally takes one confirming pass.
    for _ in range(4):
        before, text = text, _redact_once(text)
        if text == before:
            break
    return text
