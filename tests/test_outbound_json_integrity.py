"""Complete JSON in outbound text stays valid, and only the contacts in it change.

Every contact is invented: reserved domains, and 010-1xxx numbers, which Korea does not assign.
Results are compared as text, so a changed space, escape or number fails as well as broken JSON.
"""
import json
import random
import time

import pytest

from engines.log_redaction import redact_identifiers

MARK = "[REDACTED]"
PHONE = 821012345678
BIRTH = 9001011234567

STYLES = {
    "default": {},
    "compact": {"ensure_ascii": False, "separators": (",", ":")},
    "compact-ascii": {"separators": (",", ":")},
    "indented": {"ensure_ascii": False, "indent": 2},
}

# name: (source, expected)
CASES = {
    # Arrays without a key, with mixed types, and longer than any fixed look-back
    "top-level-mixed": (
        ["벤치 60kg", PHONE, None, True, 62.5, {"reps": 5}, [BIRTH, "x"], "010-1234-5678"],
        ["벤치 60kg", MARK, None, True, 62.5, {"reps": 5}, [MARK, "x"], MARK]),
    "keyed-mixed": (
        {"contacts": ["벤치", PHONE, None, {"n": PHONE}, 5]}, {"contacts": ["벤치", MARK, None, {"n": MARK}, 5]}),
    "long-array": (
        {"values": [60, 62.5] * 400 + [PHONE] + [70] * 400}, {"values": [60, 62.5] * 400 + [MARK] + [70] * 400}),
    "long-mixed-array": (
        ["세트", 60] * 400 + [PHONE, 5], ["세트", 60] * 400 + [MARK, 5]),
    "nested-arrays": ({"a": [[60, PHONE], [[BIRTH]], []]}, {"a": [[60, MARK], [[MARK]], []]}),
    # A contact inside the digits of a fraction is a measurement
    "fractions": (
        {"v": [33.0333333333, 0.0212345678, 1.01012345678, 8210.12345678, 82101234.5678, 1.9001011234567]},) * 2,
    "fractions-and-contact": (
        [33.0333333333, "x", PHONE, -1.0333333333], [33.0333333333, "x", MARK, -1.0333333333]),
    # A whole number written as a float is still an identifier, and so is a labelled number
    "whole-floats": ({"c": [float(PHONE), float(BIRTH)], "w": 60.0}, {"c": [MARK, MARK], "w": 60.0}),
    "labelled-floats": (
        {"phone": 1012345678.0, "pw": 1234.5, "account_no": 1.012345678e+22, "reps": 5},
        {"phone": MARK, "pw": MARK, "account_no": MARK, "reps": 5}),
    "negative": ({"n": -PHONE, "delta": -2.5}, {"n": MARK, "delta": -2.5}),
    # The value of a label ends with the JSON value
    "secret-then-siblings": (
        [{"password": 12345678}, 62.5, 8, {"a": {"password": 12345678}}, [5]],
        [{"password": MARK}, 62.5, 8, {"a": {"password": MARK}}, [5]]),
    "empty-secret": ({"a": [[{"password": []}]], "sets": 3},) * 2,
    "not-a-number": ({"user_name": float("nan"), "secret": float("-inf"), "sets": 3},) * 2,
    "url-then-email": (
        {"url": "http://app.test", "email": "hong@example.org", "reps": 5},
        {"url": "http://app.test", "email": MARK, "reps": 5}),
    "open-apostrophe": (
        {"note": "password='synth-1234", "weights": [60, 70], "coach": "it's 5x5"},
        {"note": f"password='{MARK}", "weights": [60, 70], "coach": "it's 5x5"}),
    # Escapes next to a contact are neither split nor swallowed
    "quote-after-secret": (
        {"note": 'pw: synth-1234"라고 저장', "reps": 5}, {"note": f'pw: {MARK}"라고 저장', "reps": 5}),
    "quote-in-secret": ({"password": 'synth"12\\', "reps": 5}, {"password": MARK, "reps": 5}),
    "line-after-secret": (
        {"note": "password: synth-1234\nBench 60kg"}, {"note": f"password: {MARK}\nBench 60kg"}),
    "word-after-secret": (
        {"note": "password: synth-1234이고 벤치 60kg"}, {"note": f"password: {MARK}이고 벤치 60kg"}),
    "control-escapes": (
        {"note": "\bhong@example.org\f010-1234-5678"}, {"note": f"\b{MARK}\f{MARK}"}),
    "backslash-before-contact": (
        {"note": "C:\\hong@example.org"}, {"note": f"C:\\{MARK}"}),
    "string-that-starts-with-a-colon": (
        {"note": ": 821012345678 벤치", "a": [": [5, 821012345678"]}, {"note": f": {MARK} 벤치", "a": [f": [5, {MARK}"]}),
    "escapes-in-a-url-login": (
        {"url": "http://사용자:synthetic@127.0.0.1"}, {"url": f"http://{MARK}@127.0.0.1"}),
    # Text around JSON inside a string
    "text-around-inner-json": (
        {"note": '🏋️ 기록 {"n": 821012345678, "w": 60} 010-1234-5678 끝'},
        {"note": f'🏋️ 기록 {{"n": "{MARK}", "w": 60}} {MARK} 끝'}),
    "quoted-lines-before-inner-json": (
        {"note": "private_key='AAAA\nBBBB' [1]\n이름: 김하은"}, {"note": f"private_key='{MARK}' [1]\n이름: {MARK}"}),
    "contact-as-key": ({"821012345678": 3, "sets": 5}, {MARK: 3, "sets": 5}),
}


def _wrap(value, style, depth):
    text = json.dumps(value, **style)
    for _ in range(depth):
        text = json.dumps({"body": text, "sets": 3}, **style)
    return text


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("name", CASES)
def test_only_the_contact_changes_at_any_nesting(name, depth):
    source, expected = CASES[name]
    wrong = {}
    for style, options in STYLES.items():
        once = redact_identifiers(_wrap(source, options, depth))
        if once != _wrap(expected, options, depth) or redact_identifiers(once) != once:
            wrong[style] = once[:300]
    assert wrong == {}


@pytest.mark.parametrize("source,expected", [
    ([PHONE], [MARK]),
    ([60, PHONE, 62.5], [60, MARK, 62.5]),
    ([60] * 600 + [PHONE], [60] * 600 + [MARK]),
    ([33.0333333333, 60], [33.0333333333, 60]),
    ([[33.0333333333], [PHONE]], [[33.0333333333], [MARK]]),
], ids=["single", "short", "long", "fraction", "nested"])
def test_top_level_array_of_numbers(source, expected):
    for options in STYLES.values():
        once = redact_identifiers(json.dumps(source, **options))
        assert once == json.dumps(expected, **options)
        assert redact_identifiers(once) == once


@pytest.mark.parametrize("separators", [(", ", ": "), (",", ":")], ids=["spaced", "compact"])
def test_an_array_of_labelled_secrets_is_replaced_as_a_whole(separators):
    once = redact_identifiers(json.dumps({"password": [12345678, 1234], "sets": 3}, separators=separators))
    assert once == json.dumps({"password": MARK, "sets": 3}, separators=separators)
    assert redact_identifiers(once) == once


def test_a_bare_list_in_a_string_is_prose_but_keeps_its_fractions():
    text = json.dumps({"note": "[33.0333333333, 821012345678, 60]", "sets": 3})
    once = redact_identifiers(text)
    assert once == json.dumps({"note": f"[33.0333333333, {MARK}, 60]", "sets": 3})
    assert redact_identifiers(once) == once


def test_json_inside_a_prompt():
    record = {"contact": PHONE, "list": ["벤치", PHONE], "ratio": 33.0333333333}
    clean = {"contact": MARK, "list": ["벤치", MARK], "ratio": 33.0333333333}
    prompt = '[기록] 5" 원판, [1) 참고] {{메모}}\n%s\n%s\n세트 [60, 70]을 요약해줘. 연락 010-1234-5678'
    once = redact_identifiers(prompt % ((json.dumps(record),) * 2))
    assert once == (prompt % ((json.dumps(clean),) * 2)).replace("010-1234-5678", MARK)
    assert redact_identifiers(once) == once


def test_formatting_of_everything_else_is_kept():
    text = '{ "sets":3 ,\t"w":[ 60,62.50 , 1e2, -0.0 ],\r\n "s":"\\u00e9\\/\\b\\"[1]\\" {}" , "c": %s }\n'
    assert redact_identifiers(text % "0") == text % "0"
    assert redact_identifiers(text % PHONE) == text % f'"{MARK}"'


def test_invisible_characters_do_not_shift_a_json_edit():
    source = {"\u200bnote": "010\u200b-1234\u200b-5678 🏋️\u200d♀️", "c": [PHONE, 33.0333333333], "sets": 3}
    expected = {"\u200bnote": f"{MARK} 🏋️\u200d♀️", "c": [MARK, 33.0333333333], "sets": 3}
    once = redact_identifiers(json.dumps(source, ensure_ascii=False))
    assert once == json.dumps(expected, ensure_ascii=False)
    assert redact_identifiers(once) == once


@pytest.mark.parametrize("text,expected", [
    # Brackets inside a password do not shield any part of it
    ("password=ab[12]cd!x 벤치 60kg", f"password={MARK} 벤치 60kg"),
    ("password=[12]cd!x 벤치 60kg", f"password={MARK} 벤치 60kg"),
    ("password: [1234, 5678] 벤치", f"password: {MARK} 벤치"),
    ("password=[1234, 5678]cd!x 벤치", f"password={MARK} 벤치"),
    ('password="{"n": 5}cd!x" 벤치', f'password="{MARK}" 벤치'),
    ('{"note": "password=ab[12]cd!x 벤치"}', f'{{"note": "password={MARK} 벤치"}}'),
    # but JSON that follows one is left alone
    ('secret=synth1234{"reps":5}', f'secret={MARK}{{"reps":5}}'),
    # Pieces of JSON, such as a truncated answer
    ('"phone": 1012345678, "reps": 5', f'"phone": "{MARK}", "reps": 5'),
    ('{"phones": [821012345678, 5], "reps": [5', f'{{"phones": ["{MARK}", 5], "reps": [5'),
    # A measurement in prose needs its unit; a numbered list of contacts looks the same without one
    ("볼륨 33.0333333333kg, 12.0333333333 kg", None),
    ("단백질 1.0212345678g, 비율 8.0312345678%, 3.0333333333킬로", None),
    ("12.01012345678 벤치", f"12.{MARK} 벤치"),
    ("1.01012345678 gildong", f"1.{MARK} gildong"),
    ("1.01012345678, 2.01012345678, 60kg", f"1.{MARK}, 2.{MARK}, 60kg"),
])
def test_text_that_is_not_complete_json(text, expected):
    expected = text if expected is None else expected
    assert redact_identifiers(text) == expected
    assert redact_identifiers(expected) == expected


def test_truncated_inner_json_never_breaks_the_outer_document():
    # The quote style is read from the text before the number. Slide that text past any window.
    for gap in range(480, 540):
        outer = redact_identifiers(json.dumps({"body": '"w": [' + " " * gap + str(PHONE)}))
        assert str(PHONE) not in json.loads(outer)["body"]


SAFE = [60, 62.5, -5, 0, 1e-7, 33.0333333333, 1.01012345678, 123456.03333333333, None, True, "", "벤치 60kg",
        "C:\\", '5" 원판\n다음', "[60, 70]", "it's", "a, b} ]", "2026-12-29 18:30"]
SENSITIVE = [(PHONE, MARK), (float(PHONE), MARK), (BIRTH, MARK), ("010-1234-5678", MARK),
             ('"010-1234-5678"\n벤치', f'"{MARK}"\n벤치'), ("hong@example.org", MARK), ("\\hong@example.org", f"\\{MARK}")]


def _generate(rng, style, depth):
    """A random JSON value and the same value with its contacts replaced."""
    shape = rng.choice(["scalar", "list", "dict", "string"]) if depth else "scalar"
    if shape == "scalar":
        value = rng.choice(SAFE)
        return rng.choice(SENSITIVE) if rng.random() < 0.4 else (value, value)
    if shape == "list":
        pairs = [_generate(rng, style, depth - 1) for _ in range(rng.randrange(5))]
        return [source for source, _ in pairs], [clean for _, clean in pairs]
    pairs = {f"k{index}": _generate(rng, style, depth - 1) for index in range(rng.randrange(1, 5))}
    if rng.random() < 0.3:
        pairs[rng.choice(["phoneNumber", "password"])] = rng.choice([1012345678, 1012345678.0, "synth-1234"]), MARK
    result = tuple({key: pair[side] for key, pair in pairs.items()} for side in (0, 1))
    return tuple(json.dumps(side, **style) for side in result) if shape == "string" else result


def test_random_documents_lose_only_their_contacts():
    rng = random.Random(1228)
    wrong = []
    for _ in range(600):
        style = rng.choice(list(STYLES.values()))
        source, expected = ([part] for part in _generate(rng, style, 5))
        once = redact_identifiers(json.dumps(source + ["끝"], **style))
        if once != json.dumps(expected + ["끝"], **style) or redact_identifiers(once) != once:
            wrong.append(json.dumps(source, **style)[:200])
    assert (len(wrong), wrong[:3]) == (0, [])


FRAGMENTS = [
    "password=", "pw: ", "password='", 'password="', "암호: ", "synth-1234", "user_name=", "성명: 홍길동", '"phone": ',
    '{"a": [1', '{"n": 821012345678}', "[60, 70]", "]}", ",", ":", '"', "'", "\\", "\n", "\b", "“", "”", "\u200b",
    "http://", "@", "5회", "🏋️", "33.0333333333", " 010-1234-5678 ", " hong@example.org ", " 821012345678 "]


def _shape(value):
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    return [_shape(item) for item in value] if isinstance(value, list) else "" if isinstance(value, str) else value


@pytest.mark.parametrize("seed", [20261229, 1, 2])
def test_no_combination_of_labels_quotes_and_escapes_breaks_a_document(seed):
    rng = random.Random(seed)
    wrong = []
    for _ in range(1000):
        words = ["".join(rng.choices(FRAGMENTS, k=rng.randrange(6))) for _ in range(4)]
        source = [words[0], 62.5, {"password": words[1], "reps": 5, "note": words[2]}, [words[3], 33.0333333333], None]
        depth, style = rng.randrange(3), rng.choice(list(STYLES.values()))
        text = json.dumps(source, **style)
        for _ in range(depth):
            text = json.dumps([text, 7], **style)
        try:
            once = redact_identifiers(text)
            assert redact_identifiers(once) == once
            result = json.loads(once)
            for _ in range(depth):
                assert result[1] == 7
                result = json.loads(result[0])
            left = json.dumps(result)
            assert _shape(result) == _shape(source)
            assert "1234-5678" not in left and "hong@example" not in left and "1012345678" not in left
        except (AssertionError, ValueError):
            wrong.append((depth, words))
    assert (len(wrong), wrong[:3]) == (0, [])


def _deep(text, depth):
    for _ in range(depth):
        text = json.dumps([text])
    return text


@pytest.mark.parametrize("text", [
    "[" * 32000,
    "[" * 16000 + "]" * 16000,
    '["' * 16000,
    '["\\"' * 8000,
    '["' + "\\\\" * 15000,
    "[" + " " * 32000,
    '{"a":' * 5000 + "821012345678" + "}" * 5000,
    "[" + "821012345678," * 2400 + "1]",
    "[" + '"[1]",' * 5300 + "1]",
    json.dumps(["[821012345678]"] * 1800),
    json.dumps([json.dumps(["x"] + [PHONE] * 2200)]),
    _deep("010-1234-5678", 11),
    json.dumps(["password='x"] * 2100),
    json.dumps(["http://a"] * 2600, separators=(",", ":")),
    json.dumps(["010-1234-5678 \\" * 1900]),
    json.dumps([{"password": float("nan")}] * 1500),
], ids=["open", "nested", "open-string", "open-escape", "backslashes", "spaces", "objects", "contacts", "inner-lists",
        "inner-contacts", "inner-array", "deep-strings", "apostrophes", "urls", "one-string", "literals"])
def test_hostile_json_is_processed_in_bounded_time_without_an_error(text):
    started = time.perf_counter()
    once = redact_identifiers(text)
    assert time.perf_counter() - started < 2
    assert "1012345678" not in once and "1234-5678" not in once
