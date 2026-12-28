"""Boundaries between explicit contact details and training data. Every contact is invented:
reserved domains, and 010-1xxx numbers, a block Korea does not assign to subscribers."""
import json
import time

import pytest

from engines.log_redaction import redact_identifiers, sanitize_dev_log_payload

MARK = "[REDACTED]"

REDACTED = [
    # Typographic separators, including the Korean vowel key that is often typed as a dash
    ("010·1234·5678 벤치 60kg", f"{MARK} 벤치 60kg"),
    ("010ㆍ1234ㆍ5678", MARK),
    ("010 • 1234 • 5678", MARK),
    ("010ㅡ1234ㅡ5678로 문자", f"{MARK}로 문자"),
    ("０１０・１２３４・５６７８ 스쿼트 ５회", f"{MARK} 스쿼트 ５회"),
    ("02·123·4567", MARK),
    ("010﹣1234﹣5678", MARK),
    ("hong﹫example.org 확인", f"{MARK} 확인"),
    ("성명∶ 홍길동, 벤치 60kg", f"성명∶ {MARK}, 벤치 60kg"),
    # Loose spacing around a mobile number
    ("010. 1234. 5678 스쿼트 5회", f"{MARK} 스쿼트 5회"),
    ("010  1234  5678", MARK),
    # Invisible characters left by copy and paste
    ("010\u200b-1234\u2060-5678 벤치 60kg", f"{MARK} 벤치 60kg"),
    ("010\u00ad1234\u00ad5678", MARK),
    ("hong\u200b@\u200bexample.org", MARK),
    ("성명: 홍\u200b길동, 런지 10회", f"성명: {MARK}, 런지 10회"),
    ("\u202d010-1234-5678\u202c 5회", f"\u202d{MARK}\u202c 5회"),
    ("5\u200b010-1234-5678", f"5\u200b{MARK}"),
    ("벤치\u200b성명: 홍길동", f"벤치\u200b성명: {MARK}"),
    ("010\u200b\u20601234\u200b\u20605678", MARK),
    # Numbers the way they are read aloud
    ("제 번호는 공일공 일이삼사 오육칠팔이에요 벤치 60kg", f"제 번호는 {MARK}이에요 벤치 60kg"),
    ("공일공-1234-5678", MARK),
    ("영일영 1234 5678", MARK),
    ("010에 1234에 5678로 문자", f"{MARK}로 문자"),
    ("010 다시 1234 다시 5678, 3세트", f"{MARK}, 3세트"),
    # Email addresses with spaces or a spelled-out sign
    ("이메일: hong @ example.org, 벤치 60kg", f"이메일: {MARK}, 벤치 60kg"),
    ("메일 주소는 hong ＠ example．org 입니다", f"메일 주소는 {MARK} 입니다"),
    ("메일은 hong 골뱅이 example 점 org 이에요", f"메일은 {MARK} 이에요"),
    ("메일은 hong @ example.org. Bench 60kg", f"메일은 {MARK}. Bench 60kg"),
    ("Email: hong (at) mail.example.org", f"Email: {MARK}"),
    ("hong골뱅이example.org로 보내줘", f"{MARK}로 보내줘"),
    ('{"email": "hong @ example.org", "sets": 3}', f'{{"email": "{MARK}", "sets": 3}}'),
    # Messenger accounts behind an explicit label
    ("카톡 아이디는 synth_user1 이에요. 런지 10회", f"카톡 아이디는 {MARK} 이에요. 런지 10회"),
    ("카카오톡 ID: synth.user, 벤치 60kg", f"카카오톡 ID: {MARK}, 벤치 60kg"),
    ("인스타 아이디 @synth_user 스쿼트 5회", f"인스타 아이디 {MARK} 스쿼트 5회"),
    ("텔레그램 아이디：ｓｙｎｔｈ＿ｕｓｅｒ", f"텔레그램 아이디：{MARK}"),
    ("카톡 아이디는 synth-user.", f"카톡 아이디는 {MARK}."),
    ('{"kakaoId": "synth_user", "reps": 5}', f'{{"kakaoId": "{MARK}", "reps": 5}}'),
    # A Seoul number next to something date-like is still a number
    ("3.02-123-4567", f"3.{MARK}"),
    ("1. 02 123 4567", f"1. {MARK}"),
    ("12.01012345678", f"12.{MARK}"),
]

PRESERVED = [
    # Dates followed by a time range. "02 1830-1930" alone looks like a Seoul number.
    "12.02 1830-1930 하체",
    "3/02 0600-0700 스쿼트 100kg",
    "3.02 1830–1930 벤치 60kg",
    "12·02 1830ㅡ1930 등",
    "2026·12·29 18:30 기록",
    # The new separators between quantities
    "벤치 60·70·80kg 5·5·3회",
    "10ㅡ12회 3세트, 휴식 60ㅡ90초",
    "볼륨 1200·1350·1500kg, 열량 2100·2200kcal",
    # Invisible characters outside a contact stay where they are
    "벤치 60\u200bkg 5\u200b회",
    "🏋️\u200d♀️ 스쿼트 100kg 5회",
    "2026.12.02\u200b1830-1930 하체",
    "2026.12.02\u200b\u20601830-1930 하체",
    # Spoken numbers that are not a mobile number
    "공일공 프로그램 5회 3세트",
    "일공공 킬로 오회 삼세트",
    "010 세트 후 1234 kcal, 5678 걸음",
    # 전번 also means "last time", so it cannot serve as a phone label
    "전번 102.5kg 5회, 이번 105kg 3회",
    # 골뱅이 is a food, and @ is effort notation
    "골뱅이 200g 330kcal",
    "메일 알림 후 골뱅이 200g",
    "골뱅이무침 1인분, 매운골뱅이 100g",
    "스쿼트 100kg @ 8.5, 90kg @ RPE8",
    "bench 60kg @ rpe8.next set 50kg",
    "메일 기록: 100kg @ 8.5",
    # Messenger words without an account
    "카톡 아이디 없음, 벤치 60kg",
    "카톡으로 공유한 5x5 루틴",
    "인스타에서 본 desk-" "push-up 10회",
    '{"kakao_id": null, "telegram_id": "", "sets": 3}',
    # Exercise identifiers
    "exercise_id=ex_0012, exercise_id=incline-db-press-30",
    "운동 아이디: bench_press, 5회",
]


@pytest.mark.parametrize("text,expected", REDACTED)
def test_explicit_contact_is_removed_and_the_rest_is_untouched(text, expected):
    assert redact_identifiers(text) == expected
    assert redact_identifiers(expected) == expected


@pytest.mark.parametrize("text", PRESERVED)
def test_training_text_is_preserved(text):
    assert redact_identifiers(text) == text


def test_unrounded_training_volume_is_not_a_phone_number():
    # 123456 + 1/30 prints as 123456.03333333333, whose decimals have the shape 033-3333-3333.
    volumes = [base + step / 60 for base in (87, 1230, 12345, 123456, 1234567) for step in range(60)]
    texts = [f"총 볼륨 {v}kg" for v in volumes] + [f"총 볼륨 {v:,}kg" for v in volumes]
    assert [text for text in texts if redact_identifiers(text) != text] == []
    payload = json.dumps({"volumes": volumes})
    assert redact_identifiers(payload) == payload


def test_rounded_json_number_is_not_a_phone_number():
    payload = json.dumps({"protein_g": round(33 + 1 / 30, 10), "ratio": round(1 / 30, 10), "sets": 3})
    assert redact_identifiers(payload) == payload


def test_numeric_contact_in_nested_json_keeps_both_levels_valid():
    inner = json.dumps({"phoneNumber": 1012345678, "reps": 5})
    outer = redact_identifiers(json.dumps({"body": inner}))
    assert json.loads(json.loads(outer)["body"]) == {"phoneNumber": MARK, "reps": 5}
    assert redact_identifiers(outer) == outer


@pytest.mark.parametrize("count", [1, 3, 30])
def test_numeric_contacts_in_a_json_array_keep_it_valid(count):
    source = {"contacts": [821012345678] * count, "weights": [60, 62.5, 65], "sets": 3}
    once = redact_identifiers(json.dumps(source))
    assert json.loads(once) == {**source, "contacts": [MARK] * count}
    assert redact_identifiers(once) == once


def test_a_number_inside_a_json_string_gets_no_extra_quotes():
    source = {"note": "[60, 821012345678, 70]"}
    assert json.loads(redact_identifiers(json.dumps(source))) == {"note": f"[60, {MARK}, 70]"}


def test_mixed_payload_loses_only_the_contacts():
    source = {
        "note": "제 번호는 010ㅡ1234ㅡ5678, 메일은 hong 골뱅이 example.org",
        "date": "2026-12-29", "time": "18:30-19:30", "exercise_id": "ex_0012",
        "sets": [{"weight_kg": 62.5, "reps": 5}, {"weight_kg": 65, "reps": 3}],
        "food": "골뱅이 200g", "calories": 330, "supplement": "오메가3 1000mg 1일 2회",
    }
    once = redact_identifiers(json.dumps(source, ensure_ascii=False))
    assert json.loads(once) == {**source, "note": f"제 번호는 {MARK}, 메일은 {MARK}"}
    assert redact_identifiers(once) == once


def test_an_escaped_newline_does_not_hide_a_contact():
    lines = ["hong골뱅이example.org", "010ㅡ1234ㅡ5678", "공일공 1234 5678", "카톡 아이디는 synth_user", "벤치 60kg"]
    once = redact_identifiers(json.dumps({"note": "\n".join(["연락", *lines])}, ensure_ascii=False))
    assert json.loads(once) == {"note": f"연락\n{MARK}\n{MARK}\n{MARK}\n카톡 아이디는 {MARK}\n벤치 60kg"}
    assert redact_identifiers(once) == once


def test_debug_log_values_get_the_same_treatment():
    assert sanitize_dev_log_payload({
        "event": "routine_generation_quality",
        "fallback_reason": "카톡 아이디는 synth_user1",
        "schema_validation_field_names": ["sets", "010·1234·5678"],
        "candidate_count": 12,
        "note": "010·1234·5678",
    }) == {
        "event": "routine_generation_quality",
        "fallback_reason": f"카톡 아이디는 {MARK}",
        "schema_validation_field_names": ["sets", MARK],
        "candidate_count": 12,
    }


@pytest.mark.parametrize("text", [
    "\u200b" * 32000,
    "0\u200b1" * 10000,
    "1·" * 16000,
    "010 " * 8000,
    "공일공" * 10000,
    "메일 " * 10000,
    "메일 " + "a" * 32000,
    "메일 a@" + "a." * 16000,
    "a골뱅이" * 8000,
    "카톡 아이디 " + "a." * 16000,
    "카톡 아이디 " * 4000,
    "12." + "3" * 32000,
    '{"contacts": [' + "821012345678, " * 2300 + "1]}",
    '\\"' * 16000,
], ids=["invisible", "invisible-digits", "joiners", "prefix", "spoken-prefix", "email-label", "email-local",
        "email-domain", "spelled-email", "handle", "handle-label", "decimals", "json-array", "escapes"])
def test_hostile_input_is_processed_in_bounded_time(text):
    started = time.perf_counter()
    redact_identifiers(text)
    assert time.perf_counter() - started < 2
