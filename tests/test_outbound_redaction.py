"""Outbound data minimisation. Every person, number and credential below is synthetic."""
import json
import time
from unittest.mock import Mock

import httpx
import pytest

from engines.log_redaction import redact_identifiers, sanitize_dev_log_payload
from engines.openai_runtime import OpenAIChat, settings_for

MARK = "[REDACTED]"
FAKE = "Synthetic0" * 4
FAKE_JWT = ".".join(["eyJ" + "c3ludGhldGlj", "eyJ" + "cGF5bG9hZA", "c2lnbmF0dXJl"])

REDACTED = [
    # Phone numbers
    ("전화 070-1234-5678 벤치 60kg", f"전화 {MARK} 벤치 60kg"),
    ("0507-1234-5678로 문자", f"{MARK}로 문자"),
    ("050712345678", MARK),
    ("02)123-4567", MARK),
    ("(02) 123-4567", f"({MARK}"),
    ("010 - 1234 - 5678", MARK),
    ("+82 (0)10-1234-5678", MARK),
    ("82-10-1234-5678", MARK),
    ("0082 10 1234 5678", MARK),
    ("０１０－１２３４－５６７８ 스쿼트 ５회", f"{MARK} 스쿼트 ５회"),
    ("010–1234–5678", MARK),
    ("연락 (010)-1234-5678 벤치 60kg", f"연락 ({MARK} 벤치 60kg"),
    ("2026.12.02 010-1234-5678", f"2026.12.02 {MARK}"),
    # Email and URL credentials
    ("메일 hong＠example.org 확인", f"메일 {MARK} 확인"),
    ("https://app.test/?email=hong%40example.org", f"https://app.test/?email={MARK}"),
    ("http://user:synthetic@127.0.0.1:11434", f"http://{MARK}@127.0.0.1:11434"),
    # Korean identifiers
    ("900101 - 1234567", MARK),
    ("9001011234567", MARK),
    ("900101-1******", MARK),
    ("면허 11-12-345678-90", f"면허 {MARK}"),
    ("여권번호는 M12345678 입니다", f"여권번호는 {MARK} 입니다"),
    ("계좌번호: 국민 110-234-567890", f"계좌번호: 국민 {MARK}"),
    ("계좌번호: KB국민 123456-78-901234", f"계좌번호: KB국민 {MARK}"),
    ("계좌번호는 국민 123456 78 901234 입금", f"계좌번호는 국민 {MARK} 입금"),
    ("카드번호 1234 5678 9012 3456 벤치 60kg", f"카드번호 {MARK} 벤치 60kg"),
    # Secrets
    ("ID: gildong / PW: synth-1234", f"ID: gildong / PW: {MARK}"),
    ("비밀번호는synth-1234", f"비밀번호는{MARK}"),
    ('{"password": 12345678, "sets": 3}', f'{{"password": "{MARK}", "sets": 3}}'),
    (f"https://app.test/cb?key%3Dsk-{FAKE}", f"https://app.test/cb?key%3D{MARK}"),
    (f"Bearer {FAKE_JWT}", MARK),
    (f"토큰은 {FAKE_JWT} 5회", f"토큰은 {MARK} 5회"),
    ("Authorization: Basic c3ludGhldGlj", f"Authorization: {MARK}"),
    (f"OPENAI_API_KEY=sk-{FAKE}", f"OPENAI_API_KEY={MARK}"),
    (f"ghp_{FAKE}", MARK),
    ("비밀번호는 synth-1234 벤치 60kg", f"비밀번호는 {MARK} 벤치 60kg"),
    ("password='synthetic pass phrase' sets=3", f"password='{MARK}' sets=3"),
    # Names behind an explicit person label
    ("성명: 홍길동, 벤치 60kg", f"성명: {MARK}, 벤치 60kg"),
    ("성명：홍길동", f"성명：{MARK}"),
    ("성명: 남궁 민수 스쿼트", f"성명: {MARK} 스쿼트"),
    ("성명: 홍 길동님", f"성명: {MARK}님"),
    ("제 이름은 남궁 민수입니다", f"제 이름은 {MARK}입니다"),
    ("회원 이름은 홍길동입니다", f"회원 이름은 {MARK}입니다"),
    ("1) 이름: 김하은", f"1) 이름: {MARK}"),
    ("[회원정보] 이름: 홍길동, 벤치 60kg 5회", f"[회원정보] 이름: {MARK}, 벤치 60kg 5회"),
    ("이름: 홍길동 80kg", f"이름: {MARK} 80kg"),
    ("회원명=남궁민수", f"회원명={MARK}"),
    ("제 이름은 홍길동이고 스쿼트 100kg 5회", f"제 이름은 {MARK}이고 스쿼트 100kg 5회"),
    ("내 이름은 김하은", f"내 이름은 {MARK}"),
    ("이름: 김하은\n벤치 5회", f"이름: {MARK}\n벤치 5회"),
    ("이름은 홍길동입니다. 런지 10회", f"이름은 {MARK}입니다. 런지 10회"),
    ("user_name=gildong requested", f"user_name={MARK} requested"),
    ("My name is Gildong Hong, bench 60kg", f"My name is {MARK}, bench 60kg"),
]

PRESERVED = [
    # Quantities, dates, clock times and training notation
    "벤치 62.5kg 5회 3세트, 휴식 90초",
    "2026-12-29 18:30 기록, 2026.12.29 수정",
    "0500 1230 1830에 식사",
    "닭가슴살 200g 330kcal, 물 1,500ml",
    "총 666.6666666666666kcal, 단백질 333.3333333333333g",
    "createdAt=1767012345678",
    "스쿼트 100kg@8.5, 5x5@RPE8.5",
    "스쿼트 100kg@RPE8.다음 세트 90kg",
    "2026-12-02 1830-1930 벤치 60kg",
    "2026. 12. 02. 1830-1930 하체",
    "12/02 1830-1930 하체",
    "체중 체지방 단백질 열량: 82 18 150 2200",
    "신라면 8801043014809 500kcal",
    "신라면 바코드 8801062123456 500kcal",
    "max_token=4096",
    "토큰: 4096",
    "운동 인증 키: 175cm, 체중: 70kg",
    "고객센터 1588-1234",
    # Exercise and draft identifiers
    "exercise_id=desk-" "push-up-incline",
    "exercise_id=abcde010-4123-8123-b456-426614174000",
    '{"exercise_id":"ex_0012","exercise_name":"이두컬","sets":3}',
    # "Name" of something that is not a person
    '{"name": "닭가슴살", "food_name": "오트밀", "display_name": "신라면"}',
    "운동 이름: 이두컬",
    "이름: 스쿼트",
    "이름: 오트밀, 양: 40g",
    '{"이름": "오트밀", "양": "40g"}',
    "이름: 전복죽 1그릇",
    "이름: 이두컬, 3세트 12회",
    "이름: 이두컬 20kg 10회 3세트",
    "음식 이름은 김치찌개입니다",
    "사용자 이름은 필수입니다",
    # Words that merely resemble a marker
    "비타민A 결핍은 실명 위험을 높인다",
    "골뱅이 200g, 회원님 화이팅",
    "비밀번호 없이 기록",
    '{"user_name": null, "password": ""}',
    '{"password": null, "전화번호": "", "sets": 3}',
]


@pytest.mark.parametrize("text,expected", REDACTED)
def test_identifier_is_removed_and_the_rest_is_untouched(text, expected):
    assert redact_identifiers(text) == expected


@pytest.mark.parametrize("text", [text for text, _ in REDACTED])
def test_redaction_is_idempotent(text):
    once = redact_identifiers(text)
    assert redact_identifiers(once) == once


@pytest.mark.parametrize("text", PRESERVED)
def test_domain_text_is_preserved(text):
    assert redact_identifiers(text) == text


def test_structured_json_stays_valid_and_keeps_training_data():
    source = {
        "user": {"id": 7, "name": "홍길동"},
        "phoneNumber": "10-1234-5678",
        "clientSecret": 'synthetic "quoted" value',
        "성명": "홍길동",
        "exercise_name": "이두컬",
        "weight_kg": 62.5,
    }
    assert json.loads(redact_identifiers(json.dumps(source, ensure_ascii=False))) == {
        "user": {"id": 7, "name": MARK},
        "phoneNumber": MARK,
        "clientSecret": MARK,
        "성명": MARK,
        "exercise_name": "이두컬",
        "weight_kg": 62.5,
    }


def test_json_nested_in_a_json_string():
    inner = json.dumps({"password": "synthetic-1", "userName": "홍길동", "reps": 5}, ensure_ascii=False)
    outer = redact_identifiers(json.dumps({"body": inner}, ensure_ascii=False))
    assert json.loads(json.loads(outer)["body"]) == {"password": MARK, "userName": MARK, "reps": 5}


def test_ascii_escaped_json_does_not_hide_a_boundary():
    text = json.dumps({"note": f"번호는010-1234-5678\nsk-{FAKE}\nhong@example.org"})
    assert "\\ub294010" in text and "\\nsk-" in text and "\\nhong@" in text
    assert json.loads(redact_identifiers(text)) == {"note": f"번호는{MARK}\n{MARK}\n{MARK}"}


@pytest.mark.parametrize("text", [
    "x" * 32000,
    "a." * 16000,
    "eyJ-" * 8000,
    "이름: 홍길동" + " " * 32000,
    "password" + " " * 32000,
    '"user":{' * 4000,
    "연락처 " * 8000,
], ids=["letters", "periods", "jwt-prefix", "name", "password", "nested-json", "contact"])
def test_hostile_input_is_processed_in_bounded_time(text):
    started = time.perf_counter()
    redact_identifiers(text)
    assert time.perf_counter() - started < 2


def test_static_routine_prompt_is_not_rewritten():
    pytest.importorskip("engines.schemas")
    from engines.prompt_builder import build_system_prompt

    prompt = build_system_prompt(None, None)
    assert redact_identifiers(prompt) == prompt


def test_allowlisted_log_fields_cannot_carry_identifiers():
    draft = "abcde010-4123-8123-b456-426614174000"
    assert sanitize_dev_log_payload({
        "event": "routine_generation_quality",
        "routine_draft_id": draft,
        "critic_score": 87,
        "fallback_used": False,
        "fallback_reason": "rejected hong@example.org",
        "schema_validation_field_names": ["sets", "010-1234-5678"],
        "error_category": {"detail": ("password=synthetic",)},
        "error_type": RuntimeError("synthetic private message"),
        "traceback": "synthetic stack",
    }) == {
        "event": "routine_generation_quality",
        "routine_draft_id": draft,
        "critic_score": 87,
        "fallback_used": False,
        "fallback_reason": f"rejected {MARK}",
        "schema_validation_field_names": ["sets", MARK],
        "error_category": {"detail": (f"password={MARK}",)},
        "error_type": "RuntimeError",
    }


@pytest.fixture
def transport(monkeypatch):
    from engines import ai_budget

    begin, post = Mock(), Mock()
    monkeypatch.setattr(ai_budget, "begin_call", begin)
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    return begin, post


def _chat():
    return OpenAIChat(settings_for("nlp"), "nlp")


def test_every_role_is_redacted_before_budget_and_transport(transport):
    from langchain_core.prompts import ChatPromptTemplate

    begin, post = transport
    post.return_value = httpx.Response(
        200, request=httpx.Request("POST", "https://api.openai.com"),
        json={"choices": [{"message": {"content": "결과"}, "finish_reason": "stop"}]})
    prompt = ChatPromptTemplate.from_messages([("system", "{profile}"), ("ai", "{reply}"), ("human", "{note}")])

    result = (prompt | _chat()).invoke({
        "profile": "성명: 홍길동", "reply": "0507-1234-5678", "note": "비밀번호는 synth-1234\n벤치 60kg 5회"})

    assert result.content == "결과"
    body = post.call_args.kwargs["json"]
    assert body["messages"] == [
        {"role": "system", "content": f"성명: {MARK}"},
        {"role": "assistant", "content": MARK},
        {"role": "user", "content": f"비밀번호는 {MARK}\n벤치 60kg 5회"},
    ]
    assert begin.call_args.args[0] is body


@pytest.mark.parametrize("error", [
    httpx.LocalProtocolError(f"Illegal header value b'Bearer {FAKE}'"),
    UnicodeEncodeError("ascii", f"Bearer {FAKE}", 7, 8, "ordinal not in range(128)"),
])
def test_malformed_key_error_does_not_carry_the_key(transport, error):
    from engines.llm_router import map_llm_error

    _, post = transport
    post.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        _chat().invoke("질문")
    assert repr(caught.value) == "RuntimeError('OpenAI unavailable')"
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert map_llm_error(caught.value) == map_llm_error(error) == "networkError"
    assert post.call_count == 1


def test_timeouts_still_propagate_unchanged(transport):
    _, post = transport
    post.side_effect = error = httpx.ReadTimeout("synthetic")
    with pytest.raises(httpx.ReadTimeout) as caught:
        _chat().invoke("질문")
    assert caught.value is error
