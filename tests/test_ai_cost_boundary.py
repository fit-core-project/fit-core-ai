"""No production keys. Exercise the outer API boundary and one real adapter call."""
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

import main

TOKEN = "offline-internal-" * 3
LOG = "/api/ai/parse-log"


def budget_headers():
    return {
        "X-Fitcore-Internal-Token": TOKEN, "X-Fitcore-Reservation-Id": str(uuid4()),
        "X-Fitcore-Model": "gpt-5.4-nano", "X-Fitcore-Max-Input": "32768",
        "X-Fitcore-Max-Output": "1536",
    }


@pytest.fixture
def guarded(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", TOKEN)
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "true")
    return TestClient(main.app)


@pytest.mark.parametrize("feature", ["supplement-chat", "parse-log", "generate-routine", "parse-diet", "stt"])
def test_internal_authentication_precedes_json_audio_and_validation(feature, guarded):
    path = "/api/ai/" + feature
    for headers in ({}, {"X-Fitcore-Internal-Token": "fake"},
                    [("X-Fitcore-Internal-Token", TOKEN)] * 2):
        response = guarded.post(path, headers=headers, content=b"{")
        assert response.status_code == 403 and TOKEN not in response.text


def test_credentials_and_budget_default_to_closed(guarded, monkeypatch):
    headers = budget_headers()
    for key in list(headers)[1:]:
        missing = {k: v for k, v in headers.items() if k != key}
        assert guarded.post(LOG, headers=missing, json={"text": "test"}).status_code == 403
    monkeypatch.delenv("FITCORE_AI_PAID_ENABLED")
    assert guarded.post(LOG, headers=headers, json={"text": "test"}).status_code == 403
    monkeypatch.delenv("FITCORE_AI_INTERNAL_TOKEN")
    assert guarded.post(LOG, headers=headers, json={"text": "test"}).status_code == 403
    assert guarded.get("/api/ai/health").status_code == 200


@pytest.fixture
def captured(monkeypatch, guarded):
    from engines import ai_budget
    requested, claimed = [], set()

    def claim(hold):
        if hold.reservation_id in claimed:
            raise PermissionError()
        claimed.add(hold.reservation_id)

    monkeypatch.setattr(ai_budget, "claim_dispatch", claim)
    monkeypatch.setattr(ai_budget, "_may_report_unused", lambda rid: rid not in claimed)
    usage = {"prompt_tokens": 284, "completion_tokens": 46, "total_tokens": 330}

    def post(url, **kwargs):
        requested.append(kwargs)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": "gpt-5.4-nano-2026-03-17", "usage": usage,
            "choices": [{"finish_reason": "stop", "message": {"content":
                '{"diet_logs":[],"workout_logs":[],"overall_summary":"기록 없음"}'}}]})

    monkeypatch.setattr(httpx, "post", post)
    return requested, usage


def test_reserved_once_duplicate_blocked_and_no_secret_forwarded(guarded, captured):
    headers = budget_headers()
    first = guarded.post(LOG, headers=headers, json={"text": "쉬는 날"})
    assert first.headers["x-fitcore-usage"] == "SETTLED"
    assert first.headers["x-fitcore-reservation-id"] == headers["X-Fitcore-Reservation-Id"]
    assert first.headers["x-fitcore-input-tokens"] == "284"
    assert first.headers["x-fitcore-output-tokens"] == "46"
    assert TOKEN not in str(captured[0]) and headers["X-Fitcore-Reservation-Id"] not in str(captured[0])
    duplicate = guarded.post(LOG, headers=headers, json={"text": "another"})
    assert duplicate.headers.get("x-fitcore-usage", "UNKNOWN") == "UNKNOWN"
    assert len(captured[0]) == 1


@pytest.mark.parametrize("key,value", [
    ("X-Fitcore-Max-Input", "10"), ("X-Fitcore-Max-Output", "500"),
    ("X-Fitcore-Model", "gpt-5.4"), ("X-Fitcore-Reservation-Id", "bogus"),
    ("X-Fitcore-Max-Output", "0"),
])
def test_insufficient_or_invalid_reservation_never_dispatches(key, value, guarded, captured):
    response = guarded.post(LOG, headers={**budget_headers(), key: value}, json={"text": "벤치 30kg"})
    assert response.status_code == 403 or response.headers.get("x-fitcore-usage") == "UNUSED"
    assert not captured[0]


@pytest.mark.parametrize("partial", [{}, {"prompt_tokens": 99999, "completion_tokens": 40},
                                      {"prompt_tokens": True, "completion_tokens": 40}])
def test_invalid_provider_usage_never_releases_the_hold(guarded, captured, partial):
    captured[1].clear()
    captured[1].update(partial)
    result = guarded.post(LOG, headers=budget_headers(), json={"text": "합성 입력"})
    assert len(captured[0]) == 1 and result.headers["x-fitcore-usage"] == "UNKNOWN"


@pytest.mark.parametrize("invalid", ["missing", "expired", "held-too-long", "settled", "wrong_model",
                                      "wrong_feature", "higher_input", "unknown_price", "trainer", "valid"])
def test_only_verified_held_budget_can_reach_model_once(monkeypatch, guarded, tmp_path, invalid):
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import create_engine, text
    import database

    db = create_engine(f"sqlite:///{tmp_path / 'billing.sqlite'}")
    monkeypatch.setattr(database, "engine", db)
    headers = budget_headers()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with db.begin() as conn:
        conn.execute(text("CREATE TABLE ai_dispatch_claims (reservation_id TEXT PRIMARY KEY)"))
        conn.execute(text("CREATE TABLE ai_budget_cycles (cycle_id TEXT, starts_at DATETIME, expires_at DATETIME)"))
        conn.execute(text("CREATE TABLE ai_budget_reservations (reservation_id TEXT, cycle_id TEXT, "
                          "status TEXT, model TEXT, feature TEXT, max_input INTEGER, max_output INTEGER, "
                          "created_at DATETIME, input_price_micro INTEGER, output_price_micro INTEGER, "
                          "reserved_micro INTEGER, pool TEXT)"))
        conn.execute(text("INSERT INTO ai_budget_cycles VALUES ('test',:start,:end)"), {
            "start": now - timedelta(days=3),
            "end": now + timedelta(hours=-1 if invalid == "expired" else 1),
        })
        if invalid != "missing":
            conn.execute(text("INSERT INTO ai_budget_reservations VALUES "
                              "(:id,'test',:status,:model,:feature,:pin,1536,:created,:price,100,50000,:pool)"), {
                "id": headers["X-Fitcore-Reservation-Id"],
                "status": "SETTLED" if invalid == "settled" else "HELD",
                "model": "gpt-5.4" if invalid == "wrong_model" else "gpt-5.4-nano",
                "feature": "ROUTINE" if invalid == "wrong_feature" else "WORKOUT",
                "pin": 3000 if invalid == "higher_input" else 32768,
                "created": now - timedelta(seconds=180 if invalid == "held-too-long" else 2),
                "price": 0 if invalid == "unknown_price" else 100,
                "pool": "TRAINER" if invalid == "trainer" else "MEMBER",
            })
    calls = []

    def timeout(url, **kwargs):
        calls.append(True)
        raise httpx.ReadTimeout("uncertain result")

    monkeypatch.setattr(httpx, "post", timeout)
    for _ in range(2):
        res = guarded.post(LOG, headers=headers, json={"text": "벤치 30kg"})
        assert res.headers["x-fitcore-usage"] == "UNKNOWN"
        db.dispose()  # no in-process duplicate cache
    assert len(calls) == (1 if invalid == "valid" else 0)
    if invalid == "valid":
        early = guarded.post(LOG, headers=headers, json={"text": ""})
        assert early.headers["x-fitcore-usage"] == "UNKNOWN"
        with db.begin() as conn:
            conn.execute(text("DROP TABLE ai_dispatch_claims"))
        no_proof = guarded.post(LOG, headers=headers, json={"text": ""})
        assert no_proof.headers["x-fitcore-usage"] == "UNKNOWN"
