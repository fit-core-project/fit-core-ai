"""Black-box Fit Core AI cost contract. Uses no providers, external DB or local credentials."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from datetime import timedelta
import json
import socket
import threading
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts.eval.nightqa.run import synthetic_db
from scripts.eval.nightqa.fixture_cost import fund, setup, utc
from scripts.eval.nightqa.corpus import ROOT

TOKEN = "qa-" + ("fixture-" * 6)
PREFIX = "X-Fitcore-"
RID = PREFIX + "Reservation-Id"
AUTH = PREFIX + "Internal-Token"
MODEL = PREFIX + "Model"
MAX_IN = PREFIX + "Max-Input"
MAX_OUT = PREFIX + "Max-Output"
USAGE = PREFIX + "Usage"
IN = PREFIX + "Input-Tokens"
OUT = PREFIX + "Output-Tokens"
WORKOUT = "parse-log"
ROUTES = {
    "generate-routine": (
        "gpt-5.4-mini",
        98304,
        4096,
        dict(targetSplitLabel="push", timeAvailableMin=35),
    ),
    WORKOUT: ("gpt-5.4-nano", 32768, 1536, dict(text="풀업 7회 3세트")),
    "parse-diet": ("gpt-5.4", 49152, 2048, dict(text="사과 125g 먹음")),
    "supplement-chat": (
        "gpt-5.4-mini",
        98304,
        1536,
        dict(question="철분과 커피를 동시에 먹을 때 흡수에 영향이 있나요?"),
    ),
}


def hold(route=WORKOUT, *, funded=True, bound=None, **changes):
    import database

    model, inp, out, _ = ROUTES[route]
    rid = str(uuid4())
    if bound is not None:
        inp = bound
    if funded:
        feature = {
            "parse-log": "workout",
            "parse-diet": "diet",
            "generate-routine": "routine",
            "supplement-chat": "supplement",
        }[route]
        fund(database.engine, rid, feature, model, inp, out, **changes)
    return {
        RID: rid,
        AUTH: TOKEN,
        MODEL: model,
        MAX_IN: str(inp),
        MAX_OUT: str(out),
    }


@dataclass
class Wire:
    requests: list = field(default_factory=list)
    status: int = 200
    receipt: dict | None = field(
        default_factory=lambda: dict(
            prompt_tokens=750, completion_tokens=19, total_tokens=769
        )
    )
    wait: threading.Barrier | None = None
    timeout: bool = False
    content: str = '{"workout_logs":[],"diet_logs":[],"overall_summary":"모의 응답"}'
    model: str | None = None

    def reply(self, request):
        self.requests.append(request)
        if self.wait:
            self.wait.wait(timeout=8)
        if self.timeout:
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        body = json.loads(request.content)
        n = next(
            (
                n
                for n in (71, 82, 93, 104)
                if f"{n}회" in body["messages"][-1]["content"]
            ),
            19,
        )
        data = dict(
            model=self.model or body["model"],
            choices=[dict(finish_reason="stop", message=dict(content=self.content))],
        )
        if self.receipt is not None:
            data["usage"] = (
                self.receipt
                if self.wait is None
                else dict(prompt_tokens=750, completion_tokens=n, total_tokens=750 + n)
            )
        return httpx.Response(self.status, json=data, request=request)


@pytest.fixture
def probe(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///" + (tmp_path / "app.db").as_posix())
    monkeypatch.setenv("SUPPLEMENT_RAG_DB_PATH", str(ROOT / "data/chroma_db"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-provider-fixture")
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", TOKEN)
    monkeypatch.setenv("FOOD_PROCESSED_INDEX", "off")
    monkeypatch.setenv("SUPPLEMENT_ENABLE_WEB_FALLBACK", "false")
    monkeypatch.setenv("SUPPLEMENT_ENABLE_LLM_QUERY_OPTIMIZER", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    for feature in ("NLP", "ROUTINE", "DIET", "SUPPLEMENT"):
        for suffix in ("MODEL", "MAX_TOKENS", "TIMEOUT_SECONDS"):
            monkeypatch.delenv(f"OPENAI_{feature}_{suffix}", raising=False)

    def offline(*args, **kwargs):
        raise AssertionError("network disabled")

    monkeypatch.setattr(socket, "getaddrinfo", offline)
    # Windows event loops make their self-pipe via a loopback socketpair.
    connect = socket.socket.connect

    def local(sock, endpoint):
        if isinstance(endpoint, tuple) and endpoint[0] in ("127.0.0.1", "::1"):
            return connect(sock, endpoint)
        offline()

    monkeypatch.setattr(socket.socket, "connect", local)
    wire = Wire()
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _transport, req: wire.reply(req)
    )
    import main
    from engines.food import food_engine
    from sqlalchemy.orm import Session

    monkeypatch.setattr(main, "supplement_rag", None)
    monkeypatch.setattr(food_engine, "FOOD_DB_DIR", tmp_path / "empty")
    import database
    from sqlalchemy import create_engine

    claims = create_engine("sqlite:///" + (tmp_path / "claims.db").as_posix())
    setup(claims)
    monkeypatch.setattr(database, "engine", claims)
    db = synthetic_db()

    def session():
        with Session(db) as s:
            yield s

    monkeypatch.setitem(main.app.dependency_overrides, main.get_db, session)

    def submit(headers, route=WORKOUT, body=None):
        with closing(TestClient(main.app, raise_server_exceptions=True)) as client:
            return client.post(
                "/api/ai/" + route,
                headers=headers,
                json=ROUTES[route][3] if body is None else body,
            )

    try:
        yield wire, submit
    finally:
        db.dispose()
        claims.dispose()


@pytest.mark.parametrize("route", ROUTES)
def test_no_model_without_internal_auth(probe, route):
    wire, submit = probe
    h = hold(route)
    del h[AUTH]
    response = submit(h, route)
    assert not wire.requests
    assert 400 <= response.status_code < 500 or response.status_code == 503


@pytest.mark.parametrize("token", ["", "short", None])
def test_missing_or_weak_server_setting_fails_closed(probe, monkeypatch, token):
    wire, submit = probe
    if token is None:
        monkeypatch.delenv("FITCORE_AI_INTERNAL_TOKEN")
    else:
        monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", token)
    submit({**hold(), AUTH: token or ""})
    assert not wire.requests


@pytest.mark.parametrize(
    "key,value",
    [
        (AUTH, "invalid"),
        (RID, "not-a-uuid"),
        (RID, None),
        (MODEL, "new-unpriced-model"),
        (MODEL, "gpt-5.4"),
        (MODEL, None),
        (MAX_IN, None),
        (MAX_OUT, None),
        (MAX_OUT, "-5"),
        (MAX_IN, "0"),
        (MAX_OUT, "0"),
        (MAX_IN, "3.5"),
        (MAX_OUT, "1e4"),
        (MAX_IN, "17"),
    ],
)
def test_bad_reservation_never_reaches_provider(probe, key, value):
    wire, submit = probe
    h = hold()
    if value is None:
        h.pop(key)
    else:
        h[key] = value
    response = submit(h)
    assert not wire.requests
    assert response.headers.get(USAGE) not in ("UNKNOWN", "SETTLED")


def test_verified_usage_and_header_isolation(probe, caplog):
    wire, submit = probe
    h = hold()
    response = submit(h)
    assert len(wire.requests) == 1 and response.status_code == 200
    request = wire.requests[0]
    assert all(not k.lower().startswith("x-fitcore-") for k in request.headers)
    assert TOKEN not in str(request.headers) and TOKEN.encode() not in request.content
    assert h[RID].encode() not in request.content
    assert TOKEN not in caplog.text
    payload = json.loads(request.content)
    assert payload["model"] == h[MODEL] and payload["max_completion_tokens"] <= 1536
    assert response.headers[RID] == h[RID] and response.headers[USAGE] == "SETTLED"
    assert response.headers[IN] == "750" and response.headers[OUT] == "19"


@pytest.mark.parametrize("status", [307, 400, 429, 500, 503])
def test_failed_post_is_unknown_without_retries(probe, status):
    wire, submit = probe
    wire.status = status
    h = hold()
    r = submit(h)
    assert len(wire.requests) == 1
    assert r.headers[RID] == h[RID] and r.headers[USAGE] == "UNKNOWN"
    assert IN not in r.headers and OUT not in r.headers


@pytest.mark.parametrize("route", ROUTES)
def test_timeout_holds_full_reservation_and_does_not_retry(probe, route):
    wire, submit = probe
    wire.timeout = True
    h = hold(route)
    r = submit(h, route)
    assert len(wire.requests) == 1
    assert r.headers[RID] == h[RID] and r.headers[USAGE] == "UNKNOWN"
    assert IN not in r.headers and OUT not in r.headers


@pytest.mark.parametrize(
    "update",
    [
        None,
        {"prompt_tokens": 0},
        {"prompt_tokens": True},
        {"completion_tokens": "19"},
        {"completion_tokens": 0, "total_tokens": 750},
        {"completion_tokens": 1537, "total_tokens": 2287},
        {"prompt_tokens": 32769, "total_tokens": 32788},
        {"total_tokens": 812},
    ],
)
def test_invalid_receipt_never_releases_funds(probe, update):
    wire, submit = probe
    wire.receipt = None if update is None else {**wire.receipt, **update}
    h = hold()
    r = submit(h)
    assert len(wire.requests) == 1 and r.headers[RID] == h[RID]
    assert (
        r.headers[USAGE] == "UNKNOWN" and IN not in r.headers and OUT not in r.headers
    )


def test_receipt_model_mismatch_is_unknown(probe):
    wire, submit = probe
    wire.model = "gpt-5.4"
    r = submit(hold())
    assert len(wire.requests) == 1 and r.headers[USAGE] == "UNKNOWN"


def test_empty_input_is_unused(probe):
    wire, submit = probe
    h = hold()
    r = submit(h, body={"text": "  "})
    assert not wire.requests and r.headers[RID] == h[RID]
    assert r.headers[USAGE] == "UNUSED" and IN not in r.headers and OUT not in r.headers


def test_interleaved_reservations_stay_with_their_own_requests(probe):
    wire, submit = probe
    wire.wait = threading.Barrier(4)
    headers = [hold() for _ in range(4)]
    ns = [71, 82, 93, 104]

    def send(pair):
        h, n = pair
        return submit(h, body={"text": f"스쿼트 {n}회 2세트"})

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(send, zip(headers, ns)))
    assert len(wire.requests) == len(results) == 4
    for h, r, n in zip(headers, results, ns):
        assert r.headers[RID] == h[RID] and r.headers[USAGE] == "SETTLED"
        assert r.headers[OUT] == str(n)


@pytest.mark.parametrize("setting", ["false", None])
def test_paid_is_disabled_by_default(probe, monkeypatch, setting):
    wire, submit = probe
    if setting is None:
        monkeypatch.delenv("FITCORE_AI_PAID_ENABLED")
    else:
        monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", setting)
    assert submit(hold()).status_code == 403
    assert not wire.requests


@pytest.mark.parametrize("key", [AUTH, RID, MODEL, MAX_IN, MAX_OUT])
def test_duplicate_authorization_fields_are_not_a_second_reservation(probe, key):
    wire, submit = probe
    h = hold()
    r = submit([*h.items(), (key.lower(), h[key])])
    assert not wire.requests and r.status_code == 403


def test_one_dispatch_in_same_hold_race(probe):
    wire, submit = probe
    h = hold()
    barrier = threading.Barrier(8, timeout=12)

    def attempt(_):
        barrier.wait()
        return submit(h)

    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(attempt, range(8)))
    assert len(wire.requests) == 1
    assert [r.headers.get(USAGE) for r in responses].count("SETTLED") == 1
    # A duplicate cannot reverse a bill already in flight.
    assert all(r.headers.get(USAGE) != "UNUSED" for r in responses)


@pytest.mark.parametrize("first", ["timeout", "success", "missing_usage"])
def test_retry_even_after_db_reopen_cannot_dispatch_again(probe, first, monkeypatch):
    from sqlalchemy import create_engine
    import database

    wire, submit = probe
    h = hold()
    wire.timeout = first == "timeout"
    if first == "missing_usage":
        wire.receipt = None
    initial = submit(h)
    assert initial.headers[USAGE] == ("SETTLED" if first == "success" else "UNKNOWN")
    assert len(wire.requests) == 1
    wire.timeout = False
    database.engine.dispose()
    fresh = create_engine(database.engine.url)
    monkeypatch.setattr(database, "engine", fresh)
    try:
        second = submit(h)
        assert second.headers.get(USAGE) not in ("SETTLED", "UNUSED")
        assert len(wire.requests) == 1
        assert submit(hold()).headers[USAGE] in ("SETTLED", "UNKNOWN")
        assert len(wire.requests) == 2
    finally:
        fresh.dispose()


def test_db_claim_unavailable_leaves_no_egress(probe):
    import database

    wire, submit = probe
    with database.engine.begin() as con:
        con.exec_driver_sql("DROP TABLE ai_dispatch_claims")
    r = submit(hold())
    assert not wire.requests and r.headers.get(USAGE) != "SETTLED"


def test_dispatch_claim_contains_no_input_or_credentials(probe):
    import database

    wire, submit = probe
    h = hold()
    r = submit(h, body={"text": "synthetic-marker 접속 테스트"})
    assert r.headers[USAGE] == "SETTLED"
    with database.engine.connect() as con:
        rows = con.exec_driver_sql("SELECT * FROM ai_dispatch_claims").fetchall()
    assert rows == [(h[RID],)]


def test_too_small_output_bound_is_not_bypassed(probe):
    wire, submit = probe
    h = {**hold(), MAX_OUT: "98"}
    submit(h)
    assert not wire.requests or all(
        json.loads(r.content)["max_completion_tokens"] <= 98 for r in wire.requests
    )


@pytest.mark.parametrize("feature", ROUTES)
def test_wire_bound_counts_schema_and_multibyte_text(probe, feature):
    wire, submit = probe
    # Reuse a synthetic prompt to find the actual serialized boundary, not a lower
    # bound inferred from just the user's text. Use a fresh hold per request.
    h = hold(feature)
    submit(h, feature)
    assert len(wire.requests) == 1
    payload = json.loads(wire.requests[0].content)
    size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 2048
    assert size < int(h[MAX_IN])
    r = submit(hold(feature, bound=size - 1), feature)
    assert len(wire.requests) == 1 and r.headers.get(USAGE) in (None, "UNUSED")
    submit(hold(feature, bound=size), feature)
    assert len(wire.requests) == 2


def test_stt_auth_before_multipart_parsing(probe):
    wire, submit = probe
    assert submit({}, "stt", body={}).status_code == 403
    assert submit({AUTH: TOKEN}, "stt", body={}).status_code == 422
    assert not wire.requests


@pytest.mark.parametrize(
    "changes",
    [
        {"funded": False},
        {"status": "SETTLED"},
        {"status": "UNUSED"},
        {"status": "UNKNOWN"},
        {"pool": "TRAINER"},
        {"pool": "QA"},
        {"feature": "DIET"},
        {"model": "gpt-5.4-mini"},
        {"max_input": 32769},
        {"max_output": 1535},
        {"input_price_micro": 0},
        {"output_price_micro": -1},
        {"reserved_micro": 8473},
        {"reserved_micro": None},
    ],
)
def test_stale_or_unfunded_hold_cannot_dispatch(probe, changes):
    wire, submit = probe
    r = submit(hold(**changes))
    assert not wire.requests
    assert r.headers.get(USAGE) not in ("UNUSED", "SETTLED")


@pytest.mark.parametrize("age", [-15, 61, 86401])
def test_future_or_expired_hold(probe, age):
    wire, submit = probe
    submit(hold(created_at=utc() - timedelta(seconds=age)))
    assert not wire.requests


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_grant_expiry_at_dispatch_time(probe, offset, monkeypatch):
    import database
    from engines import ai_budget
    from sqlalchemy import text

    wire, submit = probe
    now = utc()

    class Clock:
        @staticmethod
        def now(zone):
            return now.replace(tzinfo=zone)

    monkeypatch.setattr(ai_budget, "datetime", Clock)
    h = hold(created_at=now - timedelta(seconds=20))
    with database.engine.begin() as con:
        con.execute(
            text("UPDATE ai_budget_cycles SET expires_at=:expiry"),
            dict(expiry=now + timedelta(microseconds=offset)),
        )
    r = submit(h)
    assert len(wire.requests) == (1 if offset > 0 else 0)
    assert (r.headers[USAGE] == "SETTLED") == (offset > 0)


@pytest.mark.parametrize("first", ["timeout", "success"])
def test_early_return_on_duplicate_cannot_report_unused_after_claim(probe, first):
    wire, submit = probe
    wire.timeout = first == "timeout"
    h = hold()
    initial = submit(h)
    assert initial.headers[USAGE] == ("UNKNOWN" if wire.timeout else "SETTLED")
    duplicate = submit(h, body={"text": "  "})
    assert len(wire.requests) == 1
    assert duplicate.headers.get(USAGE) not in ("UNUSED", "SETTLED")


@pytest.mark.parametrize("problem", ["absent", "closed", "db_error"])
def test_empty_request_requires_evidence_of_unused_hold(probe, problem):
    import database

    wire, submit = probe
    h = hold(
        funded=problem != "absent", status="UNKNOWN" if problem == "closed" else "HELD"
    )
    if problem == "db_error":
        with database.engine.begin() as con:
            con.exec_driver_sql("DROP TABLE ai_dispatch_claims")
    response = submit(h, body={"text": ""})
    assert response.headers.get(USAGE) == "UNKNOWN"
    assert not wire.requests


def test_empty_retry_during_in_flight_post_cannot_release_hold(probe, monkeypatch):
    wire, submit = probe
    h = hold()
    started, release = threading.Event(), threading.Event()
    reply = wire.reply

    def delayed(req):
        started.set()
        assert release.wait(10)
        return reply(req)

    monkeypatch.setattr(wire, "reply", delayed)
    with ThreadPoolExecutor(1) as pool:
        original = pool.submit(submit, h)
        try:
            assert started.wait(10)
            retry = submit(h, body={"text": "  "})
            assert retry.headers.get(USAGE) == "UNKNOWN"
        finally:
            release.set()
        assert original.result(timeout=10).headers[USAGE] == "SETTLED"
    assert len(wire.requests) == 1
