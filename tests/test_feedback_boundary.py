"""The feedback write needs the internal token, never a model reservation.

Raw ASGI scopes through the real guard and a real router with stub handlers. No main, DB or network.
"""
import asyncio
import copy
import json
from itertools import product
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    from engines import ai_budget
    from engines.openai_runtime import settings_for

TOKEN = "offline-internal-" * 3
FEEDBACK, STT, LOG = "/api/ai/routine-feedback", "/api/ai/stt", "/api/ai/parse-log"
PAID = {LOG: "nlp", "/api/ai/parse-diet": "diet", "/api/ai/generate-routine": "routine",
        "/api/ai/supplement-chat": "supplement"}
GUARDED = (FEEDBACK, STT, *PAID)
HEALTH = ("/api/health", "/api/ai/health", "/health")
BODY = json.dumps({"rating": 4, "userNote": "무릎이 불편했어요"}, ensure_ascii=False).encode()
AUTH = [("X-Fitcore-Internal-Token", TOKEN)]
RESERVATION = [
    ("X-Fitcore-Reservation-Id", str(uuid4())), ("X-Fitcore-Model", "gpt-5.4-nano"),
    ("X-Fitcore-Max-Input", "32768"), ("X-Fitcore-Max-Output", "1536"),
]
REFUSED = {
    "absent": [], "wrong": [("X-Fitcore-Internal-Token", "fake")],
    "empty": [("X-Fitcore-Internal-Token", "")], "duplicated": AUTH * 2,
    "reservation_only": RESERVATION, "bearer": [("Authorization", f"Bearer {TOKEN}")],
}


@pytest.fixture(autouse=True)
def spending(monkeypatch):
    """Record every step towards a paid call. Start from an environment with nothing configured."""
    for name in ("APP_ENV", "LLM_PROVIDER", "OPENAI_API_KEY", "FITCORE_AI_INTERNAL_TOKEN", "FITCORE_AI_PAID_ENABLED",
                 *(f"OPENAI_{f.upper()}_{key}" for f in PAID.values() for key in ("MODEL", "MAX_TOKENS"))):
        monkeypatch.delenv(name, raising=False)
    steps, real_hold = [], ai_budget._hold

    def step(name, result):
        def record(*args, **kwargs):
            steps.append(name)
            return result(*args, **kwargs)
        return record

    monkeypatch.setattr(ai_budget, "_hold", step("reservation", real_hold))
    monkeypatch.setattr(ai_budget, "claim_dispatch", step("claim", lambda hold: None))
    monkeypatch.setattr(ai_budget, "_may_report_unused", step("ledger", lambda rid: True))
    return steps


@pytest.fixture
def production(monkeypatch):
    """Paid calls stay disabled: feedback must not depend on that switch."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", TOKEN)


def call(path=FEEDBACK, headers=(), *, method="POST", root_path="", guarded=True):
    handled, sent, reads, forwarded = [], [], [], []

    async def endpoint(request):
        handled.append(SimpleNamespace(body=await request.body(), hold=ai_budget._current.get()))
        if "feedback" in request.url.path:  # The adapter's own gate, with a call any "nlp" hold would allow.
            with pytest.raises(PermissionError, match="No prepaid model call"):
                ai_budget.begin_call({"model": "gpt-5.4-nano", "messages": [], "max_completion_tokens": 9}, "nlp")
        return JSONResponse({"feedback_id": 7, "stored_at": "2026-01-02T03:04:05"},
                            status_code=201 if "feedback" in request.url.path else 200)

    async def receive():
        reads.append(True)
        return {"type": "http.request", "body": BODY, "more_body": False}

    async def send(message):
        sent.append(message)

    router = Starlette(routes=[Route(p, endpoint, methods=["POST"]) for p in GUARDED]
                       + [Route(p, endpoint, methods=["GET"]) for p in HEALTH])

    async def app(scope, receive, send):
        forwarded.append(copy.deepcopy(scope))  # Before the router adds its own keys.
        await router(scope, receive, send)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
        "scheme": "http", "server": ("testserver", 80), "client": ("127.0.0.1", 1),
        "path": path, "root_path": root_path, "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
    }
    original = copy.deepcopy(scope)
    asyncio.run((ai_budget.InternalAiAccess(app) if guarded else app)(scope, receive, send))
    return SimpleNamespace(
        status=sent[0]["status"], headers=sorted(sent[0]["headers"]),
        body=b"".join(m.get("body", b"") for m in sent[1:]), handled=handled, reads=len(reads),
        scope=original, forwarded=forwarded)


def public(response):
    return response.status, response.headers, response.body


@pytest.mark.parametrize("headers", REFUSED.values(), ids=REFUSED)
def test_feedback_without_the_internal_token_is_refused_unread_like_stt(headers, production, spending):
    refused = call(headers=headers)
    assert refused.status == 403 and json.loads(refused.body) == {"detail": "Forbidden"}
    assert refused.handled == [] and refused.reads == 0
    assert public(refused) == public(call(STT, headers))
    assert spending == []


@pytest.mark.parametrize("extra", [[], RESERVATION], ids=["no_reservation", "reservation_ignored"])
def test_token_alone_stores_feedback_and_grants_no_model_call(extra, production, spending):
    stored = call(headers=AUTH + extra)
    assert stored.status == 201 and public(stored) == public(call(guarded=False))
    assert [h.body for h in stored.handled] == [BODY]
    assert stored.handled[0].hold is None
    assert spending == []


SPELLINGS = [
    (FEEDBACK + "/", ""), (FEEDBACK + "//", ""),
    ("/edge" + FEEDBACK, "/edge"), ("/edge" + FEEDBACK + "/", "/edge"),
    (FEEDBACK, "/edge"),  # The proxy removed its prefix.
    (FEEDBACK + "\n", ""), (FEEDBACK + "\n/", ""), ("/edge" + FEEDBACK + "\n", "/edge"),  # %0A
]


@pytest.mark.parametrize("path,root_path", SPELLINGS)
def test_the_router_itself_serves_or_redirects_these_spellings(path, root_path):
    assert call(path, root_path=root_path, guarded=False).status in (201, 307)


@pytest.mark.parametrize("path,root_path", SPELLINGS)
def test_every_spelling_the_router_serves_needs_the_token(path, root_path, production, spending):
    refused = call(path, root_path=root_path)
    assert (refused.status, refused.handled) == (403, [])
    allowed = call(path, AUTH, root_path=root_path)
    assert public(allowed) == public(call(path, root_path=root_path, guarded=False))
    assert spending == []


@pytest.mark.parametrize("configured", [None, "", "short", "x" * 31, "x" * 257, "x" * 31 + " "])
def test_production_without_a_usable_secret_fails_closed(configured, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    if configured is not None:
        monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", configured)
    response = call(headers=[("X-Fitcore-Internal-Token", configured or "")])
    assert (response.status, response.handled) == (403, [])


@pytest.mark.parametrize("provider", ["", "local", "openai"])
def test_local_keyless_development_stays_open(provider, monkeypatch, spending):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    for path in (FEEDBACK, FEEDBACK + "/"):
        assert public(call(path)) == public(call(path, guarded=False))
    assert call().status == 201 and call(STT).status == 200 and spending == []


@pytest.mark.parametrize("name,value", [("OPENAI_API_KEY", "offline"), ("FITCORE_AI_INTERNAL_TOKEN", TOKEN)])
def test_local_with_credentials_follows_stt(name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    assert call().status == call(STT).status == 403
    expected = 403 if name == "OPENAI_API_KEY" else None
    assert (call(headers=AUTH).status, call(STT, AUTH).status) == (expected or 201, expected or 200)


@pytest.mark.parametrize("method,path", [("GET", p) for p in HEALTH] + [
    ("GET", FEEDBACK), ("OPTIONS", FEEDBACK),
    ("POST", FEEDBACK + "-export"), ("POST", FEEDBACK + "/7"), ("POST", "/edge" + FEEDBACK),
])
def test_health_and_neighbouring_requests_are_untouched(method, path, production, spending):
    assert public(call(path, method=method)) == public(call(path, method=method, guarded=False))
    assert spending == []


def test_existing_stt_and_paid_rules_are_unchanged(monkeypatch, production, spending):
    assert public(call(STT, AUTH)) == public(call(STT, guarded=False)) and spending == []
    assert call(LOG, RESERVATION).status == 403 and spending == []
    assert call(LOG, AUTH).status == 403 and spending == ["reservation"]
    assert call(LOG, AUTH + RESERVATION).status == 403  # Paid calls are disabled.
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "true")
    paid = call(LOG, AUTH + RESERVATION)
    assert paid.status == 200 and paid.handled[0].hold.feature == "nlp"
    assert (b"x-fitcore-usage", b"UNUSED") in paid.headers and spending[-1] == "ledger"


# Every guarded route, in every spelling its router serves or redirects.

VARIANTS = {
    "plain": ("{}", ""), "slash": ("{}/", ""), "slashes": ("{}//", ""),
    "newline": ("{}\n", ""), "newline_slash": ("{}\n/", ""), "newline_slashes": ("{}\n//", ""),  # %0A
    "prefix": ("/edge{}", "/edge"), "prefix_newline": ("/edge{}\n", "/edge"),
    "prefix_newline_slash": ("/edge{}\n/", "/edge"), "prefix_removed_newline": ("{}\n", "/edge"),
}
every_route = pytest.mark.parametrize("route", GUARDED)
every_variant = pytest.mark.parametrize("template,root_path", VARIANTS.values(), ids=VARIANTS)


def reservation(feature):
    settings = settings_for(feature)
    return [("X-Fitcore-Reservation-Id", str(uuid4())), ("X-Fitcore-Model", settings.model),
            ("X-Fitcore-Max-Input", "32768"), ("X-Fitcore-Max-Output", str(settings.max_tokens))]


@every_route
@every_variant
def test_all_routes_refuse_a_missing_or_bad_token_identically(route, template, root_path, production, spending):
    path = template.format(route)
    assert call(path, root_path=root_path, guarded=False).status in (200, 201, 307)
    for name, headers in REFUSED.items():
        refused = call(path, headers, root_path=root_path)
        assert public(refused) == public(call(STT, headers)), name
        assert (refused.status, refused.reads, refused.handled, refused.forwarded) == (403, 0, [], []), name
    assert spending == []


@pytest.mark.parametrize("route", (FEEDBACK, STT))
@every_variant
def test_the_token_alone_admits_token_only_routes_with_their_scope_intact(
        route, template, root_path, production, spending):
    path = template.format(route)
    allowed = call(path, AUTH, root_path=root_path)
    assert public(allowed) == public(call(path, root_path=root_path, guarded=False))
    assert allowed.forwarded == [allowed.scope] and allowed.scope["path"] == path
    assert all(h.hold is None for h in allowed.handled) and spending == []


@pytest.mark.parametrize("route,feature", PAID.items(), ids=PAID.values())
@every_variant
def test_every_paid_spelling_still_needs_its_own_reservation(
        route, feature, template, root_path, monkeypatch, production, spending):
    path, own = template.format(route), reservation(feature)
    assert call(path, AUTH + own, root_path=root_path).status == 403  # Paid calls are disabled.
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "true")
    other = reservation("nlp" if feature == "diet" else "diet")  # Another feature's model.
    for headers in (AUTH, AUTH + other, AUTH + own[1:], AUTH + own + own[:1]):
        refused = call(path, headers, root_path=root_path)
        assert (refused.status, refused.reads, refused.forwarded) == (403, 0, [])
    assert set(spending) == {"reservation"}  # Checked and refused. Nothing was claimed.

    paid = call(path, AUTH + own, root_path=root_path)
    assert paid.status == call(path, root_path=root_path, guarded=False).status
    assert paid.forwarded == [paid.scope] and paid.scope["path"] == path
    assert [(h.hold.feature, h.hold.model) for h in paid.handled] == (
        [(feature, settings_for(feature).model)] if paid.status == 200 else [])
    assert (b"x-fitcore-usage", b"UNUSED") in paid.headers and "claim" not in spending


@every_route
@pytest.mark.parametrize("root_path", ["", "/edge"])
def test_the_guard_covers_exactly_what_the_router_reaches(route, root_path, production, spending):
    """The router is the oracle: too narrow skips the token, too wide captures a neighbour."""
    endings = ["".join(e) for size in range(4) for e in product("/\n\r", repeat=size)]
    reached = set()
    for ending in endings + ["-x", "/7", "\n/7", " ", "%0A", "\x0b", "\x85", "\u2028"]:
        path = root_path + route + ending
        direct, guarded = (call(path, root_path=root_path, guarded=g) for g in (False, True))
        if direct.status == 404:
            assert public(guarded) == public(direct) and guarded.forwarded == [guarded.scope], repr(ending)
        else:
            reached.add(ending)
            assert (guarded.status, guarded.forwarded) == (403, []), repr(ending)
    assert reached >= {"", "/", "\n", "\n/"} and spending == []


@every_route
@pytest.mark.parametrize("ending", ["", "/", "\n", "\n/"])
def test_local_keyless_development_stays_open_on_every_route(route, ending, spending):
    path = route + ending
    assert public(call(path)) == public(call(path, guarded=False)) and call(path).status != 403
    assert spending == []
