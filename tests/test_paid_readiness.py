"""Private paid readiness: exact settings, no side effects. Synthetic and offline.

Where a rule belongs to the paid route, the real rule is the oracle, so the two cannot drift apart.
"""
import http.client
import logging
import socket
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers

import database

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    import main
    from engines import ai_budget, paid_readiness
    from engines.exercise_catalog import PATH_ENV, SHA256_ENV
    from engines.openai_runtime import settings_for
from scripts.build_exercise_catalog import spreadsheet_rows, write_catalog

PATH = "/internal/ai/paid-readiness"
URL = "http://100.64.0.7:18081/internal/ai/reservation"
TOKEN = "offline-internal-" * 3
KEY = "sk-proj-" + "Synthetic_0-" * 4
AUTH = {"X-FitCore-Internal-Token": TOKEN}
ALL = ["ROUTINE", "DIET", "WORKOUT", "SUPPLEMENT"]
NAMES = {"routine": "ROUTINE", "diet": "DIET", "nlp": "WORKOUT", "supplement": "SUPPLEMENT"}
EXPIRY = 1799766000  # 2027-01-12T15:00:00Z
CLOSED = {"paidReady": False, "readyFeatures": []}


def forbidden(name):
    def use(*args, **kwargs):
        raise AssertionError(f"{name} was used")
    return use


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    path = tmp_path_factory.mktemp("catalog") / "exercises.sqlite"
    return {PATH_ENV: str(path), SHA256_ENV: write_catalog(spreadsheet_rows(), path)}


@pytest.fixture(autouse=True)
def configured(monkeypatch, catalog):
    """A complete synthetic production configuration in which every side effect fails the test."""
    for feature in NAMES:
        for suffix in ("MODEL", "MAX_TOKENS", "TIMEOUT_SECONDS"):
            monkeypatch.delenv(f"OPENAI_{feature.upper()}_{suffix}", raising=False)
    monkeypatch.delenv("SUPPLEMENT_DOCUMENTS_ONLY", raising=False)
    for name, value in {"APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": KEY,
                        "FITCORE_AI_INTERNAL_TOKEN": TOKEN, "FITCORE_AI_PAID_ENABLED": "true",
                        "FITCORE_AI_CLAIM_URL": URL, **catalog}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(paid_readiness, "time", SimpleNamespace(time=lambda: EXPIRY - 1))
    for owner, name in ((socket, "create_connection"), (socket, "getaddrinfo"), (httpx, "post"),
                        (http.client.HTTPConnection, "connect"), (database, "SessionLocal"),
                        (ai_budget, "claim_dispatch"), (ai_budget, "_may_report_unused"), (ai_budget, "begin_call")):
        monkeypatch.setattr(owner, name, forbidden(name))
    monkeypatch.setattr(database, "engine", SimpleNamespace(connect=forbidden("engine"), begin=forbidden("engine")))


def get(headers=AUTH, path=PATH):
    return TestClient(main.app).get(path, headers=headers, follow_redirects=False)


def answer():
    response = get()
    assert response.status_code == 200
    return response.json()


def test_a_complete_configuration_is_ready_and_reports_nothing_else(caplog, capfd):
    caplog.set_level(logging.DEBUG)
    response = get()
    assert response.status_code == 200 and response.json() == {"paidReady": True, "readyFeatures": ALL}
    assert response.headers["cache-control"] == "no-store"
    seen = f"{response.headers}{response.text}{caplog.text}{capfd.readouterr()}"
    assert not any(secret in seen for secret in (TOKEN, KEY, "100.64.0.7", "gpt-"))


# Access

@pytest.mark.parametrize("headers", [
    {}, {"X-FitCore-Internal-Token": ""}, {"X-FitCore-Internal-Token": "fake"},
    {"X-FitCore-Internal-Token": TOKEN[:-1]}, {"X-FitCore-Internal-Token": TOKEN + "x"},
    {"X-FitCore-Internal-Token": TOKEN.upper()}, {"X-FitCore-Internal-Token": b"\xe9" * 51},
    {"Authorization": f"Bearer {TOKEN}"}, [("X-FitCore-Internal-Token", TOKEN)] * 2,
], ids=["absent", "empty", "wrong", "short", "long", "case", "non-ascii", "bearer", "duplicated"])
def test_without_the_exact_token_the_answer_is_a_generic_403(headers, monkeypatch):
    monkeypatch.setattr(paid_readiness, "ready_features", forbidden("ready_features"))
    refused = get(headers)
    paid = TestClient(main.app).post("/api/ai/parse-log", headers=headers, content=b"{")
    assert (refused.status_code, refused.content) == (paid.status_code, paid.content) == (403, b'{"detail":"Forbidden"}')


@pytest.mark.parametrize("secret", [None, "", "x" * 31, "x" * 257, "x" * 31 + " "], ids=ascii)
@pytest.mark.parametrize("environment", ["production", "local"])
def test_a_missing_or_weak_configured_token_admits_nobody(secret, environment, monkeypatch):
    """Also in keyless local development, where the POST routes stay open."""
    monkeypatch.setenv("APP_ENV", environment)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("FITCORE_AI_INTERNAL_TOKEN")
    if secret is not None:
        monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", secret)
    assert get({"X-FitCore-Internal-Token": secret or ""}).status_code == 403
    assert get({}).status_code == 403


def test_other_spellings_and_methods_do_not_bypass_the_token():
    assert get({}, PATH + "%0A").status_code == 403
    assert TestClient(main.app).post(PATH, headers=AUTH).status_code == 405


def test_the_route_is_absent_from_the_public_schema():
    schema = TestClient(main.app).get("/openapi.json")
    assert schema.status_code == 200 and "/api/health" in schema.json()["paths"]
    assert not any(text in schema.text for text in ("/internal", "paid-readiness", "paid_readiness", "paidReady"))


# Settings shared by every feature

@pytest.mark.parametrize("name,value", [
    ("APP_ENV", None), ("APP_ENV", ""), ("APP_ENV", "local"), ("APP_ENV", "staging"),
    ("OPENAI_API_KEY", None), ("OPENAI_API_KEY", " "), ("OPENAI_API_KEY", "offline"),
    ("OPENAI_API_KEY", "sk-your-key-here"), ("OPENAI_API_KEY", KEY[3:]), ("OPENAI_API_KEY", KEY + " x"),
    ("OPENAI_API_KEY", KEY + "é"), ("OPENAI_API_KEY", f'"{KEY}"'), ("OPENAI_API_KEY", "sk-" + "x" * 513),
    ("OPENAI_API_KEY", "sk-ant-api03-" + "x" * 80), ("OPENAI_API_KEY", "sk-admin-" + "x" * 80),
    ("FITCORE_AI_CLAIM_URL", None),
], ids=ascii)
def test_one_unusable_setting_closes_every_feature(name, value, monkeypatch):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    assert answer() == CLOSED


@pytest.mark.parametrize("name,value", [
    ("APP_ENV", " Prod "), ("OPENAI_API_KEY", KEY + "\n"), ("OPENAI_API_KEY", "sk-" + "a1B2" * 12),
    ("OPENAI_API_KEY", "sk-svcacct-" + "a1_-" * 30),
], ids=ascii)
def test_what_the_paid_route_normalizes_or_accepts_is_ready(name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    assert answer()["readyFeatures"] == ALL


@pytest.mark.parametrize("now,ready", [
    (EXPIRY - 86400, True), (EXPIRY - 0.001, True), (EXPIRY, False), (EXPIRY + 1, False)])
def test_readiness_ends_exactly_at_the_expiry(now, ready, monkeypatch):
    monkeypatch.setattr(paid_readiness, "time", SimpleNamespace(time=lambda: now))
    assert answer() == ({"paidReady": True, "readyFeatures": ALL} if ready else CLOSED)


@pytest.mark.parametrize("flag", [None, "", "true", "TRUE", "True", " true", "true ", "1", "yes", "false"], ids=ascii)
def test_the_paid_flag_is_read_as_the_paid_route_reads_it(flag, monkeypatch):
    if flag is None:
        monkeypatch.delenv("FITCORE_AI_PAID_ENABLED")
    else:
        monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", flag)
    settings = settings_for("diet")
    admitted = ai_budget._hold(Headers({
        "x-fitcore-reservation-id": str(uuid4()), "x-fitcore-model": settings.model,
        "x-fitcore-max-input": "49152", "x-fitcore-max-output": str(settings.max_tokens)}), "diet")
    assert answer()["paidReady"] is (admitted is not None) is (str(flag).lower() == "true")


@pytest.mark.parametrize("url", [
    URL, URL.replace("100.64.0.7", "100.127.255.255"), URL.replace("100.64.0.7", "10.203.77.1"),
    "", " ", URL + "/", URL + "?a=b", URL + "\n", " " + URL, URL.upper(), URL.replace("http", "https"),
    URL.replace(":18081", ""), URL.replace("18081", "18082"), URL.replace("reservation", "other"),
    URL.replace("100.64", "user:pw@100.64"),
    *(URL.replace("100.64.0.7", host) for host in (
        "localhost", "127.0.0.1", "10.0.0.7", "100.63.255.255", "100.128.0.0", "100.64.0.256", "100.064.0.7",
        "100.64.7", "peer.tailnet.ts.net", "１00.64.0.7", "10.203.77.2", "10.203.77.10")),
], ids=ascii)
def test_a_claim_url_is_ready_only_if_the_signed_client_would_dial_it(url, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", url)
    ready = answer()["paidReady"]
    dialed = []
    monkeypatch.setattr(ai_budget, "HTTPConnection", lambda host, *args, **kwargs: dialed.append(host))
    assert ai_budget._remote_approves("UNUSED", str(uuid4())) is False
    assert ready is bool(dialed)
    assert ready is (url in [URL.replace("100.64.0.7", host) for host in ("100.64.0.7", "100.127.255.255", "10.203.77.1")])


# Settings of one feature

@pytest.mark.parametrize("feature", NAMES)
@pytest.mark.parametrize("suffix,value", [
    ("MODEL", "gpt-5.4-mini-2026-03-17"), ("MODEL", "gpt-5.4-nano-2026-03-17"), ("MODEL", "gpt-5.4-2026-03-05"),
    ("MAX_TOKENS", "640"), ("MAX_TOKENS", "8192"),
])
def test_an_override_closes_only_its_own_feature(feature, suffix, value, monkeypatch):
    monkeypatch.setenv(f"OPENAI_{feature.upper()}_{suffix}", value)
    assert answer() == {"paidReady": True, "readyFeatures": [name for name in ALL if name != NAMES[feature]]}


def test_an_override_the_paid_route_ignores_does_not_matter(monkeypatch):
    monkeypatch.setenv("OPENAI_DIET_MODEL", "gpt-4o")
    monkeypatch.setenv("OPENAI_DIET_MAX_TOKENS", "8193")
    assert (settings_for("diet").model, settings_for("diet").max_tokens) == ("gpt-5.4", 2048)
    assert answer()["readyFeatures"] == ALL


def test_a_supplement_route_without_a_model_is_not_a_paid_feature(monkeypatch):
    monkeypatch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", " True ")
    assert answer() == {"paidReady": True, "readyFeatures": ALL[:3]}
    monkeypatch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "false")
    assert answer()["readyFeatures"] == ALL


@pytest.mark.parametrize("names", [(PATH_ENV,), (SHA256_ENV,), (PATH_ENV, SHA256_ENV)], ids=len)
def test_a_missing_catalog_setting_closes_only_the_routine(names, monkeypatch):
    for name in names:
        monkeypatch.delenv(name)
    assert answer() == {"paidReady": True, "readyFeatures": ALL[1:]}


def test_one_ready_feature_is_enough_and_none_is_not(monkeypatch):
    for feature in ("routine", "diet", "supplement"):
        monkeypatch.setenv(f"OPENAI_{feature.upper()}_MAX_TOKENS", "100")
    assert answer() == {"paidReady": True, "readyFeatures": ["WORKOUT"]}
    monkeypatch.setenv("OPENAI_NLP_MODEL", "gpt-5.4")
    assert answer() == CLOSED


@pytest.mark.parametrize("versions", [[], ["0"], ["1", "1"], ["2"], ["1"]])
def test_negotiated_planner_requires_a_single_exact_version(versions, monkeypatch):
    headers = [*AUTH.items(), *(("X-Fitcore-Coach-Plan", version) for version in versions)]
    response = get(headers)
    assert response.status_code == 200
    expected = {"paidReady": True, "readyFeatures": ALL}
    if versions == ["1"]:
        expected["coachPlanVersion"] = 1
    assert response.json() == expected
    assert response.headers.get_list("X-Fitcore-Coach-Plan") == ["1"]
    monkeypatch.setattr(paid_readiness, "ready_features", lambda: ["ROUTINE"])
    disabled = get(headers)
    assert disabled.json() == {"paidReady": True, "readyFeatures": ["ROUTINE"]}
    assert "X-Fitcore-Coach-Plan" not in disabled.headers
