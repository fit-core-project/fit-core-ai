"""Isolated mode: no database, no fallback, no silent start. Without the variable nothing changes. Synthetic and offline."""
import json
import socket
from unittest import mock

import pytest
from fastapi.testclient import TestClient

import database

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    import main
from engines import ai_budget, isolation
from engines.exercise_catalog import PATH_ENV, SHA256_ENV
from engines.food import curated_products
from engines.isolation import ENV
from models.routine_feedback import RoutineFeedback
from tests.test_exercise_catalog import AUTH, BODY, OTHER_FEATURES, READINESS, world  # noqa: F401  (fixture)
from tests.test_private_dispatch import RID, denied, diet_hold, peer  # noqa: F401  (fixture)

FEEDBACK = "/api/ai/routine-feedback"
every_value = pytest.mark.parametrize("value", ["true", "", "false", "0"], ids=ascii)


# SQL

@pytest.fixture
def dialed(monkeypatch):
    """Every connection attempt of the real engine, none of which leaves the process."""
    calls = []

    def dial(address, *args, **kwargs):
        calls.append(address)
        raise ConnectionRefusedError("offline")

    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(socket.socket, "connect", lambda self, address: dial(address))
    return calls


@every_value
def test_the_real_engine_is_refused_before_a_socket_is_opened(value, monkeypatch, dialed):
    monkeypatch.setenv(ENV, value)
    for use in (database.engine.connect, lambda: next(database.get_db()).connection()):
        with pytest.raises(PermissionError, match="No database in isolated mode"):
            use()
    assert dialed == []


def test_without_the_variable_the_engine_still_dials(monkeypatch, dialed):
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(Exception) as error:
        database.engine.connect()
    assert "isolated" not in str(error.value) and len(dialed) == 1


@every_value
def test_a_missing_claim_url_denies_instead_of_selecting_the_local_ledger(value, peer, monkeypatch):  # noqa: F811
    """The fixture also fails if the local engine is touched."""
    monkeypatch.setenv(ENV, value)
    monkeypatch.delenv("FITCORE_AI_CLAIM_URL")
    assert denied(peer, dials=0)


def test_a_configured_claim_url_is_still_asked(peer, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ENV, "true")
    assert ai_budget.claim_dispatch(diet_hold()) is None and ai_budget._may_report_unused(RID) is True
    assert len(peer.dials) == 2


# Routine and readiness

def test_a_forgotten_catalog_setting_never_reads_member_rows_from_sql(world, monkeypatch):  # noqa: F811
    """Without isolation this request opens the user database. That is the case named in review.md."""
    assert world.post(body=BODY).status_code == 500 and world.opened
    world.opened.clear()
    monkeypatch.setenv(ENV, "true")
    assert world.refuses_the_routine(opened=False)


def test_all_features_work_and_readiness_is_byte_for_byte_the_same(world, monkeypatch):  # noqa: F811
    world.configure()

    def readiness():
        response = TestClient(main.app).get(READINESS, headers=AUTH)
        return response.content, sorted(response.headers.items())

    before = readiness()
    monkeypatch.setenv(ENV, "true")
    assert readiness() == before
    assert json.loads(before[0]) == {"paidReady": True, "readyFeatures": ["ROUTINE", *OTHER_FEATURES]}
    assert {name: value for name, value in before[1] if "coach" in name} == {
        "x-fitcore-coach-plan": "1", "x-fitcore-coach-plan-v2": "1", "x-fitcore-coach-plan-v3": "1"}

    response = world.post()
    assert (response.status_code, response.json()["isFallback"]) == (200, False)
    assert response.headers["x-fitcore-usage"] == "SETTLED" and len(world.sent) == len(world.claims()) == 1
    assert world.opened == []


# Feedback

def test_feedback_is_stored_without_the_variable_and_not_with_it(feedback_client, test_db, monkeypatch):
    body = {"routine_draft_id": "draft-1", "user_id": "synthetic", "rating": 4}
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", AUTH["X-FitCore-Internal-Token"])
    assert feedback_client.post(FEEDBACK, json=body, headers=AUTH).status_code == 201
    monkeypatch.setenv(ENV, "true")
    refused = feedback_client.post(FEEDBACK, json=body, headers=AUTH)
    assert (refused.status_code, refused.json()) == (404, {"detail": "Not found"})
    assert test_db.query(RoutineFeedback).count() == 1


# Start

@pytest.fixture
def complete(world, monkeypatch):  # noqa: F811
    world.configure()
    monkeypatch.setenv(ENV, "true")
    for name in ("DATABASE_URL", "WHISPER_PRELOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "supplement_rag", None)
    return world


def test_a_complete_configuration_starts_and_serves(complete):
    with TestClient(main.app) as client:
        health = client.get("/api/ai/health").json()
    assert (health["ai"], health["appEnv"], health["llmProviderEffective"]) == ("up", "production", "openai")
    assert health["supplementRag"] == "ready" and complete.opened == []


def test_a_host_in_its_own_network_namespace_starts_and_settles_through_the_backend(complete, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", "http://10.203.77.1:18081/internal/ai/reservation")
    with TestClient(main.app):
        assert complete.ready() == ["ROUTINE", *OTHER_FEATURES]
        response = complete.post()
    assert (response.status_code, response.json()["isFallback"]) == (200, False)
    assert response.headers["x-fitcore-usage"] == "SETTLED" and len(complete.sent) == len(complete.claims()) == 1
    assert {address for address, _ in complete.peer.dials} == {("10.203.77.1", 18081)} and complete.opened == []


@pytest.mark.parametrize("name,value,problem", [
    (ENV, "false", ENV), (ENV, "", ENV), (ENV, "TRUE", ENV),
    ("APP_ENV", None, "APP_ENV"), ("APP_ENV", "staging", "APP_ENV"),
    ("FITCORE_AI_INTERNAL_TOKEN", None, "INTERNAL_TOKEN"), ("FITCORE_AI_INTERNAL_TOKEN", "short", "INTERNAL_TOKEN"),
    ("FITCORE_AI_CLAIM_URL", None, "CLAIM_URL"),
    ("FITCORE_AI_CLAIM_URL", "http://127.0.0.1:18081/internal/ai/reservation", "CLAIM_URL"),
    ("FITCORE_AI_CLAIM_URL", "http://10.203.77.2:18081/internal/ai/reservation", "CLAIM_URL"),
    (PATH_ENV, None, "catalog"), (SHA256_ENV, "0" * 64, "catalog"),
    ("DATABASE_URL", "mysql+pymysql://secret-user:secret-password@db/x", "DATABASE_URL"),
    ("WHISPER_PRELOAD", "true", "WHISPER_PRELOAD"),
], ids=ascii)
def test_one_wrong_setting_stops_the_start_and_is_named_without_its_value(name, value, problem, complete, monkeypatch):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="refuses to start") as error, TestClient(main.app):
        pass
    assert problem in str(error.value) and ";" not in str(error.value)  # Only the one that is wrong.
    assert "secret" not in str(error.value) and AUTH["X-FitCore-Internal-Token"] not in str(error.value)


# Product index

PRELOAD, EXPECTED = "FITCORE_AI_PRELOAD_PRODUCTS", "FITCORE_AI_EXPECTED_PRODUCTS"


@pytest.fixture
def product_loads(monkeypatch):
    """Every load of the product index, which holds three synthetic products."""
    loads = []
    monkeypatch.setattr(curated_products, "_processed_index", lambda: loads.append(1) or dict.fromkeys("abc"))
    for name in (PRELOAD, EXPECTED):
        monkeypatch.delenv(name, raising=False)
    return loads


def test_the_product_index_is_loaded_before_the_first_request(complete, product_loads, monkeypatch):
    monkeypatch.setenv(PRELOAD, "true")
    monkeypatch.setenv(EXPECTED, "3")
    with TestClient(main.app) as client:
        assert product_loads == [1]
        assert client.get("/api/ai/health").status_code == 200


@pytest.mark.parametrize("expected", [None, "", "2", "4", "three", "3.0", "-3"], ids=ascii)
def test_another_product_count_stops_the_start(expected, complete, product_loads, monkeypatch):
    monkeypatch.setenv(PRELOAD, "true")
    if expected is not None:
        monkeypatch.setenv(EXPECTED, expected)
    with pytest.raises(RuntimeError, match=f"3 products do not match {EXPECTED}"), TestClient(main.app):
        pytest.fail("The server started")


def test_an_absent_product_index_is_refused_even_when_zero_is_expected(complete, product_loads, monkeypatch):
    monkeypatch.setattr(curated_products, "_processed_index", dict)
    monkeypatch.setenv(PRELOAD, "true")
    monkeypatch.setenv(EXPECTED, "0")
    with pytest.raises(RuntimeError, match=EXPECTED), TestClient(main.app):
        pytest.fail("The server started")


@pytest.mark.parametrize("value", [None, "", "false", "1"], ids=ascii)
def test_without_an_explicit_true_the_product_index_stays_lazy(value, complete, product_loads, monkeypatch):
    monkeypatch.setenv(EXPECTED, "4")  # Would stop the start if it were checked.
    if value is not None:
        monkeypatch.setenv(PRELOAD, value)
    with TestClient(main.app):
        assert product_loads == []


def test_outside_isolated_mode_the_product_preload_is_ignored(complete, product_loads, monkeypatch):
    monkeypatch.delenv(ENV)
    monkeypatch.setenv(PRELOAD, "true")
    monkeypatch.setenv(EXPECTED, "4")
    with TestClient(main.app):
        assert product_loads == []


def test_without_the_variable_no_setting_is_required(monkeypatch):
    for name in (ENV, "APP_ENV", "FITCORE_AI_INTERNAL_TOKEN", "FITCORE_AI_CLAIM_URL", PATH_ENV, SHA256_ENV):
        monkeypatch.delenv(name, raising=False)
    assert isolation.require_safe_start() is None
