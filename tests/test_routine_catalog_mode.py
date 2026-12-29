"""Catalog mode of POST /api/ai/generate-routine: only the authenticated backend supplies personal context.

Offline. The catalog file, the parser and the access middleware are real. SQL raises on any use.
"""
import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from database import get_db
from dev_logs import dev_log_buffer
from engines import ai_budget, routine_pipeline
from engines.openai_runtime import settings_for
from engines.schemas import RoutineDraftResponse, RoutineRequest

URL = "/api/ai/generate-routine"
TOKEN = "offline-internal-" * 3
PATH, SHA256 = "FITCORE_AI_EXERCISE_CATALOG_PATH", "FITCORE_AI_EXERCISE_CATALOG_SHA256"
USER = "user-1229"
PRIVATE = "PRIVATE-MARKER"  # In every free-text field of the context


class NoSql:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(f"SQL session used: {name}")


def context(**changes):
    return {
        "version": 1,
        "actorId": USER,
        "profile": {
            "goal_type": "strength",
            "split_type": f"{PRIVATE}-split",
            "split_label": None,
            "experience_level": f"{PRIVATE}-level",
            "strength_baseline": [
                {"exerciseId": "7", "exerciseNameSnapshot": f"{PRIVATE}-lift", "workingWeightKg": 82.5, "reps": 5}],
            "equipment_access": ["BARBELL"],
            "pain_areas": [{"body_part": f"{PRIVATE}-pain", "side": "left", "severity": "mild"}],
        },
        "recentSets": [{
            "exercise_id": "7", "exercise_name": f"{PRIVATE}-set", "primary_muscle": "chest", "weight_kg": 80,
            "reps": 6, "rir": 2, "rpe": None, "is_failure": False, "equipment_type": "BARBELL",
            "movement_type": "COMPOUND"}],
        **changes,
    }


def body(**changes):
    return {"userId": USER, "targetMuscles": ["chest"], "timeAvailableMin": 40, "routineContext": context(), **changes}


def paid_headers():
    settings = settings_for("routine")
    return {
        "X-Fitcore-Internal-Token": TOKEN, "X-Fitcore-Reservation-Id": str(uuid4()),
        "X-Fitcore-Model": settings.model, "X-Fitcore-Max-Input": "200000",
        "X-Fitcore-Max-Output": str(settings.max_tokens),
    }


@pytest.fixture
def client(monkeypatch):
    """An authenticated production server without a catalog file."""
    for name, value in {"APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "offline",
                        "FITCORE_AI_INTERNAL_TOKEN": TOKEN, "FITCORE_AI_PAID_ENABLED": "true"}.items():
        monkeypatch.setenv(name, value)
    for name in (PATH, SHA256, "FITCORE_AI_CLAIM_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ai_budget, "claim_dispatch", lambda hold: None)
    monkeypatch.setattr(ai_budget, "_may_report_unused", lambda reservation_id: True)
    monkeypatch.setitem(main.app.dependency_overrides, get_db, NoSql)
    return TestClient(main.app)


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    """A valid catalog file, configured the way the server expects it."""
    module = pytest.importorskip("engines.exercise_catalog")
    pytest.importorskip("engines.routine_context")
    path = tmp_path / "exercises.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"CREATE TABLE exercise_tier ({', '.join(module.COLUMNS)})")
        connection.executemany(
            f"INSERT INTO exercise_tier VALUES ({', '.join('?' * len(module.COLUMNS))})",
            [(i, f"가슴 운동 {i}", f"Chest Exercise {i}", "chest", None, "BARBELL", 1, 1, "none", "COMPOUND", None)
             for i in range(1, 175)])
    monkeypatch.setenv(PATH, str(path))
    monkeypatch.setenv(SHA256, hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.fixture
def generated(monkeypatch):
    """Records what reaches the pipeline."""
    calls = []

    def generate(req, db, **kwargs):
        calls.append((req, db, kwargs))
        return RoutineDraftResponse(
            generation_status="success", status_reason_code="none", is_fallback=False, summary_title="루틴",
            rationale_summary=[], routine_blocks=[])

    monkeypatch.setattr(main, "generate_smart_routine", generate)
    return calls


@pytest.fixture
def nothing_private(caplog, capfd):
    """Asserts that neither the response nor any log or output holds personal context."""
    caplog.set_level(logging.DEBUG)

    def check(response):
        streams = capfd.readouterr()
        for text in (response.text, str(response.headers), caplog.text, streams.out, streams.err,
                     "\n".join(dev_log_buffer.tail(300))):
            assert PRIVATE not in text and USER not in text

    return check


def test_context_of_the_authenticated_backend_replaces_sql(client, catalog, generated, nothing_private):
    response = client.post(URL, headers=paid_headers(), json=body())

    assert response.status_code == 200
    assert "routineContext" not in response.text and "recentSets" not in response.text
    [(req, db, passed)] = generated
    assert db is None
    assert req.user_id == USER and req.target_muscles == ["chest"] and req.time_available_min == 40
    assert req.routine_context is None and PRIVATE not in repr(req) and PRIVATE not in str(req.model_dump())
    lift = {"exercise_id": "7", "exercise_name_snapshot": f"{PRIVATE}-lift", "weight_kg": 82.5, "reps": 5}
    assert passed["profile"].goal_type == "strength"
    assert passed["profile"].strength_baseline == {"7": lift, f"{PRIVATE}-lift": lift}
    assert [(s.exercise_name, s.weight_kg, s.reps) for s in passed["recent_sets"]] == [(f"{PRIVATE}-set", 80, 6)]
    nothing_private(response)


def test_explicitly_empty_context_is_not_filled_from_sql(client, catalog, generated):
    response = client.post(
        URL, headers=paid_headers(), json=body(routineContext=context(profile=None, recentSets=[])))
    assert response.status_code == 200
    assert generated[0][1:] == (None, {"profile": None, "recent_sets": []})


def without(key):
    return {name: value for name, value in context().items() if name != key}


@pytest.mark.parametrize("changes", [
    pytest.param({"routineContext": None}, id="null"),
    pytest.param({"routineContext": {}}, id="empty"),
    pytest.param({"routineContext": f"{PRIVATE}"}, id="not-an-object"),
    pytest.param({"routineContext": [context()]}, id="list"),
    *(pytest.param({"routineContext": without(key)}, id=f"no-{key}") for key in context()),
    pytest.param({"routineContext": context(note=PRIVATE)}, id="unknown-key"),
    pytest.param({"routineContext": context(version=2)}, id="version-2"),
    pytest.param({"routineContext": context(version=True)}, id="version-true"),
    pytest.param({"routineContext": context(actorId=f"{PRIVATE}-other")}, id="other-actor"),
    pytest.param({"routineContext": context(actorId=f"{USER} ")}, id="padded-actor"),
    pytest.param({"userId": "someone-else"}, id="other-user"),
    pytest.param({"userId": None}, id="null-user"),
    pytest.param({"userId": None, "routineContext": context(actorId=None)}, id="both-null"),
    pytest.param({"userId": "", "routineContext": context(actorId="")}, id="both-empty"),
    pytest.param({"routineContext": context(recentSets=None)}, id="null-sets"),
    pytest.param({"routineContext": context(recentSets=context()["recentSets"] * 91)}, id="91-sets"),
    pytest.param({"routineContext": context(recentSets=[{"exerciseName": PRIVATE, "reps": 5}])}, id="camel-set"),
    pytest.param({"routineContext": context(profile={"goalType": PRIVATE, "splitType": PRIVATE})}, id="camel-profile"),
])
def test_invalid_context_is_refused_without_a_trace(client, catalog, generated, nothing_private, changes):
    response = client.post(URL, headers=paid_headers(), json=body(**changes))
    assert response.status_code == 422
    assert not generated
    nothing_private(response)


def test_ninety_sets_are_accepted_and_the_context_is_required(client, catalog, generated):
    sets = context()["recentSets"] * 90
    assert client.post(
        URL, headers=paid_headers(), json=body(routineContext=context(recentSets=sets))).status_code == 200
    assert len(generated.pop()[2]["recent_sets"]) == 90

    missing = body()
    del missing["routineContext"]
    response = client.post(URL, headers=paid_headers(), json=missing)
    assert response.status_code == 422 and response.json() == {"detail": "Invalid routine context"}
    assert not generated


@pytest.mark.parametrize("configured", [
    {PATH: ""}, {SHA256: ""}, {PATH: "", SHA256: ""}, {PATH: "relative.sqlite"}, {SHA256: "0" * 64}])
def test_presence_of_either_setting_closes_the_routine(client, generated, nothing_private, monkeypatch, configured):
    for name, value in configured.items():
        monkeypatch.setenv(name, value)
    response = client.post(URL, headers=paid_headers(), json=body())
    assert response.status_code == 500 and response.json() == {"detail": "Routine generation unavailable"}
    assert not generated
    nothing_private(response)


@pytest.mark.parametrize("damage", ["changed", "deleted", "no-checksum", "no-path"])
def test_unverified_catalog_file_closes_the_routine(client, catalog, generated, monkeypatch, damage):
    if damage == "changed":
        catalog.write_bytes(catalog.read_bytes() + b"\0")
    elif damage == "deleted":
        catalog.unlink()
    else:
        monkeypatch.delenv(SHA256 if damage == "no-checksum" else PATH)
    assert client.post(URL, headers=paid_headers(), json=body()).status_code == 500
    assert not generated


def test_catalog_that_reports_nothing_configured_closes_the_routine(client, catalog, generated, monkeypatch):
    monkeypatch.setattr("engines.exercise_catalog.configured_catalog", lambda: None)
    assert client.post(URL, headers=paid_headers(), json=body()).status_code == 500
    assert not generated


def make_keyless(monkeypatch):
    """Local development, where the middleware admits everyone."""
    monkeypatch.setenv("APP_ENV", "local")
    for name in ("OPENAI_API_KEY", "FITCORE_AI_INTERNAL_TOKEN", "FITCORE_AI_PAID_ENABLED"):
        monkeypatch.delenv(name)


@pytest.mark.parametrize("keyless", [False, True])
@pytest.mark.parametrize("dropped", [None, "X-Fitcore-Reservation-Id", "X-Fitcore-Internal-Token"])
def test_catalog_mode_needs_a_verified_token_and_hold(client, generated, monkeypatch, keyless, dropped):
    monkeypatch.setenv(PATH, "")
    if keyless:
        make_keyless(monkeypatch)
    elif dropped is None:
        monkeypatch.delenv("FITCORE_AI_PAID_ENABLED")
    headers = {name: value for name, value in paid_headers().items() if name != dropped}
    response = client.post(URL, headers=headers, json=body())
    assert response.status_code == 403 and response.json() == {"detail": "Forbidden"}
    assert not generated


def test_valid_catalog_and_context_do_not_replace_authentication(client, catalog, generated, monkeypatch):
    make_keyless(monkeypatch)
    assert client.post(URL, headers=paid_headers(), json=body()).status_code == 403
    with pytest.raises(main.HTTPException) as error:  # Without the middleware
        main.api_generate_routine(RoutineRequest(**body()), NoSql())
    assert error.value.status_code == 403
    assert not generated


@pytest.mark.parametrize("keyless", [False, True])
@pytest.mark.parametrize("sent", [None, context(), {"actorId": "someone-else"}])
def test_without_a_catalog_file_sql_decides_and_client_context_is_dropped(
        client, generated, monkeypatch, keyless, sent):
    if keyless:
        make_keyless(monkeypatch)
    asked = []
    monkeypatch.setattr(main, "get_user_profile_context", lambda db, user: asked.append((db, user)) or "sql profile")
    monkeypatch.setattr(main, "get_recent_sets", lambda db, user: asked.append((db, user)) or ["sql set"])
    response = client.post(URL, headers=paid_headers(), json=body(routineContext=sent))
    assert response.status_code == 200
    [(req, db, passed)] = generated
    assert isinstance(db, NoSql) and asked == [(db, USER)] * 2
    assert passed == {"profile": "sql profile", "recent_sets": ["sql set"]}
    assert getattr(req, "routine_context", None) is None and PRIVATE not in repr(req)


@pytest.mark.parametrize("answer", ["error", "echo"])
def test_context_only_reaches_the_model_request(client, catalog, monkeypatch, nothing_private, answer):
    """The whole pipeline runs, and only the outbound transport and the candidate query are replaced."""
    from engines.exercise_catalog import configured_catalog
    monkeypatch.setenv("ENABLE_FEEDBACK_AWARE_RANKING", "true")
    monkeypatch.setenv("ENABLE_RULE_CRITIC_TELEMETRY", "true")
    monkeypatch.setattr(routine_pipeline, "get_candidate_exercises", lambda *args: configured_catalog())
    sent = []

    def post(url, **kwargs):
        sent.append(json.dumps(kwargs["json"], ensure_ascii=False))
        content = "" if answer == "error" else f"not JSON {PRIVATE}"
        return httpx.Response(500 if answer == "error" else 200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {"content": content}}]})

    monkeypatch.setattr(httpx, "post", post)
    response = client.post(URL, headers=paid_headers(), json=body())
    assert response.status_code == 200 and response.json()["routineBlocks"]
    assert len(sent) == 1 and f"{PRIVATE}-set" in sent[0] and f"{PRIVATE}-lift" in sent[0]
    assert "actorId" not in sent[0] and USER not in sent[0]
    nothing_private(response)
