"""One paid push routine through the real app in production mode. Synthetic and offline.

Internal auth, the reservation, the signed claim, prompt building, validation and the receipt are the app's own code.
Only the two network peers are simulated: the backend's claim server below http.client, and OpenAI below httpx.
Any other connection attempt fails the test.

By default the tracked catalog is served from an in-memory SQLite database without a profile or workouts.

To check the file catalog, set both variables below and the app's own catalog settings, then run this file:
    FITCORE_SIM_PAYLOAD  JSON body as the backend sends it, with routineContext. Synthetic people only.
    FITCORE_SIM_CATALOG  SQLite file that holds the exercise_tier table and nothing else.
No dependency is overridden then, so a route that still opens the main database fails.
"""
import hashlib
import http.client
import json
import logging
import os
import re
import socket
import sqlite3
import threading
import time
from contextlib import closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from database import get_db
from engines.schemas import RecentSetRecord, UserProfileContext
from scripts.eval.nightqa import corpus
from scripts.eval.nightqa.run import synthetic_db
from tests.test_private_dispatch import Peer, http_reply, sign

OPERATOR = ("FITCORE_SIM_PAYLOAD", "FITCORE_SIM_CATALOG")
# Presence decides: a variable that is set but blank or wrong must fail, not run the default instead.
MODE = "file-catalog" if any(name in os.environ for name in OPERATOR) else "default"

# The backend's ROUTINE plan (BudgetFeature.java) and the headers it sends (PaidAiInterceptor.java).
MODEL, MAX_INPUT, MAX_OUTPUT = "gpt-5.4-mini", 98_304, 4_096
TOKEN = "sim-internal-token-" + "0123456789" * 2
PROVIDER_KEY = "offline-provider-fixture"
CLAIM_ADDRESS = ("100.64.0.7", 18081)
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
USAGE = {"prompt_tokens": 6180, "completion_tokens": 1432, "total_tokens": 7612}

MUSCLES = ["chest", "front-deltoids", "triceps"]
BODY = {
    "userId": "sim-member-7f3a", "targetSplitLabel": "push", "targetMuscles": MUSCLES, "readinessLevel": "normal",
    "timeAvailableMin": 60, "painAreas": [], "domsData": {}, "equipment": [], "goal": "hypertrophy", "userNote": None,
    "preferredExerciseIds": [], "unpreferredExerciseIds": [],
}
ENVIRONMENT = {
    "APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": PROVIDER_KEY,
    "FITCORE_AI_PAID_ENABLED": "true", "FITCORE_AI_INTERNAL_TOKEN": TOKEN,
    "FITCORE_AI_CLAIM_URL": "http://{}:{}/internal/ai/reservation".format(*CLAIM_ADDRESS),
    "ENABLE_FEEDBACK_AWARE_RANKING": "false", "ENABLE_RULE_CRITIC_TELEMETRY": "true", "WHISPER_PRELOAD": "false",
    "SUPPLEMENT_RAG_DB_PATH": str(corpus.ROOT / "data/chroma_db"), "HF_HUB_OFFLINE": "1",
    "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false", "PYTHON_DOTENV_DISABLED": "1",
}
DEFAULTED = ("OPENAI_ROUTINE_MODEL", "OPENAI_ROUTINE_MAX_TOKENS", "OPENAI_ROUTINE_TIMEOUT_SECONDS",
             "ROUTINE_CANDIDATE_POOL_SIZE")


# Network peers

class ClaimService(Peer):
    """The backend's private claim server (PrivateDispatchVerifier.java) with a ledger of held reservations."""
    CLAIM = re.compile(r"CLAIM\|([1-9][0-9]{0,10})\|[0-9a-f]{32}\|([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\|(.+)")

    def __init__(self):
        super().__init__()
        self.held, self.approved, self.strays = {}, [], []
        self.answer = self.decide

    def dial(self, address, timeout=None, source_address=None):
        if address != CLAIM_ADDRESS:
            self.refuse(address)
        return super().dial(address, timeout, source_address)

    def refuse(self, *target, **_):
        self.strays.append(target)
        raise ConnectionRefusedError("offline")

    def hold(self):
        rid = str(uuid4())
        self.held[rid] = f"ROUTINE|{MODEL}|{MAX_INPUT}|{MAX_OUTPUT}"
        return rid

    def decide(self, body):
        request, _, lines = self.wire[-1].partition(b"\r\n\r\n")[0].partition(b"\r\n")
        headers = http.client.parse_headers(BytesIO(lines + b"\r\n\r\n"))
        claim = self.CLAIM.fullmatch(body.decode("latin-1"))
        if (request == b"POST /internal/ai/reservation HTTP/1.1" and headers.get_all("Content-Type") == ["text/plain"]
                and headers.get_all("X-Fitcore-Mac") == [sign("fitcore-dispatch-v1:", body, TOKEN)]
                and claim and abs(time.time() - int(claim[1])) <= 30
                and self.held.pop(claim[2], None) == claim[3]):
            self.approved.append(claim[2])
            return http_reply("X-Fitcore-Mac: " + sign("fitcore-approved-v1:", body, TOKEN))
        return http_reply(status=403, content=b"")


class OpenAi:
    """Picks two listed candidates per muscle and answers with every field of the requested strict schema."""
    CANDIDATE = re.compile(r"^- (?P<name>.+) \(ID: (?P<id>[^,]+), score=[^,]+, movement_type=(?P<movement>\w+), "
                           r"primary=(?P<muscle>[^,]+), secondary=.*?, equipment=(?P<equipment>.*?), pain_triggers=", re.M)

    def __init__(self, claims):
        self.claims, self.requests, self.listed, self.plan = claims, [], [], None

    def reply(self, request):
        self.requests.append(request)
        if (request.method, str(request.url)) != ("POST", OPENAI_URL) or len(self.requests) > len(self.claims.approved):
            raise httpx.ConnectError("offline or not claimed", request=request)
        system = json.loads(request.content)["messages"][0]["content"]
        self.listed = [match.groupdict() for match in self.CANDIDATE.finditer(system)]
        picks = [pick for muscle in MUSCLES for pick in [c for c in self.listed if c["muscle"] == muscle][:2]]
        self.plan = {
            "total_estimated_time": 55, "summary_title": "밀기 근비대 루틴", "warnings": [],
            "rationale_summary": ["가슴 복합 운동을 먼저 하고 어깨와 삼두 운동으로 마무리합니다."],
            "exercises": [{
                "exercise_id": pick["id"], "exercise_name": pick["name"], "movement_pattern": None,
                "movement_type": pick["movement"], "primary_muscles": [pick["muscle"]],
                "equipment_type": pick["equipment"], "target_weight_kg": None, "target_reps": 10, "sets": 3,
                "rest_time_sec": 90, "target_rir": 2, "exercise_rationale": "근비대 목표와 밀기 부위에 맞는 후보입니다.",
                "substitution_candidates": [],
            } for pick in picks],
        }
        return httpx.Response(200, request=request, json={
            "id": "chatcmpl-sim", "object": "chat.completion", "model": MODEL + "-2026-03-17", "usage": USAGE,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "refusal": None, "content": json.dumps(self.plan, ensure_ascii=False)}}]})


@pytest.fixture
def network(monkeypatch):
    claims = ClaimService()
    claims.openai = OpenAi(claims)
    connect, socketpair, pairing = socket.socket.connect, socket.socketpair, threading.local()

    def pair(*args, **kwargs):
        # A Windows event loop connects to itself. No other loopback target, such as a local database, is allowed.
        pairing.active = True
        try:
            return socketpair(*args, **kwargs)
        finally:
            pairing.active = False

    monkeypatch.setattr(socket, "socketpair", pair)
    monkeypatch.setattr(socket.socket, "connect", lambda sock, address: (
        connect if getattr(pairing, "active", False) else claims.refuse)(sock, address))
    monkeypatch.setattr(socket.socket, "connect_ex", claims.refuse)
    monkeypatch.setattr(socket, "getaddrinfo", claims.refuse)
    monkeypatch.setattr(socket, "create_connection", claims.dial)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _, request: claims.openai.reply(request))
    yield claims
    assert claims.strays == []


# Wire contract of the file catalog mode

def assert_context_contract(body):
    """routineContext as agreed: exact envelope, snake_case below it, and a baseline as db_queries normalizes it."""
    context = body["routineContext"]
    assert context.keys() == {"version", "actorId", "profile", "recentSets"}
    assert type(context["version"]) is int and context["version"] == 1
    assert type(context["actorId"]) is str and context["actorId"] and context["actorId"] == body["userId"]
    assert type(context["recentSets"]) is list and len(context["recentSets"]) <= 90
    for item in context["recentSets"]:
        assert item.keys() <= RecentSetRecord.model_fields.keys()
        RecentSetRecord.model_validate_json(json.dumps(item), strict=True)
    profile = context["profile"]
    if profile is not None:
        assert profile.keys() <= UserProfileContext.model_fields.keys()
        UserProfileContext.model_validate_json(json.dumps(profile), strict=True)
        for area in profile.get("pain_areas", []):
            assert area.keys() <= {"area", "body_part", "side", "severity"}
        for load in profile.get("strength_baseline", {}).values():
            assert load.keys() <= {"exercise_id", "exercise_name_snapshot", "weight_kg", "reps"}


def example_context():
    load = {"exercise_id": "30", "exercise_name_snapshot": "바벨 벤치프레스", "weight_kg": 80.0, "reps": 8}
    return {
        "version": 1, "actorId": BODY["userId"],
        "profile": {"goal_type": "hypertrophy", "split_type": "PPL", "split_label": "push",
                    "experience_level": "intermediate", "strength_baseline": {"30": load, "바벨 벤치프레스": load},
                    "equipment_access": ["BARBELL"], "pain_areas": [{"body_part": "knee", "side": None}]},
        "recentSets": [{"exercise_id": "30", "exercise_name": "바벨 벤치프레스", "primary_muscle": "chest",
                        "weight_kg": 80.0, "reps": 8, "rir": 2.0, "rpe": None, "is_failure": False,
                        "equipment_type": "BARBELL", "movement_type": "COMPOUND"}],
    }


def test_the_context_contract_accepts_the_agreed_shape():
    context = example_context()
    assert_context_contract({**BODY, "routineContext": context})
    assert_context_contract({**BODY, "routineContext": {**context, "profile": None, "recentSets": []}})
    assert_context_contract({**BODY, "routineContext": {**context, "recentSets": context["recentSets"] * 90}})


@pytest.mark.parametrize("change", [
    pytest.param(lambda c: c.pop("profile"), id="profile-not-explicit"),
    pytest.param(lambda c: c.pop("recentSets"), id="no-recent-sets"),
    pytest.param(lambda c: c.update(recentSets=None), id="null-recent-sets"),
    pytest.param(lambda c: c.update(recentSets=c["recentSets"] * 91), id="91-recent-sets"),
    pytest.param(lambda c: c.update(email="sim"), id="extra-key"),
    pytest.param(lambda c: c.update(version=True), id="boolean-version"),
    pytest.param(lambda c: c.update(version=2), id="other-version"),
    pytest.param(lambda c: c.update(actorId="sim-member-other"), id="other-actor"),
    pytest.param(lambda c: c["profile"].update(goalType="hypertrophy"), id="camel-case-profile"),
    pytest.param(lambda c: c["profile"].update(pain_areas=[{"bodyPart": "knee"}]), id="camel-case-pain-area"),
    pytest.param(lambda c: c["profile"].update(strength_baseline=[{"exercise_id": "30"}]), id="raw-baseline-list"),
    pytest.param(lambda c: c["profile"]["strength_baseline"]["30"].update(workingWeightKg=80), id="raw-baseline-key"),
    pytest.param(lambda c: c["recentSets"][0].update(weightKg=80.0), id="camel-case-set"),
    pytest.param(lambda c: c["recentSets"][0].update(reps="8"), id="reps-as-text"),
])
def test_the_context_contract_rejects_anything_else(change):
    context = example_context()
    change(context)
    with pytest.raises((AssertionError, KeyError, ValueError)):
        assert_context_contract({**BODY, "routineContext": context})


# The app

def operator_inputs():
    paths = [Path(os.environ.get(name) or "missing") for name in OPERATOR]
    if not all(path.is_file() for path in paths):
        pytest.fail("Set both {} and {} to existing files".format(*OPERATOR))
    payload, catalog = paths
    body = json.loads(payload.read_text(encoding="utf-8-sig"))
    assert_context_contract(body)
    with closing(sqlite3.connect(catalog.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        items = db.execute("SELECT type, name FROM sqlite_master WHERE type <> 'index' AND name NOT LIKE 'sqlite_%'")
        assert [tuple(item) for item in items] == [("table", "exercise_tier")]
        rows = {str(row["id"]): dict(row) for row in db.execute("SELECT * FROM exercise_tier")}
    return body, rows, catalog


@pytest.fixture(params=[MODE])
def sim(request, network, monkeypatch):
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    for name in DEFAULTED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    import main

    monkeypatch.setattr(main, "supplement_rag", None)
    monkeypatch.setattr(main.app, "dependency_overrides", {})
    if request.param == "default":
        body, catalog, file, db = BODY, corpus.catalog(), None, synthetic_db()

        def session():
            with Session(db) as opened:
                yield opened

        main.app.dependency_overrides[get_db] = session
        request.addfinalizer(db.dispose)
    else:
        body, catalog, file = operator_inputs()

    def post(rid, **changes):
        return client.post("/api/ai/generate-routine", json=body, headers={
            "X-Fitcore-Internal-Token": TOKEN, "X-Fitcore-Reservation-Id": rid, "X-Fitcore-Model": MODEL,
            "X-Fitcore-Max-Input": str(MAX_INPUT), "X-Fitcore-Max-Output": str(MAX_OUTPUT), **changes})

    before = file and hashlib.sha256(file.read_bytes()).digest()
    with TestClient(main.app) as client:  # Also runs the app's own startup and shutdown.
        yield SimpleNamespace(post=post, body=body, catalog=catalog, claims=network, openai=network.openai)
    assert before == (file and hashlib.sha256(file.read_bytes()).digest())


def settled_tokens(response, rid):
    """PaidAiReceipt.java and BudgetReservation.java: None means that the backend keeps charging the full hold."""
    def single(name):
        values = response.headers.get_list("X-Fitcore-" + name)
        return values[0] if len(values) == 1 else ""

    tokens = single("Input-Tokens"), single("Output-Tokens")
    if (response.is_success and (single("Reservation-Id"), single("Usage")) == (rid, "SETTLED")
            and all(re.fullmatch("[1-9][0-9]{0,8}", value) for value in tokens)
            and int(tokens[0]) <= MAX_INPUT and int(tokens[1]) <= MAX_OUTPUT):
        return int(tokens[0]), int(tokens[1])
    return None


def assert_backend_stores(draft):
    """RoutineService.isUsable in the backend. A draft that fails it is replaced by the backend's own fallback."""
    assert draft["summaryTitle"].strip() and draft["rationaleSummary"] and draft["routineBlocks"]
    assert type(draft["warnings"]) is list
    for block in draft["routineBlocks"]:
        assert block["order"] > 0 and block["exerciseId"].strip() and block["exerciseName"].strip()
        assert block["prescription"]
        for index, planned in enumerate(block["prescription"], 1):
            assert planned["setIndex"] == index and planned["setType"].strip() and planned["targetReps"] > 0
            assert 0 <= planned["targetRestSec"] <= 600 and 0 <= (planned["targetRir"] or 0) <= 10  # null is accepted
            assert planned["targetWeightKg"] is None or 0 <= planned["targetWeightKg"] <= 500


def test_a_paid_push_routine_succeeds_and_settles(sim, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    rid = sim.claims.hold()
    response = sim.post(rid)
    assert response.status_code == 200, response.text
    draft = response.json()

    # The model's own valid routine, not a fallback and not repaired into another one.
    assert (draft["generationStatus"], draft["statusReasonCode"], draft["isFallback"]) == ("success", "none", False)
    assert_backend_stores(draft)
    planned = {exercise["exercise_id"]: exercise["exercise_name"] for exercise in sim.openai.plan["exercises"]}
    blocks = draft["routineBlocks"]
    assert len(blocks) == len(planned) == 6
    assert {block["exerciseId"]: block["exerciseName"] for block in blocks} == planned
    assert draft["summaryTitle"] == sim.openai.plan["summary_title"] and draft["warnings"] == []
    assert {block["primaryMuscles"][0] for block in blocks} == set(MUSCLES)
    assert 30 <= draft["totalEstimatedTime"] <= 60
    assert all(sim.catalog[item["id"]]["primary_muscle"] == item["muscle"] for item in sim.openai.listed)

    # One signed claim, then one bounded call.
    assert sim.claims.approved == [rid] and len(sim.claims.dials) == 1
    [request] = sim.openai.requests
    sent = json.loads(request.content)
    assert (sent["model"], sent["max_completion_tokens"]) == ("gpt-5.4-mini", 4096)
    assert (sent["store"], sent["reasoning_effort"]) == (False, "none")
    assert request.headers["authorization"] == f"Bearer {PROVIDER_KEY}"
    assert not [name for name in request.headers if name.startswith("x-fitcore")]
    schema = sent["response_format"]["json_schema"]
    assert schema["strict"] is True and sim.openai.plan.keys() == set(schema["schema"]["required"])
    assert sim.openai.plan["exercises"][0].keys() == set(schema["schema"]["$defs"]["LLMExercisePlan"]["required"])

    # The backend settles what the provider reported.
    assert settled_tokens(response, rid) == (USAGE["prompt_tokens"], USAGE["completion_tokens"])

    # The request and its personal context reach the prompt.
    system = sent["messages"][0]["content"]
    asked = dict(re.findall(r"^- (\w+): (.+)$", system.partition("[HARD CONSTRAINTS]")[0], re.M))
    assert (asked["goal"], asked["timeAvailableMin"], asked["readinessLevel"], asked["target_split_label"]) == (
        "hypertrophy", "60", "normal", "push")
    assert sorted(asked["target_muscles"].split(", ")) == sorted(MUSCLES)
    context = sim.body.get("routineContext") or {"profile": None, "recentSets": []}
    trained = {item["exercise_name"] for item in context["recentSets"]}
    assert ("\n\n[USER PROFILE]\n" in system) == (context["profile"] is not None)
    assert ("\n\n[RECENT SETS - reference only]\n" in system) == bool(trained)
    assert all(f"\n- {name}: " in system for name in trained)

    # Nothing personal or secret goes anywhere else.
    assert draft.keys() == {"routineDraftId", "generationStatus", "statusReasonCode", "isFallback", "totalEstimatedTime",
                            "summaryTitle", "rationaleSummary", "routineBlocks", "warnings"}
    private = {TOKEN, PROVIDER_KEY, sim.body["userId"], "routineContext", "recentSets", "actorId"}
    unlogged = {*private, *trained, rid, "strength_baseline", "experience_level", "exercise_name"}
    logs = caplog.text + "".join(capfd.readouterr())
    assert "[Telemetry]" in logs and not [text for text in unlogged if text in logs]
    assert not [text for text in private if text in response.text or text in str(response.headers)]
    assert not [text for text in {*private, rid} if text in request.content.decode()]

    # The reservation is spent. A second request with it reaches the claim service but not the model.
    again = sim.post(rid)
    assert again.headers["X-Fitcore-Usage"] == "UNKNOWN" and settled_tokens(again, rid) is None
    assert len(sim.claims.dials) == 2 and len(sim.openai.requests) == 1


def test_a_wrong_internal_token_reaches_neither_peer(sim):
    response = sim.post(sim.claims.hold(), **{"X-Fitcore-Internal-Token": TOKEN[:-1] + "x"})
    assert response.status_code == 403 and response.json() == {"detail": "Forbidden"}
    assert sim.claims.dials == [] and sim.openai.requests == []


def test_a_reservation_the_backend_does_not_hold_is_never_dispatched(sim):
    rid = str(uuid4())
    response = sim.post(rid)
    assert response.json()["isFallback"] is True and settled_tokens(response, rid) is None
    assert response.headers["X-Fitcore-Usage"] == "UNKNOWN"
    assert len(sim.claims.dials) == 1 and sim.openai.requests == []
