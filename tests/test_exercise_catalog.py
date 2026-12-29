"""The routine's exercise catalog: verified file or nothing. Synthetic and offline.

The user database here has the profile, history and feedback tables but no exercise_tier, which is the
production fault. Claims and model replies come from memory, so no test opens a connection.
"""
import hashlib
import json
import re
import socket
import sqlite3
from contextlib import closing
from unittest import mock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

import database

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    import main
    from engines import exercise_catalog
from engines.db_queries import get_candidate_exercises, get_recent_sets
from engines.exercise_catalog import CATALOG_ROWS, COLUMNS, PATH_ENV, SHA256_ENV, ExerciseCatalogError
from engines.registry import MUSCLE_SLUGS
from engines.schemas import PainAreaEntry
from models.routine_feedback import RoutineFeedback
from scripts.build_exercise_catalog import spreadsheet_rows, write_catalog
from tests.test_paid_readiness import AUTH, KEY as MODEL_KEY, PATH as READINESS, TOKEN
from tests.test_private_dispatch import URL, Peer, http_reply, sign

PUSH = ("chest", "front-deltoids", "triceps")
BODY = {"userId": "new-user", "targetSplitLabel": "push", "targetMuscles": list(PUSH), "timeAvailableMin": 60,
        "readinessLevel": "normal", "goal": "hypertrophy"}
OTHER_FEATURES = ["DIET", "WORKOUT", "SUPPLEMENT"]


def synthetic_rows():
    muscles = sorted(MUSCLE_SLUGS)
    kinds = [("BARBELL", "COMPOUND"), ("DUMBBELL", "COMPOUND"), ("CABLE", "ISOLATION"), ("MACHINE", "ISOLATION")]
    rows = []
    for number in range(1, CATALOG_ROWS + 1):
        equipment, movement = kinds[(number // len(muscles)) % len(kinds)]
        muscle = muscles[number % len(muscles)]
        rows.append({
            "id": number, "name_kr": f"합성 운동 {number}", "name_en": f"Synthetic Move {number}",
            "primary_muscle": muscle, "secondary_muscle": None, "equipment_req": equipment, "difficulty_tier": 2,
            "efficiency_tier": 1 + number % 5, "pain_triggers": muscle, "movement_type": movement,
            "substitute_exercise_ids": None})
    return rows


def of_muscle(muscle):
    return [row for row in synthetic_rows() if row["primary_muscle"] == muscle]


class World:
    """One in-memory claim service and model below the real app, on a user database without a catalog table."""
    def __init__(self, monkeypatch, folder):
        self.monkeypatch, self.folder, self.sent = monkeypatch, folder, []
        self.peer = Peer()
        self.peer.answer = lambda body: http_reply("X-Fitcore-Mac: " + sign("fitcore-approved-v1:", body, TOKEN))
        self.reply = self.routine_reply

    def claims(self):
        return [body for body in self.peer.bodies() if body.startswith(b"CLAIM|")]

    def configure(self, rows=None, **changes):
        path = self.folder / f"catalog-{uuid4()}.sqlite"
        digest = write_catalog(synthetic_rows() if rows is None else rows, path)
        self.monkeypatch.setenv(PATH_ENV, str(changes.get("path", path)))
        self.monkeypatch.setenv(SHA256_ENV, changes.get("sha256", digest))
        return path

    def model(self, url, **kwargs):
        self.sent.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": kwargs["json"]["model"],
            "usage": {"prompt_tokens": 900, "completion_tokens": 300, "total_tokens": 1200},
            "choices": [{"finish_reason": "stop", "message": {"content": self.reply(kwargs["json"])}}]})

    def routine_reply(self, payload):
        """Two offered exercises per muscle, as a model that follows the prompt would answer."""
        offered = re.findall(r"^- (.+?) \(ID: (\d+), .*?primary=([a-z-]+),", payload["messages"][0]["content"], re.M)
        picks = [pick for muscle in PUSH for pick in [o for o in offered if o[2] == muscle][:2]]
        return json.dumps({
            "total_estimated_time": 55, "summary_title": "합성 밀기 루틴", "rationale_summary": ["합성 응답"],
            "warnings": [], "exercises": [{
                "exercise_id": number, "exercise_name": name, "movement_pattern": None, "movement_type": "COMPOUND",
                "primary_muscles": [muscle], "equipment_type": None, "target_weight_kg": None, "target_reps": 10,
                "sets": 3, "rest_time_sec": 90, "target_rir": 2, "exercise_rationale": "합성 근거",
                "substitution_candidates": []} for name, number, muscle in picks]}, ensure_ascii=False)

    def post(self, route="generate-routine", body=None, model="gpt-5.4-mini", limits=("98304", "4096")):
        return TestClient(main.app).post(f"/api/ai/{route}", json=BODY if body is None else body, headers={
            **AUTH, "X-Fitcore-Reservation-Id": str(uuid4()), "X-Fitcore-Model": model,
            "X-Fitcore-Max-Input": limits[0], "X-Fitcore-Max-Output": limits[1]})

    def ready(self):
        response = TestClient(main.app).get(READINESS, headers=AUTH)
        assert response.status_code == 200
        return response.json()["readyFeatures"]

    def refuses_the_routine(self):
        response = self.post()
        assert (response.status_code, response.json()) == (500, {"detail": "Routine generation unavailable"})
        assert response.headers["x-fitcore-usage"] == "UNUSED"
        assert self.sent == [] and self.claims() == []
        assert self.ready() == OTHER_FEATURES
        return True


@pytest.fixture
def world(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    monkeypatch.setattr(socket, "create_connection", world.peer.dial)
    monkeypatch.setattr(httpx, "post", world.model)
    for feature in ("ROUTINE", "DIET", "NLP", "SUPPLEMENT"):
        for suffix in ("MODEL", "MAX_TOKENS", "TIMEOUT_SECONDS"):
            monkeypatch.delenv(f"OPENAI_{feature}_{suffix}", raising=False)
    for name in (PATH_ENV, SHA256_ENV, "SUPPLEMENT_DOCUMENTS_ONLY", "ENABLE_FEEDBACK_AWARE_RANKING"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {"APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": MODEL_KEY,
                        "FITCORE_AI_INTERNAL_TOKEN": TOKEN, "FITCORE_AI_PAID_ENABLED": "true",
                        "FITCORE_AI_CLAIM_URL": URL}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("engines.paid_readiness._EXPIRES_AT", float("inf"))

    engine = create_engine(f"sqlite:///{(tmp_path / 'users.db').as_posix()}")
    with engine.begin() as connection:
        for table in (
            "user_profiles (user_id, goal_type, split_type, split_label, experience_level, strength_baseline,"
            " equipment_access, pain_areas)",
            "workout_sessions (workout_session_id, user_id, workout_date)",
            "workout_sets (workout_session_id, exercise_id, exercise_name_snapshot, weight_kg, reps, rir, rpe,"
            " is_failure, set_type, created_at)",
        ):
            connection.exec_driver_sql(f"CREATE TABLE {table}")
        connection.exec_driver_sql(
            "INSERT INTO user_profiles VALUES ('new-user', 'hypertrophy', 'PPL', 'push', 'intermediate', '{}', '[]', '[]')")
    RoutineFeedback.__table__.create(engine)
    world.sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", world.sessions)
    yield world
    engine.dispose()


# The fault

def test_without_a_file_the_missing_table_stops_the_routine_before_any_claim(world):
    with world.sessions() as db, pytest.raises(OperationalError, match="no such table: exercise_tier"):
        get_candidate_exercises(db, list(PUSH), [], [])
    assert world.refuses_the_routine()


# The repair

def test_the_push_routine_is_dispatched_once_from_the_verified_file(world):
    path = world.configure()
    before = path.read_bytes()
    assert world.ready() == ["ROUTINE", *OTHER_FEATURES]

    response = world.post()
    draft = response.json()
    assert response.status_code == 200
    assert (draft["generationStatus"], draft["isFallback"], draft["statusReasonCode"]) == ("success", False, "none")
    assert response.headers["x-fitcore-usage"] == "SETTLED"
    assert [response.headers[f"x-fitcore-{name}-tokens"] for name in ("input", "output")] == ["900", "300"]
    [claim] = world.claims()
    assert claim.decode().split("|")[4:] == ["ROUTINE", "gpt-5.4-mini", "98304", "4096"]
    assert len(world.sent) == 1 and world.sent[0]["model"] == "gpt-5.4-mini"

    catalog = {str(row["id"]): row for row in synthetic_rows()}
    blocks = draft["routineBlocks"]
    assert {catalog[block["exerciseId"]]["primary_muscle"] for block in blocks} == set(PUSH)
    assert all(catalog[block["exerciseId"]]["name_kr"] == block["exerciseName"] for block in blocks)
    assert 0 < draft["totalEstimatedTime"] <= 60
    assert path.read_bytes() == before
    assert sorted(p.name for p in world.folder.iterdir()) == sorted([path.name, "users.db"])


def test_the_tracked_spreadsheet_builds_a_file_that_serves_the_same_request(world):
    world.configure(spreadsheet_rows())
    response = world.post()
    assert response.json()["isFallback"] is False and len(world.sent) == len(world.claims()) == 1
    known = {str(row["id"]) for row in spreadsheet_rows() if row["primary_muscle"] in PUSH}
    assert {block["exerciseId"] for block in response.json()["routineBlocks"]} <= known


# Fail closed. The table in the user database is valid here, so any fallback to it would show.

def with_table(world):
    with closing(sqlite3.connect(world.folder / "users.db")) as connection, connection:
        connection.execute(f"CREATE TABLE exercise_tier ({', '.join(COLUMNS)})")
        connection.executemany(f"INSERT INTO exercise_tier VALUES ({', '.join('?' * len(COLUMNS))})",
                               [tuple(row.values()) for row in synthetic_rows()])


def changed(**values):
    rows = synthetic_rows()
    rows[40].update(values)
    return rows


@pytest.mark.parametrize("rows", [
    pytest.param([], id="empty"), pytest.param(synthetic_rows()[:-1], id="173-rows"),
    pytest.param([*synthetic_rows(), {**synthetic_rows()[0], "id": 175}], id="175-rows"),
    pytest.param(changed(id=1), id="duplicate-id"), pytest.param(changed(id="41"), id="text-id"),
    pytest.param(changed(id=None), id="no-id"), pytest.param(changed(name_kr=" "), id="no-name"),
    pytest.param(changed(primary_muscle="CHEST_UPPER"), id="unknown-muscle"),
    pytest.param(changed(equipment_req=None), id="no-equipment"), pytest.param(changed(pain_triggers=""), id="no-pain"),
    pytest.param(changed(efficiency_tier=None), id="no-tier"), pytest.param(changed(name_en=b"\xff"), id="bytes"),
])
def test_a_file_with_the_right_checksum_and_wrong_rows_closes_the_routine(world, rows):
    with_table(world)
    world.configure(rows)
    assert world.refuses_the_routine()


@pytest.mark.parametrize("content", [
    pytest.param(b"", id="zero-bytes"), pytest.param(b"id,name_kr\n1,x\n", id="not-sqlite"),
    pytest.param(None, id="missing"), pytest.param("folder", id="folder"),
    pytest.param("CREATE TABLE other (id)", id="no-table"),
    pytest.param("CREATE TABLE exercise_tier (id, name_kr)", id="missing-columns"),
])
def test_an_unreadable_file_closes_the_routine_and_is_never_created(world, content):
    with_table(world)
    path, digest = world.folder / "broken.sqlite", "0" * 64
    if content == "folder":
        path.mkdir()
    elif isinstance(content, str):
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(content)
    elif content is not None:
        path.write_bytes(content)
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    world.monkeypatch.setenv(PATH_ENV, str(path))
    world.monkeypatch.setenv(SHA256_ENV, digest)
    assert world.refuses_the_routine()
    assert path.exists() is (content is not None)


@pytest.mark.parametrize("change", [
    {"sha256": "0" * 64}, {"sha256": ""}, {"sha256": "f" * 63}, {"sha256": "g" * 64},
    {"path": ""}, {"path": "catalog.sqlite"}, {"path": ":memory:"},
], ids=str)
def test_a_wrong_or_partial_setting_closes_the_routine(world, change):
    with_table(world)
    world.configure(**change)
    assert world.refuses_the_routine()


@pytest.mark.parametrize("unset", [PATH_ENV, SHA256_ENV])
def test_one_setting_without_the_other_never_selects_the_table(world, unset):
    with_table(world)
    world.configure()
    world.monkeypatch.delenv(unset)
    assert world.refuses_the_routine()


def test_a_file_edited_after_it_was_approved_closes_the_routine(world):
    path = world.configure()
    assert "ROUTINE" in world.ready()
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE exercise_tier SET pain_triggers = 'none' WHERE id = 5")
    assert world.refuses_the_routine()


def test_the_reason_is_logged_without_the_path(world, caplog):
    path = world.configure(sha256="0" * 64)
    assert "ROUTINE" not in world.ready()
    assert "checksum mismatch" in caplog.text and path.name not in caplog.text


def test_an_uppercase_checksum_is_the_same_checksum(world):
    path = world.configure()
    world.monkeypatch.setenv(SHA256_ENV, hashlib.sha256(path.read_bytes()).hexdigest().upper())
    assert "ROUTINE" in world.ready()


# What stays as it was

def test_the_sql_table_still_serves_the_routine_but_is_not_reported_ready(world):
    with_table(world)
    assert world.post().json()["isFallback"] is False and len(world.sent) == 1
    assert world.ready() == OTHER_FEATURES


def test_another_paid_route_ignores_a_broken_catalog(world):
    world.configure(sha256="0" * 64)
    world.reply = lambda payload: '{"diet_logs":[],"workout_logs":[],"overall_summary":"기록 없음"}'
    response = world.post("parse-log", {"text": "쉬는 날"}, "gpt-5.4-nano", ("32768", "1536"))
    assert response.status_code == 200 and response.headers["x-fitcore-usage"] == "SETTLED"
    assert [claim.decode().split("|")[4] for claim in world.claims()] == ["WORKOUT"]


@pytest.mark.parametrize("table", ["user_profiles", "workout_sessions"])
def test_the_file_does_not_hide_a_missing_user_table(world, table):
    """Saved injuries come from the profile, so a routine without it must not be generated."""
    world.configure()
    with closing(sqlite3.connect(world.folder / "users.db")) as connection, connection:
        connection.execute(f"DROP TABLE {table}")
    response = world.post()
    assert response.status_code == 500 and response.headers["x-fitcore-usage"] == "UNUSED"
    assert world.sent == [] and world.claims() == []


def test_feedback_is_stored_in_the_user_database_and_still_ranks_the_file(world):
    path = world.configure()
    before = path.read_bytes()
    chest = [str(row["id"]) for row in of_muscle("chest")]
    world.monkeypatch.setenv("ENABLE_FEEDBACK_AWARE_RANKING", "true")

    def score(exercise_id):
        world.post()
        return int(re.search(rf"\(ID: {exercise_id}, score=(-?\d+)", world.sent[-1]["messages"][0]["content"])[1])

    neutral = score(chest[0])
    for _ in range(10):
        stored = TestClient(main.app).post("/api/ai/routine-feedback", headers=AUTH, json={
            "routine_draft_id": "synthetic", "user_id": "new-user", "completed": True, "rating": 5,
            "edited_exercises": [{"original_exercise_id": "999", "replacement_exercise_id": chest[0],
                                  "reason": "other"}]})
        assert stored.status_code == 201
    assert score(chest[0]) > neutral
    assert path.read_bytes() == before


# Queries on verified rows

def test_history_finds_its_exercise_by_id_then_by_name(world):
    first, second, third = of_muscle("chest")[:3]
    with closing(sqlite3.connect(world.folder / "users.db")) as connection, connection:
        connection.execute("INSERT INTO workout_sessions VALUES ('s1', 'lifter', '2026-12-28')")
        connection.executemany("INSERT INTO workout_sets VALUES ('s1', ?, ?, 60, 8, 2, NULL, 0, ?, ?)", [
            (str(first["id"]), "예전 이름", "working", 5), (None, second["name_kr"], "working", 4),
            ("legacy", f" {third['name_en'].upper()} ", "working", 3), (None, "없는 운동", "working", 2),
            (str(first["id"]), first["name_kr"], "warmup", 1)])
    world.configure()
    with world.sessions() as db:
        records = get_recent_sets(db, "lifter")
    assert [(r.primary_muscle, r.equipment_type, r.movement_type) for r in records] == [
        *((row["primary_muscle"], row["equipment_req"], row["movement_type"]) for row in (first, second, third)),
        (None, None, None)]
    assert [(r.exercise_id, r.weight_kg, r.reps, r.rir) for r in records][:2] == [
        (str(first["id"]), 60.0, 8, 2.0), (None, 60.0, 8, 2.0)]
    assert world.post(body={**BODY, "userId": "lifter"}).json()["isFallback"] is False


def test_the_file_and_the_table_give_the_same_candidates(world):
    rows = synthetic_rows()
    blocked = next(row for row in rows if row["primary_muscle"] == "chest" and row["equipment_req"] == "BARBELL")
    blocked["substitute_exercise_ids"] = str(of_muscle("back-deltoids")[1]["id"])
    with closing(sqlite3.connect(world.folder / "users.db")) as connection, connection:
        connection.execute(f"CREATE TABLE exercise_tier ({', '.join(COLUMNS)})")
        connection.executemany(f"INSERT INTO exercise_tier VALUES ({', '.join('?' * len(COLUMNS))})",
                               [tuple(row.values()) for row in rows])
    questions = [(list(PUSH), [], []), (["chest"], ["BARBELL"], []),
                 (list(PUSH), ["CABLE"], [PainAreaEntry(body_part="triceps")]), (["unknown"], [], [])]
    with world.sessions() as db:
        from_table = [get_candidate_exercises(db, *question) for question in questions]
        world.configure(rows)
        from_file = [get_candidate_exercises(db, *question) for question in questions]
    assert from_file == from_table and all(from_file[:3])
    assert any(row.get("score_reasons") for row in from_file[1])


def test_the_builder_never_replaces_a_file(world):
    path = world.configure()
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_catalog(synthetic_rows(), path)
    assert path.read_bytes() == before


def test_a_file_replaced_during_the_read_is_refused(world):
    path = world.configure()
    raw = path.read_bytes()
    reads = iter([raw, raw + b"\0"])
    world.monkeypatch.setattr(exercise_catalog, "_read", lambda _path: next(reads))
    with pytest.raises(ExerciseCatalogError, match="changed"):
        exercise_catalog.configured_catalog()
