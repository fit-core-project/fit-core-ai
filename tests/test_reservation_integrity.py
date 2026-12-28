"""Reservation and claim integrity when rows, keys, commits or receipts are lost. Synthetic and offline."""
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as StillWaiting
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from starlette.datastructures import MutableHeaders

from engines import ai_budget
from engines.ai_budget import Reservation

MODEL = "gpt-5.4-nano"
MAX_INPUT, MAX_OUTPUT = 32768, 1536
# Synthetic prices per million tokens: (32768 * 200000 + 1536 * 1250000) / 1000000 = 8473.6 micro,
# so 8474 is the smallest sufficient hold.
ROW = {"cycle_id": "cycle", "status": "HELD", "model": MODEL, "feature": "WORKOUT", "max_input": MAX_INPUT,
       "max_output": MAX_OUTPUT, "input_price_micro": 200_000, "output_price_micro": 1_250_000,
       "reserved_micro": 8474, "pool": "MEMBER"}
RESULT = {"model": MODEL, "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240}}


def payload(content="벤치 30kg 5회", **extra):
    return {"model": MODEL, "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": MAX_OUTPUT, **extra}


def reservation(rid):
    """A new object per request: no state is shared with an earlier or competing worker."""
    return Reservation(rid, "nlp", MODEL, MAX_INPUT, MAX_OUTPUT)


def receipt(hold):
    headers = MutableHeaders()
    hold.finish(headers)
    return headers


def refused(hold, body=None):
    with pytest.raises((SQLAlchemyError, PermissionError)):
        hold.begin(body or payload(), "nlp")
    return True


class Ledger:
    def __init__(self, path, use):
        self.db = create_engine(f"sqlite:///{path}")
        self.use = use
        use(self.db)
        self.run("CREATE TABLE ai_budget_cycles (cycle_id TEXT, starts_at DATETIME, expires_at DATETIME)")
        self.run("CREATE TABLE ai_budget_reservations (reservation_id TEXT, cycle_id TEXT, status TEXT, "
                 "model TEXT, feature TEXT, max_input INTEGER, max_output INTEGER, created_at DATETIME, "
                 "input_price_micro INTEGER, output_price_micro INTEGER, reserved_micro INTEGER, pool TEXT)")
        self.create_claims()
        self.now = datetime.now(timezone.utc).replace(tzinfo=None)
        self.run("INSERT INTO ai_budget_cycles VALUES ('cycle', :start, :end)",
                 start=self.now - timedelta(days=1), end=self.now + timedelta(days=1))

    def run(self, sql, **params):
        with self.db.begin() as conn:
            conn.execute(text(sql), params)

    def create_claims(self, key="PRIMARY KEY"):
        self.run("DROP TABLE IF EXISTS ai_dispatch_claims")
        self.run(f"CREATE TABLE ai_dispatch_claims (reservation_id TEXT {key})")

    def hold(self, age=2, **changes):
        row = {**ROW, "reservation_id": str(uuid4()), "created_at": self.now - timedelta(seconds=age), **changes}
        self.run(f"INSERT INTO ai_budget_reservations ({', '.join(row)}) VALUES (:{', :'.join(row)})", **row)
        return row["reservation_id"]

    def claims(self):
        with self.db.connect() as conn:
            return conn.execute(text("SELECT COUNT(*) FROM ai_dispatch_claims")).scalar()


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    def use(engine):
        monkeypatch.setitem(sys.modules, "database", SimpleNamespace(engine=engine))

    ledger = Ledger(tmp_path / "ledger.sqlite", use)
    yield ledger
    ledger.db.dispose()


# Claim: one dispatch per reservation

@pytest.mark.parametrize("key", ["PRIMARY KEY", ""], ids=["unique", "unique-key-lost"])
def test_retry_after_a_lost_receipt_never_dispatches_again(ledger, key):
    ledger.create_claims(key)
    rid = ledger.hold()
    first = reservation(rid)
    first.begin(payload(), "nlp")
    first.record(RESULT)
    assert receipt(first)["x-fitcore-usage"] == "SETTLED"
    # The ledger never saw that receipt, so the reservation is still HELD.
    retry = reservation(rid)
    assert refused(retry) and receipt(retry)["x-fitcore-usage"] == "UNKNOWN"
    assert receipt(reservation(rid))["x-fitcore-usage"] == "UNKNOWN"
    assert ledger.claims() == 1


@pytest.mark.parametrize("key", ["PRIMARY KEY", ""], ids=["unique", "unique-key-lost"])
def test_competing_workers_dispatch_once(ledger, key):
    ledger.create_claims(key)
    rid, workers = ledger.hold(), 6
    start = Barrier(workers)

    def dispatch(_):
        hold = reservation(rid)
        start.wait(5)
        try:
            hold.begin(payload(), "nlp")
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(workers) as pool:
        assert list(pool.map(dispatch, range(workers))).count(True) == 1
    assert ledger.claims() == 1


@pytest.mark.parametrize("durable", [True, False])
def test_lost_commit_acknowledgement_never_dispatches_twice(ledger, durable):
    @contextmanager
    def begin():
        with (ledger.db.begin() if durable else ledger.db.connect()) as conn:
            yield conn
        raise ConnectionError("commit acknowledgement lost")

    rid = ledger.hold()
    first = reservation(rid)
    ledger.use(SimpleNamespace(begin=begin, connect=ledger.db.connect))
    with pytest.raises(ConnectionError):
        first.begin(payload(), "nlp")
    assert receipt(first)["x-fitcore-usage"] == "UNKNOWN"

    ledger.use(ledger.db)
    retry = reservation(rid)
    if durable:
        assert refused(retry)
    else:
        retry.begin(payload(), "nlp")  # nothing was stored or sent the first time
    assert ledger.claims() == 1 and refused(reservation(rid))


# Claim: the stored hold must exist, be current and cover the worst case

@pytest.mark.parametrize("changes", [
    {"reserved_micro": 8473}, {"reserved_micro": None}, {"input_price_micro": None}, {"output_price_micro": 0},
    # Lower caps still fit within the reservation. Only the exact-cap checks can reject them.
    {"max_output": MAX_OUTPUT - 1}, {"max_input": MAX_INPUT - 1}, {"max_output": MAX_OUTPUT + 1},
    {"model": "gpt-5.4"}, {"model": MODEL + "-2026-03-17"},
    {"status": None}, {"status": "RELEASED"}, {"pool": None}, {"cycle_id": "lost"}, {"age": 61}, {"age": -30},
], ids=str)
def test_unverified_hold_is_refused_and_stays_charged(ledger, changes):
    hold = reservation(ledger.hold(**changes))
    with pytest.raises(PermissionError):
        hold.begin(payload(), "nlp")
    assert receipt(hold)["x-fitcore-usage"] == "UNKNOWN" and ledger.claims() == 0


def test_hold_created_before_its_cycle_is_refused(ledger):
    rid = ledger.hold(age=30)
    ledger.run("UPDATE ai_budget_cycles SET starts_at = :start", start=ledger.now - timedelta(seconds=10))
    assert refused(reservation(rid)) and ledger.claims() == 0


def test_smallest_sufficient_hold_is_accepted(ledger):
    reservation(ledger.hold()).begin(payload(), "nlp")
    assert ledger.claims() == 1


@pytest.mark.parametrize("lost", ["DELETE FROM ai_budget_reservations", "DROP TABLE ai_budget_reservations",
                                  "DROP TABLE ai_dispatch_claims"])
def test_partial_ledger_loss_neither_dispatches_nor_releases(ledger, lost):
    rid = ledger.hold()
    ledger.run(lost)
    hold = reservation(rid)
    assert refused(hold) and receipt(hold)["x-fitcore-usage"] == "UNKNOWN"
    assert receipt(reservation(rid))["x-fitcore-usage"] == "UNKNOWN"


# UNUSED: MariaDB lock ordering. SQLite holds the rows, a mutex stands in for the locked singleton row.

class LockingEngine:
    def __init__(self, db, lock_id=1):
        self.db, self.lock_id, self.mutex = db, lock_id, Lock()
        self.inserted, self.commit = Event(), Event()

    @contextmanager
    def _transaction(self, open_connection, commits):
        held = []

        def execute(statement, params=None):
            if "FOR UPDATE" in str(statement):
                assert self.mutex.acquire(timeout=5)
                held.append(True)
                return SimpleNamespace(scalar=lambda: self.lock_id)
            return conn.execute(statement, params or {})

        try:
            with open_connection() as conn:
                yield SimpleNamespace(dialect=SimpleNamespace(name="mariadb"), execute=execute)
                if commits:
                    self.inserted.set()
                    assert self.commit.wait(5)
        finally:
            if held:
                self.mutex.release()

    def begin(self):
        return self._transaction(self.db.begin, True)

    def connect(self):
        return self._transaction(self.db.connect, False)


def test_unused_waits_for_a_claim_that_is_not_committed_yet(ledger):
    rid = ledger.hold()
    engine = LockingEngine(ledger.db)
    ledger.use(engine)
    with ThreadPoolExecutor(2) as pool:
        try:
            dispatch = pool.submit(reservation(rid).begin, payload(), "nlp")
            assert engine.inserted.wait(5)
            empty_retry = pool.submit(receipt, reservation(rid))
            with pytest.raises(StillWaiting):
                empty_retry.result(timeout=0.3)
        finally:
            engine.commit.set()
        dispatch.result(timeout=5)
        assert empty_retry.result(timeout=5)["x-fitcore-usage"] == "UNKNOWN"


@pytest.mark.parametrize("lock_id,usage", [(1, "UNUSED"), (None, "UNKNOWN")])
def test_unused_needs_an_initialized_ledger(ledger, lock_id, usage):
    rid = ledger.hold()
    engine = LockingEngine(ledger.db, lock_id)
    engine.commit.set()
    ledger.use(engine)
    assert receipt(reservation(rid))["x-fitcore-usage"] == usage
    if lock_id is None:
        assert refused(reservation(rid)) and ledger.claims() == 0


# Preflight: the request must fit the bound that the hold was priced for

def test_korean_input_is_counted_in_bytes_not_characters(ledger):
    rid = ledger.hold()
    # 11000 characters are 33000 bytes. Both sizes would pass a character count.
    for body in (payload("가" * 11000),
                 payload(response_format={"type": "json_schema", "json_schema": {"description": "가" * 11000}})):
        hold = reservation(rid)
        with pytest.raises(PermissionError):
            hold.begin(body, "nlp")
        assert receipt(hold)["x-fitcore-usage"] == "UNUSED"
    assert ledger.claims() == 0
    reservation(rid).begin(payload("가" * 10000), "nlp")
    assert ledger.claims() == 1


@pytest.mark.parametrize("extra", [
    {"n": 2}, {"tools": []}, {"service_tier": "priority"}, {"prediction": {"type": "content", "content": "x"}},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.org/a"}}]}]},
    {"messages": [{"role": "assistant", "content": "x", "audio": {"id": "a"}}]},
    {"max_completion_tokens": MAX_OUTPUT + 1}, {"max_completion_tokens": 0},
], ids=str)
def test_request_whose_cost_the_hold_does_not_bound_is_never_claimed(ledger, extra):
    hold = reservation(ledger.hold())
    with pytest.raises(PermissionError):
        hold.begin(payload(**extra), "nlp")
    assert ledger.claims() == 0 and receipt(hold)["x-fitcore-usage"] == "UNUSED"


class Summary(BaseModel):
    summary: str


def test_adapter_payload_passes_preflight_and_is_sent_once(ledger, monkeypatch):
    from engines.openai_runtime import OpenAIChat, Settings
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            **RESULT, "choices": [{"finish_reason": "stop", "message": {"content": '{"summary":"기록"}'}}]})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    hold = reservation(ledger.hold())
    chat = OpenAIChat(Settings(MODEL, MAX_OUTPUT, 5, 8000), "nlp").with_structured_output(Summary)
    token = ai_budget._current.set(hold)
    try:
        assert chat.invoke("벤치 30kg").summary == "기록"
        with pytest.raises(PermissionError):
            chat.invoke("벤치 30kg")
    finally:
        ai_budget._current.reset(token)
    headers = receipt(hold)
    assert len(calls) == 1 and ledger.claims() == 1
    assert (headers["x-fitcore-usage"], headers["x-fitcore-input-tokens"]) == ("SETTLED", "200")


# Receipt: only a claimed call settles, and only once

def test_usage_without_a_claim_never_settles(ledger):
    unclaimed = reservation(ledger.hold())
    unclaimed.record(RESULT)
    headers = receipt(unclaimed)
    assert headers["x-fitcore-usage"] == "UNUSED" and "x-fitcore-input-tokens" not in headers

    rejected = reservation(ledger.hold(status="RELEASED"))
    assert refused(rejected)
    rejected.record(RESULT)
    headers = receipt(rejected)
    assert headers["x-fitcore-usage"] == "UNKNOWN" and "x-fitcore-input-tokens" not in headers


def test_first_usage_is_final_and_a_late_one_is_ignored(ledger):
    smaller = {"model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    hold = reservation(ledger.hold())
    hold.begin(payload(), "nlp")
    hold.record(RESULT)
    hold.record(smaller)
    assert receipt(hold)["x-fitcore-input-tokens"] == "200"

    late = reservation(ledger.hold())
    late.begin(payload(), "nlp")
    assert receipt(late)["x-fitcore-usage"] == "UNKNOWN"
    late.record(RESULT)
    assert (late.usage, late.counts) == ("UNKNOWN", None)
