"""Independent tests of the external QA allocation. Never use the real ledger or an API key."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
import hashlib
import json
import sqlite3
import threading

import httpx
import pytest

from scripts.eval.nightqa import budget as b


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    db = tmp_path / "synthetic.db"
    monkeypatch.setattr(b, "LEDGER", db)
    monkeypatch.setattr(b, "APPROVAL", tmp_path / "fixture.md")
    return db


def snapshot(path):
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        return db.execute("SELECT id,bound,actual FROM calls ORDER BY id").fetchall()


def freeze(monkeypatch, day, hr, minute, second=0):
    stamp = datetime(2026, 12, day, hr, minute, second, tzinfo=b.KST)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz == b.KST
            return stamp

    monkeypatch.setattr(b, "datetime", Clock)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_cumulative_qa_ceiling_in_smallest_units(ledger, offset):
    assert b.CAP == 15 * b.UNIT
    b.reserve(ledger, "first", "gpt-5.4", b.CAP - 1000)
    if offset > 0:
        with pytest.raises(ValueError):
            b.reserve(ledger, "next", "gpt-5.4", 1000 + offset)
        assert len(snapshot(ledger)) == 1
    else:
        b.reserve(ledger, "next", "gpt-5.4", 1000 + offset)
        assert sum(x[1] for x in snapshot(ledger)) == b.CAP + offset
    with pytest.raises(ValueError):
        b.reserve(ledger, "arbitrary", "gpt-5.4", 1, b.CAP + 1)


@pytest.mark.parametrize("same_id", [False, True])
def test_one_last_slot_across_independent_connections(ledger, same_id):
    n = 12
    sync = threading.Barrier(n, timeout=20)
    b.reserve(ledger, "old", "gpt-5.4", b.CAP - (n if same_id else 1) * 500)

    def attempt(i):
        sync.wait()
        try:
            b.reserve(ledger, "id" if same_id else str(i), "gpt-5.4", 500)
            return True
        except (sqlite3.IntegrityError, ValueError):
            return False

    with ThreadPoolExecutor(n) as pool:
        assert sum(pool.map(attempt, range(n))) == 1
    assert len(snapshot(ledger)) == 2


def test_concurrent_receipts_cannot_refund_twice(ledger):
    b.reserve(ledger, "job", "gpt-5.4", b.CAP)
    barrier = threading.Barrier(6, timeout=20)

    def settle(i):
        barrier.wait()
        try:
            return b.settle(ledger, "job", "gpt-5.4", 10, i)
        except ValueError:
            return None

    with ThreadPoolExecutor(6) as pool:
        actual = [x for x in pool.map(settle, range(6)) if x is not None]
    assert len(actual) == 1 and snapshot(ledger) == [("job", b.CAP, actual[0])]
    b.reserve(ledger, "remaining", "gpt-5.4", b.CAP - actual[0])
    with pytest.raises(ValueError):
        b.reserve(ledger, "excess", "gpt-5.4", 1)


@pytest.mark.parametrize(
    "pin,pout", [(0, 1), (True, 0), (1, -1), (None, 1), (1, 1.5), (100, 100)]
)
def test_invalid_or_excess_usage_keeps_full_hold(ledger, pin, pout):
    b.reserve(ledger, "job", "gpt-5.4", 5000)
    with pytest.raises(ValueError):
        b.settle(ledger, "job", "gpt-5.4", pin, pout)
    assert snapshot(ledger) == [("job", 5000, None)]


@pytest.mark.parametrize(
    "day,hour,minute,second,valid",
    [
        (28, 22, 48, 59, False),
        (28, 22, 49, 0, True),
        (28, 23, 59, 59, True),
        (29, 0, 0, 0, True),
        (29, 7, 59, 59, True),
        (29, 8, 0, 0, False),
        (29, 8, 0, 1, False),
    ],
)
def test_approval_window_is_half_open(
    ledger, monkeypatch, day, hour, minute, second, valid
):
    freeze(monkeypatch, day, hour, minute, second)
    b.APPROVAL.write_bytes(b"fixture")
    sha = hashlib.sha256(b"fixture").hexdigest()
    if valid:
        b.approval(sha)
    else:
        with pytest.raises(ValueError):
            b.approval(sha)


@pytest.fixture
def transport(ledger, monkeypatch, tmp_path):
    """Use the actual preflight, header check, reservation and receipt paths."""
    freeze(monkeypatch, 28, 23, 59, 59)
    b.APPROVAL.write_bytes(b"fixture")
    q = next(q for q in b.requests() if q["route"] == "workout")
    body = dict(
        model="gpt-5.4-nano",
        store=False,
        reasoning_effort="none",
        max_completion_tokens=250,
        messages=[
            dict(role="system", content="synthetic"),
            dict(role="user", content=q["body"]["text"]),
        ],
    )
    dry = tmp_path / "preflight.jsonl"
    dry.write_text(
        json.dumps(
            dict(id=q["id"], mode="offline", calls=[dict(digest=b.digest(body))])
        ),
        encoding="utf8",
    )
    headers = {"openai-project": "proj_fixture", "openai-organization": "fixture"}
    attempts = []
    response = {
        "model": body["model"],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        "choices": [
            {"finish_reason": "stop", "message": {"content": "synthetic answer"}}
        ],
    }

    def handler(req):
        if req.method == "GET":
            return httpx.Response(
                200, headers=headers, json={"data": [{"id": m} for m in b.RATES]}
            )
        assert snapshot(ledger) == [(q["id"], b.maximum(body, q["route"]), None)]
        attempts.append(req.method)
        if not response:
            raise httpx.ReadTimeout("lost reply")
        return httpx.Response(200, headers=headers, json=response)

    with httpx.Client(
        transport=httpx.MockTransport(handler), trust_env=False
    ) as client:

        def start():
            gate = b.Live(
                client,
                "org-fixture",
                hashlib.sha256(b"proj_fixture").hexdigest(),
                hashlib.sha256(b"fixture").hexdigest(),
                dry,
            )
            return lambda: gate.post(q, [], b.URL, json=body, timeout=1)

        yield start, attempts, response, body


@pytest.mark.parametrize("change", ["expiry", "withdrawn", "missing"])
def test_approval_rechecked_before_send(transport, monkeypatch, ledger, change):
    start, attempts, _, _ = transport
    send = start()
    if change == "expiry":
        freeze(monkeypatch, 29, 8, 0)
    elif change == "withdrawn":
        b.APPROVAL.write_text("changed", encoding="utf8")
    else:
        b.APPROVAL.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        send()
    assert not attempts and not ledger.exists()


@pytest.mark.parametrize(
    "problem", ["timeout", "no_usage", "inconsistent", "unknown_model", "oversized"]
)
def test_unverified_call_cannot_be_retried_after_midnight(
    transport, ledger, monkeypatch, problem
):
    start, attempts, response, body = transport
    if problem == "timeout":
        response.clear()
    elif problem == "no_usage":
        response.pop("usage")
    elif problem == "inconsistent":
        response["usage"]["total_tokens"] += 1
    elif problem == "unknown_model":
        response["model"] = "unknown"
    else:
        response["usage"].update(completion_tokens=251, total_tokens=351)
    send = start()
    with pytest.raises((ValueError, KeyError, httpx.ReadTimeout)):
        send()
    freeze(monkeypatch, 29, 0, 0)
    with pytest.raises(ValueError):
        send()
    with pytest.raises(sqlite3.IntegrityError):
        start()()
    assert attempts == ["POST"]
    assert snapshot(ledger)[0][1:] == (b.maximum(body, "workout"), None)
    assert body["messages"][1]["content"].encode() not in ledger.read_bytes()
    assert b"synthetic answer" not in ledger.read_bytes()


def test_price_and_wire_bound_include_both_directions():
    p = dict(
        model="gpt-5.4",
        store=False,
        reasoning_effort="none",
        max_completion_tokens=1,
        messages=[dict(role="system", content="p"), dict(role="user", content="a")],
    )
    base = b.maximum(p, "diet")
    assert b.maximum(dict(p, max_completion_tokens=2), "diet") - base == 1500
    p["messages"][1]["content"] = "한글"
    assert b.maximum(p, "diet") > base
    with pytest.raises(ValueError):
        b.maximum(dict(p, model="unknown"), "diet")
    p["messages"][1]["content"] = "가" * 20000
    with pytest.raises(ValueError):
        b.maximum(p, "diet")
