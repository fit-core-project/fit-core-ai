"""One-night, opt-in transport. No keys, headers or prompt text are persisted.

One serializable SQLite reservation per attempted call across all workers. All
tokens, including cached input, are charged at full rates. No retries on errors.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone


from .corpus import RUNS, ROOT, read_jsonl, requests

APPROVAL = ROOT.parent / "docs/night-20261228/BUDGET.md"
LEDGER = RUNS / "reservations.sqlite"
KST = timezone(timedelta(hours=9))
# Units of $0.00000001. Standard text prices per million, no tools, short contexts.
UNIT = 100_000_000
CAP = 15 * UNIT
RATES = {"gpt-5.4": (250, 1500), "gpt-5.4-mini": (75, 450), "gpt-5.4-nano": (20, 125)}
MODELS = {
    "routine": "gpt-5.4-mini",
    "diet": "gpt-5.4",
    "workout": "gpt-5.4-nano",
    "supplement": "gpt-5.4-mini",
}
URL = "https://api.openai.com/v1/chat/completions"
SENSITIVE = re.compile(
    r"sk-[\w-]{12,}|[\w.+-]+@[\w.-]+\.[a-z]{2,}|01[016789][- ]?\d{3,4}[- ]?\d{4}|"
    r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b",
    re.I,
)


def digest(payload):
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def cost(model, pin, pout):
    if any(type(n) is not int or n < 0 for n in (pin, pout)):
        raise ValueError("missing or invalid usage")
    a, b = RATES[model]
    return a * pin + b * pout


def maximum(payload, route):
    if set(payload) - {
        "model",
        "messages",
        "store",
        "reasoning_effort",
        "max_completion_tokens",
        "response_format",
    }:
        raise ValueError("unexpected request fields")
    model = payload["model"]
    cap = payload["max_completion_tokens"]
    if (
        model != MODELS[route]
        or payload["store"] is not False
        or payload["reasoning_effort"] != "none"
        or type(cap) is not int
        or not 1 <= cap <= 8192
    ):
        raise ValueError("unexpected settings")
    if len(payload["messages"]) != 2 or [m["role"] for m in payload["messages"]] != [
        "system",
        "user",
    ]:
        raise ValueError("unexpected roles")
    if any(not isinstance(m["content"], str) for m in payload["messages"]):
        raise ValueError("text-only")
    raw = json.dumps(payload, ensure_ascii=False)
    if SENSITIVE.search(raw):
        raise ValueError("sensitive content")
    # At most one byte token per UTF-8 byte for text, plus ample schema/framing slack.
    bound = len(raw.encode()) * 2 + 4096
    if bound > 100_000:
        raise ValueError("large context")
    return cost(model, bound, cap)


def reserve(path, code, model, bound, limit=CAP):
    if type(bound) is not int or bound <= 0 or not 0 < limit <= CAP:
        raise ValueError("invalid reservation")
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, model TEXT, "
            "bound INTEGER NOT NULL, actual INTEGER, pin INTEGER, pout INTEGER)"
        )
        spent = db.execute(
            "SELECT COALESCE(SUM(COALESCE(actual,bound)),0) FROM calls"
        ).fetchone()[0]
        if spent + bound > limit:
            raise ValueError("cumulative allowance exceeded")
        db.execute(
            "INSERT INTO calls(id,model,bound) VALUES (?,?,?)", (code, model, bound)
        )


def settle(path, code, model, pin, pout):
    actual = cost(model, pin, pout)
    if pin <= 0:
        raise ValueError("empty prompt usage")
    with closing(sqlite3.connect(path)) as db, db:
        n = db.execute(
            "UPDATE calls SET actual=?,pin=?,pout=? WHERE id=? AND model=? "
            "AND actual IS NULL AND bound>=?",
            (actual, pin, pout, code, model, actual),
        )
        if n.rowcount != 1:
            raise ValueError("invalid receipt")
    return actual


def approval(sha):
    data = APPROVAL.read_bytes()
    now = datetime.now(KST)
    if (
        not datetime(2026, 12, 28, 22, 49, tzinfo=KST)
        <= now
        < datetime(2026, 12, 29, 8, tzinfo=KST)
    ):
        raise ValueError("outside approved window")
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("review budget update before continuing")


def verify(client, org, project_hash):
    if not re.fullmatch(r"org-[a-zA-Z0-9]+", org):
        raise ValueError("organization required")
    headers = {"OpenAI-Organization": org}
    url = "https://api.openai.com/v1/models"
    r = client.get(url, headers=headers)
    r.raise_for_status()
    project = r.headers.get("openai-project", "")
    if (
        not re.fullmatch(r"proj_[a-zA-Z0-9]+", project)
        or not re.fullmatch("[a-f0-9]{64}", project_hash)
        or hashlib.sha256(project.encode()).hexdigest() != project_hash
    ):
        raise ValueError("project mismatch")
    headers["OpenAI-Project"] = project
    both = client.get(url, headers=headers)
    both.raise_for_status()
    if (
        not r.headers.get("openai-organization")
        or both.headers.get("openai-organization") != r.headers["openai-organization"]
        or both.headers.get("openai-project") != project
        or not set(MODELS.values()) <= {m["id"] for m in both.json()["data"]}
    ):
        raise ValueError("pinned account verification failed")
    client.headers.update(headers)
    return r.headers["openai-organization"], project


class Live:
    """Only accept frozen requests and matching, previously captured offline payload hashes."""

    def __init__(self, client, org, project_hash, approval_hash, dry_run):
        approval(approval_hash)
        self.approval_hash = approval_hash
        self.client = client
        self.org_slug, self.project = verify(client, org, project_hash)
        self.dry = {x["id"]: x for x in read_jsonl(dry_run)}
        self.allowed = {q["id"]: q for q in requests()}
        self.halted = False

    def post(self, q, events, url, **kwargs):
        event = {}
        try:
            if self.halted or events or url != URL or q != self.allowed[q["id"]]:
                raise ValueError("unexpected or duplicate request")
            payload = kwargs["json"]
            dry = self.dry[q["id"]]
            if (
                dry["mode"] != "offline"
                or len(dry["calls"]) != 1
                or digest(payload) != dry["calls"][0]["digest"]
            ):
                raise ValueError("preflight mismatch")
            model = payload["model"]
            bound = maximum(payload, q["route"])
            approval(self.approval_hash)
            reserve(LEDGER, q["id"], model, bound)
            event.update(model=model, reserved=bound, digest=digest(payload))
            start = time.monotonic()
            response = self.client.post(URL, json=payload, timeout=kwargs["timeout"])
            event.update(
                status=response.status_code,
                ms=round(1000 * (time.monotonic() - start), 2),
            )
            response.raise_for_status()
            if (
                response.headers.get("openai-project") != self.project
                or response.headers.get("openai-organization") != self.org_slug
            ):
                raise ValueError("unexpected response account")
            result = response.json()
            if not re.fullmatch(
                re.escape(model) + r"(?:-\d{4}-\d{2}-\d{2})?", result["model"]
            ):
                raise ValueError("unexpected response model")
            usage = result["usage"]
            pin, pout = usage["prompt_tokens"], usage["completion_tokens"]
            if (
                pin + pout != usage["total_tokens"]
                or pout > payload["max_completion_tokens"]
            ):
                raise ValueError("invalid usage")
            actual = settle(LEDGER, q["id"], model, pin, pout)
            event.update(
                actual=actual,
                pin=pin,
                pout=pout,
                snapshot=result["model"],
                cached=(usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens", 0
                ),
            )
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
                event["error"] = "invalid_completion"
            else:
                # Only the generated text goes to the ignored local replay artifact.
                event["completion"] = choice["message"]["content"]
            return response
        except Exception as exc:
            self.halted = True
            event["error"] = type(exc).__name__
            raise
        finally:
            events.append(event)
