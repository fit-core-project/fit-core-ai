"""Server-to-server request scope for a single pre-reserved external model call."""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import time
from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from ipaddress import IPv4Address, IPv4Network
from threading import Lock
from uuid import UUID

from sqlalchemy import text
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from engines.isolation import isolated
from engines.llm_router import resolve_llm_provider

_PAID = {
    "/api/ai/parse-log": "nlp", "/api/ai/parse-diet": "diet",
    "/api/ai/generate-routine": "routine", "/api/ai/supplement-chat": "supplement",
    "/api/ai/coach-plan": "coach",
}
# These never reach a model, so the internal token alone admits them and nothing is reserved.
_FEEDBACK = "/api/ai/routine-feedback"
_TOKEN_ONLY = {"/api/ai/stt", _FEEDBACK}
# The coach planner spends a WORKOUT reservation, but neither route can use a hold opened by the other.
_FEATURES = {"nlp": "WORKOUT", "diet": "DIET", "routine": "ROUTINE", "supplement": "SUPPLEMENT", "coach": "WORKOUT"}
_PREFIX = "x-fitcore-"
# Input bytes and max_completion_tokens bound the price of these fields only. Others (n, tools,
# service_tier, prediction, audio) can raise it without making the request noticeably larger.
_BOUNDED_FIELDS = {"model", "messages", "max_completion_tokens", "reasoning_effort", "response_format", "store"}
_SECRET = r"[!-~]{32,256}"
_current: ContextVar[Reservation | None] = ContextVar("fitcore_reservation", default=None)

# The private claim service. Only a literal address is accepted, so no name lookup is trusted: one in the tailnet, or
# the backend's end of the link into this host's own network namespace. No other private address is accepted.
_CLAIM_URL = re.compile(r"http://(100(?:\.[0-9]{1,3}){3}|10\.203\.77\.1):18081/internal/ai/reservation")
_TAILNET = IPv4Network("100.64.0.0/10")
_NAMESPACE_BACKEND = "10.203.77.1"
_CLAIM_TIMEOUT = 3  # seconds, for the connection and for each read
_CLAIM_SUBJECT = rb"\|[0-9]{1,12}\|[0-9a-f]{32}\|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_CLAIM_BODY = re.compile(
    rb"UNUSED" + _CLAIM_SUBJECT + rb"|CLAIM" + _CLAIM_SUBJECT
    + rb"\|(?:WORKOUT|DIET|ROUTINE|SUPPLEMENT)\|[a-z0-9][a-z0-9.-]{0,63}\|[1-9][0-9]{0,5}\|[1-9][0-9]{0,3}")


def _claims_are_remote() -> bool:
    """Presence decides, not validity. A blank or malformed URL denies, it never selects local SQL.

    An isolated host has no SQL to select, so there even a missing URL denies.
    """
    return "FITCORE_AI_CLAIM_URL" in os.environ or isolated()


def _claim_host() -> str | None:
    """The address to ask, or None for a missing or refused setting. Readiness and startup use this same rule."""
    match = _CLAIM_URL.fullmatch(os.environ.get("FITCORE_AI_CLAIM_URL", ""))
    try:
        if match and (match[1] == _NAMESPACE_BACKEND or IPv4Address(match[1]) in _TAILNET):
            return match[1]
    except ValueError:
        pass
    return None


def _remote_approves(kind: str, *fields) -> bool:
    """Ask the private service once. Anything except its signed approval of these exact bytes is a denial.

    Errors end here, unlogged and unchained: their frames hold the key. A lost answer is not
    asked for again, because the service may already have stored the claim.
    """
    try:
        secret = os.environ["FITCORE_AI_INTERNAL_TOKEN"]
        host = _claim_host()
        body = "|".join(map(str, (kind, int(time.time()), secrets.token_hex(16), *fields))).encode("ascii")
        if host is None or not re.fullmatch(_SECRET, secret) or not _CLAIM_BODY.fullmatch(body):
            return False

        def mac(purpose: bytes) -> str:
            return hmac.digest(secret.encode("ascii"), purpose + body, "sha256").hex()

        # http.client neither reads proxy settings nor follows redirects nor resends.
        with closing(HTTPConnection(host, 18081, timeout=_CLAIM_TIMEOUT)) as connection:
            connection.set_debuglevel(0)
            connection.request("POST", "/internal/ai/reservation", body, {
                "Content-Type": "text/plain", "X-Fitcore-Mac": mac(b"fitcore-dispatch-v1:")})
            response = connection.getresponse()
            # A remaining length means that the declared body was cut short.
            return (response.status == 200 and response.read(3) == b"OK" and not response.length
                    and hmac.compare_digest(response.getheader("X-Fitcore-Mac", ""), mac(b"fitcore-approved-v1:")))
    except Exception:
        return False


def _lock_ledger(conn) -> None:
    """In MariaDB this is the ledger service's own serialization point, held until the transaction
    ends. SQLite serializes the INSERT SELECT itself in the offline test harness."""
    if conn.dialect.name != "sqlite":
        if conn.execute(text("SELECT lock_id FROM ai_budget_lock WHERE lock_id = 1 FOR UPDATE")).scalar() != 1:
            raise PermissionError("Ledger not initialized")


def _is_bounded(payload: dict, feature: str) -> bool:
    if feature == "coach":  # The only request with tools. It must be exactly the one built from the closed words.
        from engines.coach_plan import is_closed_request
        return is_closed_request(payload)
    return payload.keys() <= _BOUNDED_FIELDS and all(
        isinstance(message, dict) and message.keys() <= {"role", "content"}
        and isinstance(message.get("content"), str)
        for message in payload.get("messages", ()))


def claim_dispatch(hold: Reservation) -> None:
    """A separate commit is intentional. Neither a timeout nor a worker restart permits a resend."""
    if _claims_are_remote():
        if not _remote_approves("CLAIM", hold.reservation_id, _FEATURES.get(hold.feature), hold.model,
                                hold.max_input, hold.max_output):
            raise PermissionError("Unverified model reservation")
        return
    from database import engine
    # An internal header is a reference, never authority to spend. The durable unique key
    # serializes competing workers. A closed, stale or underfunded hold cannot be reused.
    # The join also rules out prior claims when a restored table is missing its unique key.
    with engine.begin() as conn:
        # Do not leave a window for an UNUSED settlement between checking HELD and
        # inserting the claim.
        _lock_ledger(conn)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        result = conn.execute(text("""
            INSERT INTO ai_dispatch_claims (reservation_id)
            SELECT r.reservation_id FROM ai_budget_reservations r
            JOIN ai_budget_cycles c ON c.cycle_id = r.cycle_id
            LEFT JOIN ai_dispatch_claims d ON d.reservation_id = r.reservation_id
            WHERE r.reservation_id = :id AND r.status = 'HELD' AND r.pool = 'MEMBER'
              AND r.feature = :feature AND r.model = :model
              AND r.max_input = :pin AND r.max_output = :pout
              AND r.created_at BETWEEN :oldest AND :now
              AND r.created_at >= c.starts_at AND c.expires_at > :now
              AND r.input_price_micro > 0 AND r.output_price_micro > 0
              AND r.reserved_micro * 1000000 >=
                  r.max_input * r.input_price_micro + r.max_output * r.output_price_micro
              AND d.reservation_id IS NULL
        """), {"id": hold.reservation_id, "model": hold.model, "feature": _FEATURES[hold.feature],
               "pin": hold.max_input, "pout": hold.max_output, "now": now,
               "oldest": now - timedelta(seconds=60)})
        if result.rowcount != 1:
            raise PermissionError("Unverified model reservation")


def _may_report_unused(reservation_id: str) -> bool:
    """An empty retry cannot release the hold of a dispatch that was claimed before this check.

    The lock waits for a claim that is inserted but not yet committed. A claim made after this
    check is visible only to the ledger, which must look for one before it settles UNUSED.
    """
    if _claims_are_remote():
        return _remote_approves("UNUSED", reservation_id)
    from database import engine
    try:
        with engine.connect() as conn:
            _lock_ledger(conn)
            return conn.execute(text("""
                SELECT 1 FROM ai_budget_reservations r
                WHERE r.reservation_id = :id AND r.status = 'HELD'
                  AND NOT EXISTS (SELECT 1 FROM ai_dispatch_claims d WHERE d.reservation_id = r.reservation_id)
            """), {"id": reservation_id}).scalar() == 1
    except Exception:
        return False


@dataclass
class Reservation:
    reservation_id: str
    feature: str
    model: str
    max_input: int
    max_output: int
    usage: str = "UNUSED"
    counts: tuple[int, int] | None = None
    closed: bool = False
    claimed: bool = False
    lock: Lock = field(default_factory=Lock, repr=False)

    def begin(self, payload: dict, feature: str) -> None:
        # Only text-only JSON. UTF-8 byte count bounds byte-pair tokens. Include the schema,
        # role wrappers and a margin for model-side message framing, not just the user message.
        size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 2048
        cap = payload.get("max_output_tokens" if feature == "coach" else "max_completion_tokens")
        with self.lock:
            if self.closed or self.usage != "UNUSED":
                raise PermissionError("Request already consumed")
            if (self.model != payload["model"] or feature != self.feature or size > self.max_input
                    or type(cap) is not int or not 0 < cap <= self.max_output
                    or not _is_bounded(payload, feature)):
                raise PermissionError("Request exceeds its reservation")
            self.usage = "UNKNOWN"
            claim_dispatch(self)
            self.claimed = True

    def record(self, result: dict) -> None:
        usage = result.get("usage")
        actual = result.get("model")
        if not isinstance(usage, dict) or not isinstance(actual, str):
            return
        if not re.fullmatch(re.escape(self.model) + r"(?:-\d{4}-\d{2}-\d{2})?", actual):
            return
        pin, pout = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if (type(pin) is not int or type(pout) is not int or not 0 < pin <= self.max_input
                or not 0 < pout <= self.max_output or type(usage.get("total_tokens")) is not int
                or usage["total_tokens"] != pin + pout):
            return
        with self.lock:
            # Only a claimed call can settle, and only once. Anything else keeps the full hold.
            if self.claimed and self.usage == "UNKNOWN" and not self.closed:
                self.usage = "SETTLED"
                self.counts = (pin, pout)

    def finish(self, headers: MutableHeaders) -> None:
        with self.lock:
            self.closed = True
            if self.usage == "UNUSED" and not _may_report_unused(self.reservation_id):
                self.usage = "UNKNOWN"
            headers["cache-control"] = "no-store"
            headers[_PREFIX + "reservation-id"] = self.reservation_id
            headers[_PREFIX + "usage"] = self.usage
            if self.counts:
                headers[_PREFIX + "input-tokens"] = str(self.counts[0])
                headers[_PREFIX + "output-tokens"] = str(self.counts[1])


def begin_call(payload: dict, feature: str) -> Reservation:
    hold = _current.get()
    if hold is None:
        raise PermissionError("No prepaid model call")
    hold.begin(payload, feature)
    return hold


def _one(headers: Headers, name: str) -> str:
    values = headers.getlist(_PREFIX + name)
    return values[0] if len(values) == 1 else ""


def _authenticated(headers: Headers) -> bool:
    secret = os.getenv("FITCORE_AI_INTERNAL_TOKEN", "")
    supplied = _one(headers, "internal-token")
    return bool(re.fullmatch(_SECRET, secret) and supplied.isascii()
                and secrets.compare_digest(secret, supplied))


def _hold(headers: Headers, feature: str) -> Reservation | None:
    from engines.openai_runtime import settings_for
    coach = feature == "coach"
    settings = settings_for("nlp" if coach else feature)  # A WORKOUT reservation is priced for one model.
    # The planner lowers its own output to the reserved cap, so a cap below the usual one is no reason to refuse.
    least_output = 1 if coach else settings.max_tokens
    enabled = os.getenv("FITCORE_AI_PAID_ENABLED", "").lower() == "true"
    rid = _one(headers, "reservation-id")
    try:
        if str(UUID(rid)) != rid or UUID(rid).version != 4:
            return None
    except ValueError:
        return None
    model = _one(headers, "model")
    pin, pout = _one(headers, "max-input"), _one(headers, "max-output")
    if (not (enabled or coach) or model != settings.model
            or not re.fullmatch("[1-9][0-9]{0,5}", pin) or not re.fullmatch("[1-9][0-9]{0,3}", pout)
            or int(pin) > 200_000 or not least_output <= int(pout) <= 8192):
        return None
    # While paid calls are off the planner answers "nothing chosen": a closed hold can only report UNUSED.
    return Reservation(rid, feature, model, int(pin), int(pout), closed=not enabled)


def _guarded_path(scope) -> str:
    """The path to look up, spelled as the router will resolve it. The scope is never rewritten.

    The router redirects trailing slashes, and its "$" also matches before one trailing newline
    (%0A). It serves nothing past a second newline, so exactly one is removed.
    """
    path, root = scope["path"], scope.get("root_path", "")
    if root and path.startswith(root + "/"):
        path = path[len(root):]
    return path.rstrip("/").removesuffix("\n")


class InternalAiAccess:
    """Authenticate before parsing JSON or multipart data. Health remains available."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        path = _guarded_path(scope)
        feature = _PAID.get(path)
        if feature is None and path not in _TOKEN_ONLY:
            return await self.app(scope, receive, send)
        # Local, keyless rule-only development cannot reach the OpenAI transport.
        if not (isolated() or resolve_llm_provider().is_production or os.getenv("OPENAI_API_KEY")
                or os.getenv("FITCORE_AI_INTERNAL_TOKEN")):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if not _authenticated(headers):
            return await JSONResponse({"detail": "Forbidden"}, status_code=403)(scope, receive, send)
        if path == _FEEDBACK and isolated():  # It would be stored where the withdrawal purge cannot reach it.
            return await JSONResponse({"detail": "Not found"}, status_code=404)(scope, receive, send)
        if feature is None:
            return await self.app(scope, receive, send)  # local STT, feedback write
        hold = _hold(headers, feature)
        if hold is None:
            return await JSONResponse({"detail": "Forbidden"}, status_code=403)(scope, receive, send)
        token = _current.set(hold)

        async def receipt(message):
            if message["type"] == "http.response.start":
                await run_in_threadpool(hold.finish, MutableHeaders(scope=message))
            await send(message)

        try:
            return await self.app(scope, receive, receipt)
        finally:
            with hold.lock:
                hold.closed = True
            _current.reset(token)
