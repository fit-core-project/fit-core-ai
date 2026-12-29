"""Private remote claims: the exact signed wire, and denial of everything else. Synthetic and offline.

The real http.client runs on an in-memory socket, so these tests see raw bytes and open no connection.
"""
import hmac
import http.client
import logging
import re
import socket
import time
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

import database
from engines import ai_budget
from engines.ai_budget import Reservation
from tests.test_reservation_integrity import ledger, payload, receipt, reservation  # noqa: F401  (fixture)

URL = "http://100.64.0.7:18081/internal/ai/reservation"
RID = "11111111-1111-4111-8111-111111111111"
# Interop fixture shared with the ledger service. Both sides must reproduce these exact values.
KEY = "x" * 32
NONCE = "0123456789abcdef0123456789abcdef"
FIXTURE = f"CLAIM|1800000000|{NONCE}|{RID}|DIET|gpt-5.4|98304|4096".encode()
REQUEST_MAC = "54a7a04914f05d0eb1fc5bf8b2c106dc13b375af71f7384ad771c53c46a0d54d"
APPROVAL_MAC = "39a5c3af0abe9704b47b232de3af4b681d28a73eb85ec064a3bf7ee74e97ce3a"


def sign(purpose, body, key=KEY):
    return hmac.new(key.encode(), purpose.encode() + body, "sha256").hexdigest()


def approval(body):
    return "X-Fitcore-Mac: " + sign("fitcore-approved-v1:", body)


def http_reply(*headers, status=200, content=b"OK", length=None):
    length = len(content) if length is None else length
    head = [f"HTTP/1.1 {status} Any", *headers, f"Content-Length: {length}"]
    return "\r\n".join(head).encode("latin-1") + b"\r\n\r\n" + content


class Peer:
    """The socket below http.client. Records what is sent and answers from memory."""
    def __init__(self):
        self.dials, self.wire, self.closed, self.faults = [], [], 0, {}
        self.answer = lambda body: http_reply(approval(body))

    def step(self, name):
        if name in self.faults:
            raise self.faults[name]

    def dial(self, address, timeout=None, source_address=None):
        self.dials.append((address, timeout))
        self.wire.append(b"")
        self.step("connect")
        return self

    def setsockopt(self, *args):
        pass

    def sendall(self, data):
        self.step("send")
        self.wire[-1] += data

    def makefile(self, *args):
        self.step("read")
        return BytesIO(self.answer(self.bodies()[-1]))

    def close(self):
        self.closed += 1

    def bodies(self):
        return [wire.partition(b"\r\n\r\n")[2] for wire in self.wire]


class ForbiddenEngine:
    """Any use of the local database while a remote service is configured is a fallback."""
    def __init__(self):
        self.used = []

    def __getattr__(self, name):
        self.used.append(name)
        raise AttributeError(name)


@pytest.fixture
def peer(monkeypatch):
    peer = Peer()
    peer.local = ForbiddenEngine()
    monkeypatch.setattr(database, "engine", peer.local)
    monkeypatch.setattr(socket, "create_connection", peer.dial)
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://192.0.2.1:3128")
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", URL)
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", KEY)
    yield peer
    assert peer.local.used == []


def diet_hold(**changes):
    return Reservation(**{"reservation_id": RID, "feature": "diet", "model": "gpt-5.4", "max_input": 98304,
                          "max_output": 4096, **changes})


def denied(peer, dials):
    """Both questions are refused, each after at most one attempt, and neither error carries the cause."""
    with pytest.raises(PermissionError) as error:
        ai_budget.claim_dispatch(diet_hold())
    assert error.value.__cause__ is None and error.value.__context__ is None
    assert KEY not in str(error.value)
    assert len(peer.dials) == dials
    assert ai_budget._may_report_unused(RID) is False
    assert len(peer.dials) == 2 * dials
    return True


# Wire

def test_shared_fixture_matches_byte_for_byte(peer, monkeypatch):
    monkeypatch.setattr(ai_budget, "time", SimpleNamespace(time=lambda: 1800000000.9))
    monkeypatch.setattr(ai_budget.secrets, "token_hex", lambda size: NONCE[:2 * size])
    assert (sign("fitcore-dispatch-v1:", FIXTURE), sign("fitcore-approved-v1:", FIXTURE)) == (
        REQUEST_MAC, APPROVAL_MAC)
    peer.answer = lambda body: http_reply("X-Fitcore-Mac: " + APPROVAL_MAC)
    assert ai_budget.claim_dispatch(diet_hold()) is None

    [(address, timeout)] = peer.dials
    assert address == ("100.64.0.7", 18081) and 0 < timeout <= 5
    head, _, body = peer.wire[0].partition(b"\r\n\r\n")
    request, *lines = head.decode("ascii").split("\r\n")
    headers = [tuple(line.split(": ", 1)) for line in lines]
    assert request == "POST /internal/ai/reservation HTTP/1.1" and body == FIXTURE
    assert sorted(headers) == [
        ("Accept-Encoding", "identity"), ("Content-Length", str(len(FIXTURE))), ("Content-Type", "text/plain"),
        ("Host", "100.64.0.7:18081"), ("X-Fitcore-Mac", REQUEST_MAC)]
    assert KEY.encode() not in peer.wire[0] and peer.closed


def test_unused_has_four_fields_and_every_question_is_fresh(peer):
    before = int(time.time())
    assert ai_budget._may_report_unused(RID) is True and ai_budget._may_report_unused(RID) is True
    questions = [body.decode("ascii").split("|") for body in peer.bodies()]
    for wire, (kind, seconds, nonce, rid) in zip(peer.wire, questions):
        assert (kind, rid) == ("UNUSED", RID) and re.fullmatch("[0-9a-f]{32}", nonce)
        assert before <= int(seconds) <= time.time()
        body = wire.partition(b"\r\n\r\n")[2]
        assert f"X-Fitcore-Mac: {sign('fitcore-dispatch-v1:', body)}\r\n".encode() in wire
    assert questions[0][2] != questions[1][2]


@pytest.mark.parametrize("feature,name", [("nlp", "WORKOUT"), ("diet", "DIET"), ("routine", "ROUTINE"),
                                          ("supplement", "SUPPLEMENT")])
def test_claim_names_the_reserved_feature_model_and_caps(peer, feature, name):
    ai_budget.claim_dispatch(diet_hold(feature=feature, model="gpt-5.4-mini-2026-03-17", max_input=1, max_output=9))
    assert peer.bodies()[0].decode("ascii").split("|")[3:] == [RID, name, "gpt-5.4-mini-2026-03-17", "1", "9"]


@pytest.mark.parametrize("address", ["100.64.0.0", "100.100.1.2", "100.127.255.255"])
def test_the_whole_tailnet_range_is_accepted(peer, monkeypatch, address):
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", URL.replace("100.64.0.7", address))
    assert ai_budget._may_report_unused(RID) is True
    assert peer.dials[0][0] == (address, 18081)


def test_the_backend_end_of_the_namespace_link_is_asked_both_questions(peer, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", URL.replace("100.64.0.7", "10.203.77.1"))
    assert ai_budget.claim_dispatch(diet_hold()) is None and ai_budget._may_report_unused(RID) is True
    assert [address for address, _ in peer.dials] == [("10.203.77.1", 18081)] * 2
    assert [body.partition(b"|")[0] for body in peer.bodies()] == [b"CLAIM", b"UNUSED"]


def test_a_chunked_approval_is_still_exactly_two_bytes(peer):
    def chunked(content):
        return lambda body: (f"HTTP/1.1 200 OK\r\n{approval(body)}\r\nTransfer-Encoding: chunked\r\n\r\n"
                             f"{len(content)}\r\n{content}\r\n0\r\n\r\n").encode()

    peer.answer = chunked("OK")
    assert ai_budget._may_report_unused(RID) is True
    peer.answer = chunked("OK!")
    assert ai_budget._may_report_unused(RID) is False


# Denial: every reply below differs from the approval in one respect only

@pytest.mark.parametrize("answer", [
    pytest.param(lambda body: http_reply(), id="unsigned"),
    pytest.param(lambda body: http_reply("X-Fitcore-Mac: " + sign("fitcore-dispatch-v1:", body)), id="echoed-mac"),
    pytest.param(lambda body: http_reply("X-Fitcore-Mac: " + sign("fitcore-approved-v1:", body, "y" * 32)),
                 id="other-key"),
    pytest.param(lambda body: http_reply(approval(FIXTURE)), id="replayed-approval"),
    pytest.param(lambda body: http_reply(approval(body + b"\n")), id="other-bytes"),
    pytest.param(lambda body: http_reply(approval(body)[:15] + approval(body)[15:].upper()), id="uppercase-mac"),
    pytest.param(lambda body: http_reply(approval(body)[:-1]), id="short-mac"),
    pytest.param(lambda body: http_reply(approval(body), approval(body)), id="two-macs"),
    pytest.param(lambda body: http_reply("X-Fitcore-Mac: \xe9"), id="non-ascii-mac"),
    pytest.param(lambda body: http_reply(approval(body), content=b"ok"), id="lowercase-body"),
    pytest.param(lambda body: http_reply(approval(body), content=b"OK\n"), id="trailing-newline"),
    pytest.param(lambda body: http_reply(approval(body), content=b""), id="empty-body"),
    pytest.param(lambda body: http_reply(approval(body), content=b"NO"), id="other-body"),
    pytest.param(lambda body: http_reply(approval(body), length=5), id="truncated-body"),
    *(pytest.param(lambda body, status=status: http_reply(approval(body), f"Location: {URL}", status=status),
                   id=str(status)) for status in (201, 202, 204, 301, 302, 307, 308, 401, 403, 409, 429, 500, 503)),
    pytest.param(lambda body: b"", id="closed-without-reply"),
    pytest.param(lambda body: b"OK", id="not-http"),
    pytest.param(lambda body: b"HTTP/1.1 200 OK\r\n" + b"X-A: b\r\n" * 200 + b"\r\nOK", id="too-many-headers"),
])
def test_anything_but_the_signed_approval_is_denied_without_a_second_attempt(peer, answer):
    peer.answer = answer
    assert denied(peer, dials=1)


@pytest.mark.parametrize("step", ["connect", "send", "read"])
@pytest.mark.parametrize("fault", [TimeoutError(KEY), ConnectionRefusedError(KEY), ConnectionResetError(KEY),
                                   http.client.RemoteDisconnected(KEY), RuntimeError(KEY)], ids=lambda e: type(e).__name__)
def test_transport_errors_are_denied_without_a_retry_or_a_trace(peer, step, fault):
    peer.faults[step] = fault
    assert denied(peer, dials=1)


@pytest.mark.parametrize("url", [
    "", " ", URL + "/", URL + "?a=b", URL + "#a", URL + "\n", " " + URL, URL.upper(), URL.replace("http", "https"),
    "100.64.0.7:18081", URL.replace(":18081", ""), URL.replace("18081", "18082"), URL.replace("18081", "018081"),
    URL.replace("/internal/ai/reservation", ""), URL.replace("/internal", "//internal"),
    URL.replace("100.64", "user:pw@100.64"),
    *(URL.replace("100.64.0.7", host) for host in (
        "localhost", "127.0.0.1", "10.0.0.7", "192.168.0.7", "8.8.8.8", "100.63.255.255", "100.128.0.0",
        "100.64.0.256", "100.064.0.7", "100.64.7", "100.64.0.7.", "100.64.0.7.example.org", "peer.tailnet.ts.net",
        "[fd7a:115c:a1e0::1]", "１00.64.0.7", "100.64.0.٧", "0x64.64.0.7", "1681915911",
        # Only the backend's own address on the namespace link, not its neighbours or another spelling.
        "10.203.77.0", "10.203.77.2", "10.203.77.10", "10.203.78.1", "10.203.77.01", "10.203.77.1.", "10x203.77.1")),
    URL.replace("100.64.0.7:18081", "10.203.77.1:18082"),
], ids=ascii)
def test_an_invalid_url_denies_without_a_connection_or_local_sql(peer, monkeypatch, url):
    monkeypatch.setenv("FITCORE_AI_CLAIM_URL", url)
    assert denied(peer, dials=0)


@pytest.mark.parametrize("token", [None, "", "x" * 31, "x" * 257, "x" * 31 + " ", "x" * 32 + "\n", "é" * 32], ids=ascii)
def test_a_missing_or_weak_key_denies_without_a_connection(peer, monkeypatch, token):
    if token is None:
        monkeypatch.delenv("FITCORE_AI_INTERNAL_TOKEN")
    else:
        monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", token)
    assert denied(peer, dials=0)


@pytest.mark.parametrize("changes", [
    {"reservation_id": "A" * 8 + RID[8:]}, {"reservation_id": "{" + RID + "}"}, {"reservation_id": RID.replace("-", "")},
    {"reservation_id": RID + "\n"}, {"reservation_id": RID + "|DIET"}, {"reservation_id": None},
    {"feature": "DIET"}, {"feature": None},
    {"model": "gpt-5.4|1"}, {"model": "gpt 5.4"}, {"model": "gpt-5.4\n"}, {"model": "gpt-５.4"}, {"model": ""},
    {"max_input": 0}, {"max_input": -1}, {"max_input": True}, {"max_input": 98304.0}, {"max_input": "98304 "},
    {"max_output": 0}, {"max_output": None}, {"max_output": "4096|1"},
], ids=ascii)
def test_a_field_that_does_not_fit_the_contract_is_never_signed(peer, changes):
    with pytest.raises(PermissionError):
        ai_budget.claim_dispatch(diet_hold(**changes))
    if "reservation_id" in changes:
        assert ai_budget._may_report_unused(changes["reservation_id"]) is False
    assert peer.dials == []


def test_nothing_is_logged_or_printed(peer, monkeypatch, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)
    ai_budget.claim_dispatch(diet_hold())
    peer.answer = lambda body: http_reply(status=500)
    assert ai_budget._may_report_unused(RID) is False
    assert not caplog.records and capfd.readouterr() == ("", "")


# Reservation: the paid-call rules do not depend on where the claim is stored

def test_a_denied_claim_stays_charged_and_is_not_asked_again(peer):
    peer.faults["read"] = TimeoutError()
    hold = reservation(str(uuid4()))
    for _ in range(2):
        with pytest.raises(PermissionError):
            hold.begin(payload(), "nlp")
    assert receipt(hold)["x-fitcore-usage"] == "UNKNOWN" and len(peer.dials) == 1


def test_an_oversized_request_is_refused_before_the_service_is_asked(peer):
    hold = reservation(str(uuid4()))
    with pytest.raises(PermissionError):
        hold.begin(payload("가" * 11000), "nlp")
    assert peer.dials == []


@pytest.mark.parametrize("status,usage", [(200, "UNUSED"), (409, "UNKNOWN")])
def test_unused_is_reported_only_when_the_service_confirms_it(peer, status, usage):
    peer.answer = lambda body: http_reply(approval(body), status=status)
    assert receipt(reservation(str(uuid4())))["x-fitcore-usage"] == usage
    assert peer.bodies()[0].startswith(b"UNUSED|")


def test_without_a_url_the_local_ledger_is_used_and_nothing_is_dialed(ledger, monkeypatch):  # noqa: F811
    peer = Peer()
    monkeypatch.setattr(socket, "create_connection", peer.dial)
    monkeypatch.delenv("FITCORE_AI_CLAIM_URL", raising=False)
    monkeypatch.setenv("FITCORE_AI_INTERNAL_TOKEN", KEY)
    rid = ledger.hold()
    assert receipt(reservation(rid))["x-fitcore-usage"] == "UNUSED"
    reservation(rid).begin(payload(), "nlp")
    assert receipt(reservation(rid))["x-fitcore-usage"] == "UNKNOWN"
    assert ledger.claims() == 1 and peer.dials == []


def test_the_api_dispatches_once_per_remote_claim(peer, monkeypatch):
    from fastapi.testclient import TestClient

    import main

    claimed, sent = set(), []

    def ledger_service(body):
        kind, _, _, rid, *_ = body.decode("ascii").split("|")
        if rid in claimed:
            return http_reply(status=409)
        if kind == "CLAIM":
            claimed.add(rid)
        return http_reply(approval(body))

    def model(url, **kwargs):
        sent.append(kwargs)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": "gpt-5.4-nano", "usage": {"prompt_tokens": 284, "completion_tokens": 46, "total_tokens": 330},
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"diet_logs":[],"workout_logs":[],"overall_summary":"기록 없음"}'}}]})

    peer.answer = ledger_service
    monkeypatch.setattr(httpx, "post", model)
    for name, value in {"APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "offline",
                        "FITCORE_AI_PAID_ENABLED": "true"}.items():
        monkeypatch.setenv(name, value)

    def usage(rid, text):
        response = TestClient(main.app).post("/api/ai/parse-log", json={"text": text}, headers={
            "X-Fitcore-Internal-Token": KEY, "X-Fitcore-Reservation-Id": rid, "X-Fitcore-Model": "gpt-5.4-nano",
            "X-Fitcore-Max-Input": "32768", "X-Fitcore-Max-Output": "1536"})
        return response.headers["x-fitcore-usage"]

    rid = str(uuid4())
    assert usage(rid, " ") == "UNUSED" and not sent
    assert usage(rid, "쉬는 날") == "SETTLED"
    assert usage(rid, "쉬는 날") == "UNKNOWN" and usage(rid, " ") == "UNKNOWN"
    peer.faults["connect"] = TimeoutError()
    assert usage(str(uuid4()), "쉬는 날") == "UNKNOWN" and usage(str(uuid4()), " ") == "UNKNOWN"
    assert len(sent) == 1 and KEY not in str(sent) and rid not in str(sent)
