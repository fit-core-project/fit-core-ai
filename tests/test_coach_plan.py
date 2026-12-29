"""POST /api/ai/coach-plan: closed words in, at most one tool name out, one paid call. Synthetic and offline.

The app, the signed claim client and httpx are real. Only the claim server's socket and the provider's transport are
simulated, so these tests see the exact bytes of both and open no connection.
"""
import asyncio
import copy
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

with mock.patch("dotenv.load_dotenv"):  # A developer's .env must not be read or decide a result.
    import main
    from engines import coach_plan, paid_readiness
    from engines.ai_budget import Reservation
from tests.test_private_dispatch import KEY, approval, http_reply, peer  # noqa: F401  (fixture)

PATH = "/api/ai/coach-plan"
MODEL = "gpt-5.4-nano"
PROVIDER_KEY = "sk-proj-" + "Synthetic_0-" * 4
BODY = {"version": 1, "concepts": ["BENCH", "TREND"], "candidates": ["BENCH_TREND", "PLATEAU"]}
NOTHING = {"version": 1, "toolCalls": []}
USAGE = {"input_tokens": 211, "output_tokens": 17, "total_tokens": 228}
PRIVATE = "홍길동 010-1234-5678"

# The agreed vocabulary, written out so that a change in the source is a change of the contract.
CONCEPTS = ["PT", "REMAINING", "SCHEDULE", "UNBOOKED", "WORKOUT", "INACTIVE", "ATTENDANCE", "BENCH", "TREND", "PLATEAU",
            "ENERGY", "DEFICIT", "PROTEIN", "TARGET", "BODY", "GUIDE"]
TOOLS = {
    "GUIDE": "How to use an app feature",
    "PT_BALANCE": "Remaining PT sessions of the selected member",
    "PT_UNSCHEDULED": "Members with no upcoming PT booking",
    "INACTIVE": "Members with no recent workout",
    "AGENDA": "PT schedule for a period",
    "ATTENDANCE": "PT attendance of the selected member",
    "WORKOUT_DATES": "Days on which the selected member worked out",
    "BENCH_TREND": "Bench press change over time",
    "PLATEAU": "Whether bench press or volume has stopped rising",
    "CALORIE_DEFICIT": "Energy intake against expenditure",
    "PROTEIN_GOAL": "Protein intake against the target",
    "BODY_TREND": "Body measurement change over time",
}


def call(name="BENCH_TREND", arguments="{}", **changes):
    return {"type": "function_call", "id": "fc_1", "call_id": "call_1", "status": "completed", "name": name,
            "arguments": arguments, **changes}


def text(content):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": content}]}


def result(*output, **changes):
    return {"id": "resp_1", "object": "response", "model": MODEL + "-2026-03-17", "status": "completed",
            "output": list(output), "usage": USAGE, **changes}


class Provider:
    def __init__(self):
        self.requests, self.fault = [], None
        self.answer = lambda: httpx.Response(200, json=result(call()))

    def handle(self, request):
        self.requests.append(request)
        if self.fault:
            raise self.fault
        return self.answer()


@pytest.fixture
def world(peer, monkeypatch):  # noqa: F811
    """A complete synthetic production configuration, a claim server that approves each id once, and a provider."""
    for name in ("OPENAI_NLP_MODEL", "OPENAI_NLP_MAX_TOKENS", "OPENAI_NLP_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {"APP_ENV": "production", "LLM_PROVIDER": "openai", "OPENAI_API_KEY": PROVIDER_KEY,
                        "FITCORE_AI_PAID_ENABLED": "true"}.items():
        monkeypatch.setenv(name, value)
    claimed, provider = set(), Provider()

    def ledger(body):
        kind, _, _, rid, *_ = body.decode("ascii").split("|")
        if rid in claimed:
            return http_reply(status=409)
        if kind == "CLAIM":
            claimed.add(rid)
        return http_reply(approval(body))

    peer.answer = ledger
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _, request: provider.handle(request))
    client = TestClient(main.app)

    def post(body=BODY, rid=None, *, content=None, **changes):
        headers = {"Content-Type": "application/json", "Accept": "application/json", "X-Fitcore-Internal-Token": KEY,
                   "X-Fitcore-Reservation-Id": rid or str(uuid4()), "X-Fitcore-Model": MODEL,
                   "X-Fitcore-Max-Input": "32768", "X-Fitcore-Max-Output": "1536",
                   **{name.replace("_", "-"): value for name, value in changes.items()}}
        headers = {name: value for name, value in headers.items() if value is not None}
        return client.post(PATH, headers=headers, content=json.dumps(body) if content is None else content)

    def questions(kind):
        return [body.decode("ascii").split("|")[3:] for body in peer.bodies() if body.startswith(kind + b"|")]

    return SimpleNamespace(post=post, client=client, peer=peer, provider=provider,
                           claims=lambda: questions(b"CLAIM"), unused=lambda: questions(b"UNUSED"))


def usage(response):
    return response.headers.get_list("x-fitcore-usage")


def assert_nothing(response, receipt):
    assert response.status_code == 200 and response.json() == NOTHING and usage(response) == [receipt]
    assert ("x-fitcore-input-tokens" in response.headers) is (receipt == "SETTLED")


# The one call

def test_one_claimed_call_returns_the_tool_that_the_model_called(world):
    rid = str(uuid4())
    response = world.post(rid=rid)
    assert response.status_code == 200 and len(response.content) <= 1024
    assert response.json() == {"version": 1, "toolCalls": [{"name": "BENCH_TREND", "arguments": {}}]}
    assert response.headers.get_list("content-type") == ["application/json"]
    receipt = {name: response.headers.get_list(name) for name in response.headers if name.startswith("x-fitcore-")}
    assert receipt == {"x-fitcore-reservation-id": [rid], "x-fitcore-usage": ["SETTLED"],
                       "x-fitcore-input-tokens": ["211"], "x-fitcore-output-tokens": ["17"]}

    assert world.claims() == [[rid, "WORKOUT", MODEL, "32768", "1536"]] and world.unused() == []
    [request] = world.provider.requests
    assert (request.method, str(request.url)) == ("POST", "https://api.openai.com/v1/responses")
    assert request.headers["authorization"] == f"Bearer {PROVIDER_KEY}"
    timeout = request.extensions["timeout"]
    assert 0 < timeout["connect"] <= 2 and 0 < timeout["read"] <= 9
    nothing = {"type": "object", "properties": {}, "additionalProperties": False}
    sent = json.loads(request.content)
    assert "BENCH" not in sent.pop("instructions")
    assert sent == {
        "model": MODEL, "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": 128,
        "input": [{"role": "user", "content": "BENCH TREND"}],
        "tools": [{"type": "function", "name": name, "description": TOOLS[name], "strict": False, "parameters": nothing}
                  for name in ("BENCH_TREND", "PLATEAU")],
        "tool_choice": "auto", "parallel_tool_calls": False}
    wire = f"{request.headers.raw}{request.content}"
    assert KEY not in wire and rid not in wire and "fitcore" not in wire.lower()


def test_the_largest_request_fits_the_documented_input_cap(world):
    everything = {"version": 1, "concepts": CONCEPTS, "candidates": list(TOOLS)}
    assert usage(world.post(everything, X_Fitcore_Max_Input="8192")) == ["SETTLED"]
    sent = json.loads(world.provider.requests[0].content)
    assert sent["input"] == [{"role": "user", "content": " ".join(CONCEPTS)}]
    assert {tool["name"]: tool["description"] for tool in sent["tools"]} == TOOLS
    assert coach_plan.CONCEPTS == set(CONCEPTS) and coach_plan.TOOLS == TOOLS


@pytest.mark.parametrize("reserved,asked", [("16", 16), ("64", 64), ("128", 128), ("129", 128), ("8192", 128)])
def test_the_output_is_capped_by_the_reservation_and_by_128(world, reserved, asked):
    world.provider.answer = lambda: httpx.Response(200, json=result(call(), usage={
        "input_tokens": 211, "output_tokens": 16, "total_tokens": 227}))
    assert usage(world.post(X_Fitcore_Max_Output=reserved)) == ["SETTLED"]
    assert json.loads(world.provider.requests[0].content)["max_output_tokens"] == asked
    assert world.claims()[0][4] == reserved


def test_the_model_is_the_one_of_the_workout_plan(world, monkeypatch):
    monkeypatch.setenv("OPENAI_NLP_MODEL", "gpt-5.4-mini")
    assert world.post().status_code == 403
    world.provider.answer = lambda: httpx.Response(200, json=result(call(), model="gpt-5.4-mini"))
    assert usage(world.post(X_Fitcore_Model="gpt-5.4-mini")) == ["SETTLED"]
    assert json.loads(world.provider.requests[0].content)["model"] == "gpt-5.4-mini"


def test_a_reservation_is_spent_once(world):
    rid = str(uuid4())
    assert usage(world.post(rid=rid)) == ["SETTLED"]
    assert_nothing(world.post(rid=rid), "UNKNOWN")
    assert len(world.provider.requests) == 1 and len(world.claims()) == 2


# Access

def bare(path, headers):
    """The ASGI call itself, in which reading the body fails the test."""
    sent = []

    async def receive():
        raise AssertionError("The body was read")

    async def send(message):
        sent.append(message)

    asyncio.run(main.app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "server": ("testserver", 80), "client": ("127.0.0.1", 1), "path": path, "root_path": "", "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers]}, receive, send))
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:])


@pytest.mark.parametrize("path", [PATH, PATH + "/", PATH + "\n", PATH + "\n/"], ids=ascii)
@pytest.mark.parametrize("token", [[], [KEY[:-1]], [KEY + "x"], ["y" * 32], [KEY, KEY]],
                         ids=["absent", "short", "long", "wrong", "twice"])
def test_without_the_exact_token_the_body_is_not_read(world, path, token):
    headers = [("X-Fitcore-Internal-Token", value) for value in token] + [
        ("X-Fitcore-Reservation-Id", str(uuid4())), ("X-Fitcore-Model", MODEL),
        ("X-Fitcore-Max-Input", "32768"), ("X-Fitcore-Max-Output", "1536"), ("Content-Type", "application/json")]
    assert bare(path, headers) == (403, b'{"detail":"Forbidden"}')
    assert world.peer.dials == [] and world.provider.requests == []


def test_keyless_local_development_is_refused_unread(world, monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("FITCORE_AI_INTERNAL_TOKEN")
    assert bare(PATH, [("Content-Type", "application/json")]) == (403, b'{"detail":"Forbidden"}')
    assert world.peer.dials == [] and world.provider.requests == []


@pytest.mark.parametrize("header,value", [
    ("Reservation_Id", None), ("Reservation_Id", "bogus"), ("Reservation_Id", "A1111111-1111-4111-8111-111111111111"),
    ("Reservation_Id", "11111111-1111-1111-8111-111111111111"), ("Model", None), ("Model", "gpt-5.4"),
    ("Model", MODEL + "-2026-03-17"), ("Max_Input", None), ("Max_Input", "0"), ("Max_Input", "200001"),
    ("Max_Output", None), ("Max_Output", "0"), ("Max_Output", "8193"), ("Max_Output", "128.0"), ("Max_Output", "-1"),
])
@pytest.mark.parametrize("enabled", ["true", "false"])
def test_a_missing_or_wrong_reservation_header_is_refused(world, monkeypatch, header, value, enabled):
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", enabled)
    assert world.post(**{"X_Fitcore_" + header: value}).status_code == 403
    assert world.peer.dials == [] and world.provider.requests == []


# The body

def changed(**changes):
    return json.dumps({**BODY, **changes}, ensure_ascii=False)


INVALID = {
    "empty": "", "not-json": "{", "null": "null", "array": "[]", "text": '"BENCH"', "nested": "[" * 2000,
    "bom": b"\xef\xbb\xbf" + changed().encode(), "utf-16": changed().encode("utf-16"), "not-utf-8": b'{"\xff": 1}',
    "trailing": changed() + "{}",
    "no-version": json.dumps({key: BODY[key] for key in ("concepts", "candidates")}),
    "no-concepts": json.dumps({key: BODY[key] for key in ("version", "candidates")}),
    "no-candidates": json.dumps({key: BODY[key] for key in ("version", "concepts")}),
    "question": changed(question=PRIVATE), "history": changed(history=[]), "private-key": changed(**{PRIVATE: 1}),
    "duplicate-key": changed()[:-1] + ', "version": 1}',
    "duplicate-list": changed()[:-1] + ', "concepts": ["PT"]}',
    **{f"version-{value!r}": changed(version=value) for value in (0, 2, 1.0, True, "1", None, [1])},
    "concept-unknown": changed(concepts=[PRIVATE]), "concept-lowercase": changed(concepts=["bench"]),
    "concept-padded": changed(concepts=["BENCH "]), "concept-is-a-tool": changed(concepts=["BENCH_TREND"]),
    "concept-sentinel": changed(concepts=["UNKNOWN"]), "concept-number": changed(concepts=[1]),
    "concept-null": changed(concepts=[None]), "concept-list": changed(concepts=[["BENCH"]]),
    "concept-object": changed(concepts=["BENCH", {}]), "concepts-none": changed(concepts=[]),
    "concepts-text": changed(concepts="BENCH"), "concepts-null": changed(concepts=None),
    "concepts-object": changed(concepts={"BENCH": 1}), "concepts-repeated": changed(concepts=["BENCH", "BENCH"]),
    "concepts-17": changed(concepts=[*CONCEPTS, "PT"]),
    "candidate-unknown": changed(candidates=["UNKNOWN"]), "candidate-private": changed(candidates=[PRIVATE]),
    "candidate-is-a-concept": changed(candidates=["BENCH"]),
    "candidate-object": changed(candidates=[{"name": "GUIDE"}]),
    "candidates-none": changed(candidates=[]), "candidates-null": changed(candidates=None),
    "candidates-repeated": changed(candidates=["GUIDE", "PLATEAU", "GUIDE"]),
    "candidates-13": changed(candidates=[*TOOLS, "GUIDE"]),
}


@pytest.mark.parametrize("content", INVALID.values(), ids=map(ascii, INVALID))
def test_any_other_body_is_refused_before_the_claim_and_not_repeated(world, content, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    response = world.post(content=content)
    assert response.status_code == 422 and response.json() == {"detail": "Invalid coach plan request"}
    assert world.claims() == [] and world.provider.requests == []
    seen = f"{response.headers}{caplog.text}{capfd.readouterr()}"
    assert not [part for part in (PRIVATE, "010-1234", KEY, PROVIDER_KEY) if part in seen]


def test_the_body_may_have_2048_bytes_and_no_more(world):
    whole = json.dumps(BODY)
    assert usage(world.post(content=whole.ljust(2048))) == ["SETTLED"]
    assert world.post(content=whole.ljust(2049)).status_code == 413
    assert world.post(content=iter([b" " * 1500, b" " * 1500])).status_code == 413  # No declared length.
    assert len(world.claims()) == len(world.provider.requests) == 1


@pytest.mark.parametrize("media,status", [
    (None, 415), ("text/plain", 415), ("application/x-www-form-urlencoded", 415), ("application/jsonp", 415),
    ("application/json; charset=utf-8", 200), ("Application/JSON", 200)])
def test_only_json_is_read(world, media, status):
    assert world.post(Content_Type=media).status_code == status
    assert len(world.provider.requests) == (status == 200)


# No call possible: nothing is claimed, so the money can be released

@pytest.mark.parametrize("settings,headers", [
    ({"FITCORE_AI_PAID_ENABLED": None}, {}), ({"FITCORE_AI_PAID_ENABLED": "false"}, {}),
    ({"FITCORE_AI_PAID_ENABLED": "true "}, {}), ({"OPENAI_API_KEY": None}, {}), ({"OPENAI_API_KEY": " "}, {}),
    ({"APP_ENV": "local", "LLM_PROVIDER": "local"}, {}),
    ({}, {"X_Fitcore_Max_Output": "15"}), ({}, {"X_Fitcore_Max_Output": "1"}), ({}, {"X_Fitcore_Max_Input": "2048"}),
], ids=str)
@pytest.mark.parametrize("confirmed", [True, False])
def test_without_a_possible_call_the_answer_is_empty_and_unused(world, monkeypatch, settings, headers, confirmed):
    for name, value in settings.items():
        monkeypatch.setenv(name, value) if value is not None else monkeypatch.delenv(name)
    if not confirmed:
        world.peer.faults["read"] = TimeoutError()
    rid = str(uuid4())
    assert_nothing(world.post(rid=rid, **headers), "UNUSED" if confirmed else "UNKNOWN")
    assert world.claims() == [] and world.unused() == [[rid]] and world.provider.requests == []


def test_switched_off_still_refuses_a_bad_body(world, monkeypatch):
    monkeypatch.setenv("FITCORE_AI_PAID_ENABLED", "false")
    assert world.post(content=changed(question=PRIVATE)).status_code == 422


# What the model may answer

@pytest.mark.parametrize("answer", [
    result(), result(text("BENCH_TREND")), result(text('{"name": "BENCH_TREND", "arguments": {}}')),
    result(call(), call("PLATEAU")), result(call(), call()), result(call("GUIDE")), result(call("DELETE_MEMBER")),
    result(call("bench_trend")), result(call(None)), result(call(["BENCH_TREND"])),
    result(call(arguments='{"member": "1"}')), result(call(arguments="[]")), result(call(arguments="")),
    result(call(arguments="{")), result(call(arguments=None)), result(call(arguments="null")),
    result(call(status="incomplete")), result(call(), status="incomplete"), result(call(), status="failed"),
    result(call(type="custom_tool_call")), result(output=None), result(output=[None]), result(output=[{}]),
], ids=lambda answer: ascii(answer["output"])[:60] + answer["status"])
def test_anything_but_one_plain_call_of_a_candidate_is_no_choice(world, answer):
    world.provider.answer = lambda: httpx.Response(200, json=answer)
    assert_nothing(world.post(), "SETTLED")
    assert len(world.provider.requests) == 1


def test_words_next_to_a_real_call_do_not_change_it(world):
    world.provider.answer = lambda: httpx.Response(200, json=result(text("PLATEAU"), call()))
    assert world.post().json()["toolCalls"] == [{"name": "BENCH_TREND", "arguments": {}}]


@pytest.mark.parametrize("changes", [
    {"usage": None}, {"usage": {}}, {"usage": {**USAGE, "total_tokens": 229}}, {"usage": {**USAGE, "input_tokens": 0}},
    {"usage": {"input_tokens": 211, "output_tokens": True, "total_tokens": 212}},
    {"usage": {"input_tokens": 40000, "output_tokens": 17, "total_tokens": 40017}},
    {"usage": {"input_tokens": 211, "output_tokens": 1537, "total_tokens": 1748}},
    {"model": "gpt-5.4"}, {"model": None},
], ids=str)
def test_a_call_without_a_usable_receipt_is_not_returned(world, changes):
    world.provider.answer = lambda: httpx.Response(200, json=result(call(), **changes))
    assert_nothing(world.post(), "UNKNOWN")


@pytest.mark.parametrize("answer", [b"", b"[]", b"null", b"BENCH_TREND", b"\xff"])
def test_an_unreadable_answer_is_no_choice(world, answer):
    world.provider.answer = lambda: httpx.Response(200, content=answer)
    assert_nothing(world.post(), "UNKNOWN")


# Failures after the claim: the money stays reserved and nothing is sent again

@pytest.mark.parametrize("failure", [
    400, 401, 404, 429, 500, 302, httpx.ReadTimeout(PRIVATE), httpx.ConnectError(PROVIDER_KEY),
    httpx.LocalProtocolError(PROVIDER_KEY), RuntimeError(PRIVATE)], ids=ascii)
def test_a_failed_call_is_not_repeated_and_leaves_no_trace(world, failure, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    if isinstance(failure, Exception):
        world.provider.fault = failure
    else:
        world.provider.answer = lambda: httpx.Response(failure, json=result(call()), headers={"Location": "/again"})
    rid = str(uuid4())
    response = world.post(rid=rid)
    assert_nothing(response, "UNKNOWN")
    assert len(world.provider.requests) == len(world.claims()) == 1 and world.unused() == []
    logs = caplog.text + "".join(capfd.readouterr())
    assert "[coach plan] nothing chosen: " in logs
    assert not [part for part in (PRIVATE, PROVIDER_KEY, KEY, rid, "BENCH") if part in logs + response.text]


def test_a_successful_choice_is_not_logged(world, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    rid = str(uuid4())
    assert usage(world.post(rid=rid)) == ["SETTLED"]
    logs = caplog.text + "".join(capfd.readouterr())
    assert not [part for part in (PROVIDER_KEY, KEY, rid, "BENCH") if part in logs]


@pytest.mark.parametrize("answer", [http_reply(status=409), http_reply()], ids=["refused", "unsigned"])
def test_a_denied_claim_reaches_no_model(world, answer):
    world.peer.answer = lambda body: answer
    assert_nothing(world.post(), "UNKNOWN")
    assert len(world.peer.dials) == 1 and world.provider.requests == []


def test_a_claim_that_used_up_the_time_reaches_no_model(world, monkeypatch):
    monkeypatch.setattr(coach_plan, "_SECONDS", 0.9)
    assert_nothing(world.post(), "UNKNOWN")
    assert len(world.claims()) == 1 and world.provider.requests == []


def test_a_model_that_never_answers_does_not_hold_the_backend(world, monkeypatch):
    release, finished = threading.Event(), threading.Event()

    def answer():
        release.wait(20)
        finished.set()
        return httpx.Response(200, json=result(call()))

    world.provider.answer = answer
    monkeypatch.setattr(coach_plan, "_SECONDS", 1.5)
    started = time.monotonic()
    try:
        assert_nothing(world.post(), "UNKNOWN")
        assert not finished.is_set() and time.monotonic() - started < 10
    finally:
        release.set()
        assert finished.wait(5)
    assert len(world.provider.requests) == 1


def test_the_real_limit_is_shorter_than_the_backends_ten_seconds():
    assert coach_plan._SECONDS < 10


# The guard: only this exact request, and only on its own hold

def request_for(cap=128):
    return coach_plan.build_request(MODEL, ["BENCH"], ["BENCH_TREND"], cap)


def hold(feature="coach"):
    return Reservation(str(uuid4()), feature, MODEL, 32768, 1536)


@pytest.mark.parametrize("change", [
    pytest.param(lambda p: p.update(service_tier="priority"), id="service-tier"),
    pytest.param(lambda p: p.update(background=True), id="background"),
    pytest.param(lambda p: p.update(store=True), id="stored"),
    pytest.param(lambda p: p.update(instructions=PRIVATE), id="other-instructions"),
    pytest.param(lambda p: p["input"][0].update(content="BENCH " + PRIVATE), id="other-words"),
    pytest.param(lambda p: p["input"].append({"role": "user", "content": "TREND"}), id="second-message"),
    pytest.param(lambda p: p["tools"].append({"type": "web_search"}), id="hosted-tool"),
    pytest.param(lambda p: p["tools"][0].update(name="DELETE_MEMBER"), id="other-tool"),
    pytest.param(lambda p: p["tools"][0].update(description=PRIVATE), id="other-description"),
    pytest.param(lambda p: p["tools"][0]["parameters"]["properties"].update(member={"type": "string"}), id="parameter"),
    pytest.param(lambda p: p["tools"][0]["parameters"].update(additionalProperties=True), id="open-schema"),
    pytest.param(lambda p: p.update(tools=[]), id="no-tools"),
    pytest.param(lambda p: p.update(tool_choice="required"), id="forced"),
    pytest.param(lambda p: p.update(parallel_tool_calls=True), id="parallel"),
    pytest.param(lambda p: p.update(max_output_tokens=129), id="output-129"),
    pytest.param(lambda p: p.pop("max_output_tokens"), id="no-output-cap"),
])
def test_a_request_that_is_not_the_closed_one_is_never_claimed(peer, change):  # noqa: F811
    payload = copy.deepcopy(request_for())
    change(payload)
    with pytest.raises(PermissionError):
        hold().begin(payload, "coach")
    assert peer.dials == []
    hold().begin(request_for(), "coach")
    assert len(peer.dials) == 1


def test_the_two_users_of_a_workout_reservation_cannot_swap_holds(peer):  # noqa: F811
    chat = {"model": MODEL, "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 9}
    for owner, payload, feature in (("nlp", request_for(), "coach"), ("coach", chat, "nlp"),
                                    ("nlp", request_for(), "nlp"), ("coach", chat, "coach")):
        with pytest.raises(PermissionError):
            hold(owner).begin(payload, feature)
    assert peer.dials == []


# Capability

@pytest.fixture
def readiness(world, monkeypatch):
    monkeypatch.setattr(paid_readiness, "time", SimpleNamespace(time=lambda: paid_readiness._EXPIRES_AT - 1))

    def ask(token=KEY):
        response = world.client.get("/internal/ai/paid-readiness", headers={"X-Fitcore-Internal-Token": token})
        return response.headers.get_list("x-fitcore-coach-plan"), response

    yield ask
    assert world.peer.dials == [] and world.provider.requests == []


def test_readiness_names_the_contract_version_beside_an_unchanged_body(readiness):
    version, response = readiness()
    assert version == ["1"] and response.json().keys() == {"paidReady", "readyFeatures"}
    assert "WORKOUT" in response.json()["readyFeatures"]


@pytest.mark.parametrize("name,value", [
    ("FITCORE_AI_PAID_ENABLED", "false"), ("OPENAI_API_KEY", " "), ("FITCORE_AI_CLAIM_URL", ""), ("APP_ENV", "local"),
    ("OPENAI_NLP_MODEL", "gpt-5.4")])
def test_readiness_does_not_offer_a_planner_that_cannot_run(readiness, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    version, response = readiness()
    assert response.status_code == 200 and version == []


def test_the_capability_needs_the_token(readiness):
    version, response = readiness("y" * 32)
    assert response.status_code == 403 and version == []
