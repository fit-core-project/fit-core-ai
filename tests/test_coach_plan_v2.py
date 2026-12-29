"""POST /api/ai/coach-plan version 2: listed words in, one to three dated tool calls out, one paid call.

Synthetic and offline, on the same real app and simulated peers as the version 1 tests. What the model would choose
for a real question is not tested here: these tests fix what it is asked and which of its answers are accepted.
"""
import copy
import json
import logging
import unicodedata
from uuid import uuid4

import httpx
import pytest

from tests.test_coach_plan import (  # noqa: F401  (fixtures)
    BODY as BODY_V1, KEY, MODEL, PRIVATE, PROVIDER_KEY, USAGE, call, coach_plan, hold, http_reply, peer, readiness,
    result, text, usage, world)
from engines import coach_plan_v2

WORDS = ["회원", "이번주", "다음주", "월요일", "일정", "단백질", "는"]
BODY = {"version": 2, "terms": ["다음주", "월요일", "일정"], "selected": True, "topic": "UNKNOWN", "period": "TODAY"}
NOTHING = {"version": 2, "toolCalls": []}

# The agreed names, written out so that a change in the source is a change of the contract.
NAMES = ["GUIDE", "UNKNOWN", "PT_BALANCE", "PT_UNSCHEDULED", "INACTIVE", "AGENDA", "ATTENDANCE", "WORKOUT_DATES",
         "BENCH_TREND", "PLATEAU", "CALORIE_DEFICIT", "PROTEIN_GOAL", "BODY_TREND", "LOW_ATTENDANCE", "ROSTER_PLATEAU"]
PERIODS = ["DEFAULT", "TODAY", "THIS_WEEK", "NEXT_WEEK", "THIS_MONTH", "LAST_MONTH", "LAST_14_DAYS", "LAST_3_MONTHS",
           "THIS_WEEK_MON", "THIS_WEEK_TUE", "THIS_WEEK_WED", "THIS_WEEK_THU", "THIS_WEEK_FRI", "THIS_WEEK_SAT",
           "THIS_WEEK_SUN", "NEXT_WEEK_MON", "NEXT_WEEK_TUE", "NEXT_WEEK_WED", "NEXT_WEEK_THU", "NEXT_WEEK_FRI",
           "NEXT_WEEK_SAT", "NEXT_WEEK_SUN"]


@pytest.fixture(autouse=True)
def words(monkeypatch):
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset(WORDS))


def plan(*calls):
    return call("plan", json.dumps({"calls": [{"name": name, "period": period} for name, period in calls]}))


def answers(world, *output, **changes):  # noqa: F811
    world.provider.answer = lambda: httpx.Response(200, json=result(*output, **changes))


def tool_calls(*calls):
    return [{"name": name, "arguments": {"period": period}} for name, period in calls]


def assert_nothing(response, receipt):
    assert response.status_code == 200 and response.json() == NOTHING and usage(response) == [receipt]
    assert ("x-fitcore-input-tokens" in response.headers) is (receipt == "SETTLED")


# The one call

def test_one_claimed_call_returns_the_plan(world):  # noqa: F811
    answers(world, plan(("AGENDA", "NEXT_WEEK_MON")))
    rid = str(uuid4())
    response = world.post(BODY, rid=rid)
    assert response.status_code == 200
    assert response.json() == {
        "version": 2, "toolCalls": [{"name": "AGENDA", "arguments": {"period": "NEXT_WEEK_MON"}}]}
    receipt = {name: response.headers.get_list(name) for name in response.headers if name.startswith("x-fitcore-")}
    assert receipt == {"x-fitcore-reservation-id": [rid], "x-fitcore-usage": ["SETTLED"],
                       "x-fitcore-input-tokens": ["211"], "x-fitcore-output-tokens": ["17"]}

    assert world.claims() == [[rid, "WORKOUT", MODEL, "32768", "1536"]] and world.unused() == []
    [request] = world.provider.requests
    assert (request.method, str(request.url)) == ("POST", "https://api.openai.com/v1/responses")
    sent = json.loads(request.content)
    assert sent.pop("instructions") == coach_plan_v2._INSTRUCTIONS
    [message], [tool] = sent.pop("input"), sent.pop("tools")
    assert message.keys() == {"role", "content"} and message["role"] == "user"
    assert json.loads(message["content"]) == {key: BODY[key] for key in ("terms", "selected", "topic", "period")}
    assert sent == {"model": MODEL, "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": 128,
                    "tool_choice": "required", "parallel_tool_calls": False}
    assert (tool["type"], tool["name"], tool["strict"]) == ("function", "plan", True)
    assert tool["parameters"] == {
        "type": "object", "additionalProperties": False, "required": ["calls"], "properties": {"calls": {
            "type": "array", "minItems": 1, "maxItems": 3, "items": {
                "type": "object", "additionalProperties": False, "required": ["name", "period"], "properties": {
                    "name": {"type": "string", "enum": NAMES}, "period": {"type": "string", "enum": PERIODS}}}}}}
    wire = f"{request.headers.raw}{request.content}"
    assert KEY not in wire and rid not in wire and "fitcore" not in wire.lower()


@pytest.mark.parametrize("calls", [
    [("UNKNOWN", "DEFAULT")], [("GUIDE", "DEFAULT")], [("ROSTER_PLATEAU", "LAST_3_MONTHS")],
    [("AGENDA", "THIS_WEEK"), ("AGENDA", "NEXT_WEEK")], [("PROTEIN_GOAL", "TODAY"), ("AGENDA", "TODAY")],
    [("LOW_ATTENDANCE", "LAST_MONTH"), ("BODY_TREND", "LAST_14_DAYS"), ("PT_BALANCE", "DEFAULT")],
], ids=str)
def test_one_to_three_distinct_calls_keep_their_order(world, calls):  # noqa: F811
    answers(world, text("설명"), plan(*calls))
    response = world.post(BODY)
    assert response.json() == {"version": 2, "toolCalls": tool_calls(*calls)} and usage(response) == ["SETTLED"]
    assert len(world.provider.requests) == 1


def test_every_name_and_period_can_be_answered(world):  # noqa: F811
    for name, period in [*((name, "DEFAULT") for name in NAMES), *(("AGENDA", period) for period in PERIODS)]:
        answers(world, plan((name, period)))
        assert world.post(BODY).json()["toolCalls"] == tool_calls((name, period))


def test_the_instructions_explain_every_name_and_period_kind():
    text_of = coach_plan_v2._INSTRUCTIONS
    assert not [name for name in NAMES if f"- {name}: " not in text_of]
    assert not [period for period in PERIODS[:8] if period not in text_of]
    assert "THIS_WEEK_MON" in text_of and "NEXT_WEEK_SUN" in text_of


@pytest.mark.parametrize("reserved,asked", [("16", 16), ("64", 64), ("129", 128), ("8192", 128)])
def test_the_output_cap_is_the_one_of_version_1(world, reserved, asked):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")), usage={"input_tokens": 211, "output_tokens": 16, "total_tokens": 227})
    assert usage(world.post(BODY, X_Fitcore_Max_Output=reserved)) == ["SETTLED"]
    assert json.loads(world.provider.requests[0].content)["max_output_tokens"] == asked


def test_both_versions_are_served_side_by_side(world):  # noqa: F811
    assert world.post(BODY_V1).json() == {"version": 1, "toolCalls": [{"name": "BENCH_TREND", "arguments": {}}]}
    answers(world, plan(("AGENDA", "TODAY")))
    assert world.post(BODY).json() == {"version": 2, "toolCalls": tool_calls(("AGENDA", "TODAY"))}
    assert world.post(BODY_V1).json() == {"version": 1, "toolCalls": []}  # A plan is no version 1 candidate.
    answers(world, call())
    assert world.post(BODY).json() == NOTHING  # A version 1 tool is no plan.


# The body

def changed(**changes):
    return json.dumps({**BODY, **changes}, ensure_ascii=False)


@pytest.mark.parametrize("changes", [
    *({"topic": name} for name in NAMES), *({"period": period} for period in PERIODS[1:]), {"selected": False},
    {"terms": ["는"]}, {"terms": ["회원", "회원", "일정", "회원"]}, {"terms": ["일정"] * 80},
], ids=lambda changes: ascii(changes)[:60])
def test_a_valid_question_reaches_the_model_unchanged(world, changes):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")))
    assert usage(world.post(content=changed(**changes))) == ["SETTLED"]
    sent = json.loads(json.loads(world.provider.requests[0].content)["input"][0]["content"])
    assert {"version": 2, **sent} == {**BODY, **changes}


def test_neither_key_order_nor_escaping_matters(world):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")))
    long = {**BODY, "terms": ["다음주", "월요일"] * 40}
    escaped = json.dumps(dict(reversed(long.items())))
    assert len(escaped) > 1600 and "\\u" in escaped
    assert usage(world.post(content=escaped)) == ["SETTLED"]
    assert usage(world.post(content=changed(terms=long["terms"]))) == ["SETTLED"]
    first, second = world.provider.requests
    assert first.content == second.content


INVALID = {
    **{f"without-{key}": json.dumps({name: BODY[name] for name in BODY if name != key}) for key in BODY},
    "question": changed(question=PRIVATE), "member": changed(memberId=1), "private-key": changed(**{PRIVATE: 1}),
    "concepts": changed(concepts=["BENCH"]), "version-1-body": json.dumps({**BODY_V1, "version": 2}),
    "duplicate-key": changed()[:-1] + ', "version": 2}', "duplicate-terms": changed()[:-1] + ', "terms": ["는"]}',
    "trailing": changed() + "{}", "array": "[" + changed() + "]",
    **{f"version-{value!r}": changed(version=value) for value in (1, 3, 2.0, True, "2", None, [2])},
    "terms-none": changed(terms=[]), "terms-81": changed(terms=["일정"] * 81), "terms-null": changed(terms=None),
    "terms-text": changed(terms="일정"), "terms-object": changed(terms={"일정": 1}),
    "term-unlisted": changed(terms=["일정", PRIVATE]), "term-padded": changed(terms=["일정 "]),
    "term-empty": changed(terms=[""]), "term-joined": changed(terms=["다음주 일정"]),
    "term-decomposed": changed(terms=[unicodedata.normalize("NFD", "일정")]), "term-number": changed(terms=[1]),
    "term-null": changed(terms=[None]), "term-list": changed(terms=[["일정"]]), "term-surrogate": changed()[:-1].replace(
        "일정", "\\ud800") + "}",
    **{f"selected-{value!r}": changed(selected=value) for value in (1, 0, "true", None)},
    **{f"topic-{value!r}": changed(topic=value) for value in (
        "", "agenda", "BENCH", "DELETE_MEMBER", None, ["AGENDA"])},
    **{f"period-{value!r}": changed(period=value) for value in (
        "DEFAULT", "UNKNOWN", "", "today", "TOMORROW", "LAST_WEEK", "2026-12-29", None, ["TODAY"])},
}


@pytest.mark.parametrize("content", INVALID.values(), ids=map(ascii, INVALID))
def test_any_other_body_is_refused_before_the_claim_and_not_repeated(world, content, caplog, capfd):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    response = world.post(content=content)
    assert response.status_code == 422 and response.json() == {"detail": "Invalid coach plan request"}
    assert world.claims() == [] and world.provider.requests == []
    seen = f"{response.headers}{caplog.text}{capfd.readouterr()}"
    assert not [part for part in (PRIVATE, "010-1234", KEY, PROVIDER_KEY) if part in seen]


def test_only_version_2_may_exceed_the_size_of_version_1(world):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")))
    assert usage(world.post(content=json.dumps(BODY).ljust(8192))) == ["SETTLED"]
    assert world.post(content=json.dumps(BODY).ljust(8193)).status_code == 413
    assert world.post(content=json.dumps({**BODY, "topic": "?"}).ljust(2049)).status_code == 422
    assert world.post(content=json.dumps(BODY_V1).ljust(2049)).status_code == 413
    assert world.post(content="{".ljust(2049)).status_code == 413
    assert len(world.claims()) == len(world.provider.requests) == 1


# What the model may answer

def raw_plan(arguments):
    return call("plan", arguments if isinstance(arguments, str) else json.dumps(arguments))


ONE = {"name": "AGENDA", "period": "TODAY"}


@pytest.mark.parametrize("output", [
    [], [text(json.dumps({"calls": [ONE]}))], [plan(("AGENDA", "TODAY")), plan(("AGENDA", "TODAY"))],
    [{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": PRIVATE}]}],
    [call("AGENDA", '{"period": "TODAY"}')], [call("plan", None)], [raw_plan("")], [raw_plan("{")], [raw_plan([ONE])],
    [raw_plan({})], [raw_plan({"calls": []})], [raw_plan({"calls": None})], [raw_plan({"calls": ONE})],
    [raw_plan({"calls": [ONE], "sql": "SELECT 1"})], [raw_plan('{"calls": [], "calls": [%s]}' % json.dumps(ONE))],
    [raw_plan({"calls": [{**ONE, "memberId": 1}]})], [raw_plan({"calls": [{"name": "AGENDA"}]})],
    [raw_plan({"calls": ["AGENDA"]})], [raw_plan({"calls": [ONE, None]})],
    [plan(("DELETE_MEMBER", "TODAY"))], [plan(("agenda", "TODAY"))], [plan((["AGENDA"], "TODAY"))],
    [plan(("AGENDA", "TOMORROW"))], [plan(("AGENDA", None))], [plan(("AGENDA", "TODAY"), ("AGENDA", "LAST_WEEK"))],
    [plan(("AGENDA", "TODAY"), ("AGENDA", "TODAY"))], [plan(*(("AGENDA", period) for period in PERIODS[:4]))],
    [plan(("UNKNOWN", "DEFAULT"), ("AGENDA", "TODAY"))], [plan(("AGENDA", "TODAY"), ("UNKNOWN", "DEFAULT"))],
    [plan(("UNKNOWN", "DEFAULT"), ("UNKNOWN", "TODAY"))], [{**plan(("AGENDA", "TODAY")), "status": "incomplete"}],
], ids=lambda output: ascii(output)[:90])
def test_a_plan_that_breaks_the_contract_is_no_choice_and_not_repaired(world, output):  # noqa: F811
    answers(world, *output)
    assert_nothing(world.post(BODY), "SETTLED")
    assert len(world.provider.requests) == 1


@pytest.mark.parametrize("changes,receipt", [
    ({"status": "incomplete"}, "SETTLED"), ({"usage": None}, "UNKNOWN"), ({"model": "gpt-5.4"}, "UNKNOWN"),
    ({"usage": {**USAGE, "total_tokens": 1}}, "UNKNOWN")], ids=str)
def test_a_plan_needs_a_complete_answer_and_a_usable_receipt(world, changes, receipt):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")), **changes)
    assert_nothing(world.post(BODY), receipt)


# Money

def test_a_reservation_is_spent_once_across_versions(world):  # noqa: F811
    answers(world, plan(("AGENDA", "TODAY")))
    rid = str(uuid4())
    assert usage(world.post(BODY, rid=rid)) == ["SETTLED"]
    assert_nothing(world.post(BODY, rid=rid), "UNKNOWN")
    assert usage(world.post(BODY_V1, rid=rid)) == ["UNKNOWN"]
    assert len(world.provider.requests) == 1


@pytest.mark.parametrize("failure", [400, 429, 500, httpx.ReadTimeout(PRIVATE), RuntimeError(PROVIDER_KEY)], ids=ascii)
def test_a_failed_call_is_not_repeated_and_leaves_no_trace(world, failure, caplog, capfd):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    if isinstance(failure, Exception):
        world.provider.fault = failure
    else:
        world.provider.answer = lambda: httpx.Response(failure, json=result(plan(("AGENDA", "TODAY"))))
    response = world.post(BODY)
    assert_nothing(response, "UNKNOWN")
    assert len(world.provider.requests) == len(world.claims()) == 1 and world.unused() == []
    logs = caplog.text + "".join(capfd.readouterr())
    assert not [part for part in (PRIVATE, PROVIDER_KEY, KEY, "AGENDA", "일정") if part in logs + response.text]


def test_a_denied_claim_reaches_no_model(world):  # noqa: F811
    world.peer.answer = lambda body: http_reply(status=409)
    assert_nothing(world.post(BODY), "UNKNOWN")
    assert world.provider.requests == []


@pytest.mark.parametrize("settings,headers", [
    ({"FITCORE_AI_PAID_ENABLED": "false"}, {}), ({"OPENAI_API_KEY": ""}, {}), ({}, {"X_Fitcore_Max_Output": "15"}),
    ({}, {"X_Fitcore_Max_Input": "4096"})], ids=str)
def test_without_a_possible_call_the_answer_is_empty_and_unused(world, monkeypatch, settings, headers):  # noqa: F811
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    assert_nothing(world.post(BODY, **headers), "UNUSED")
    assert world.claims() == [] and world.provider.requests == []


# The guard

def request_for(cap=128):
    return coach_plan_v2.build_request(MODEL, coach_plan_v2.parse_request(BODY), cap)


def with_content(change):
    def apply(payload):
        question = json.loads(payload["input"][0]["content"])
        change(question)
        payload["input"][0]["content"] = json.dumps(question, ensure_ascii=False)
    return apply


@pytest.mark.parametrize("change", [
    pytest.param(lambda p: p.update(service_tier="priority"), id="service-tier"),
    pytest.param(lambda p: p.update(store=True), id="stored"),
    pytest.param(lambda p: p.update(instructions=PRIVATE), id="other-instructions"),
    pytest.param(with_content(lambda q: q["terms"].append(PRIVATE)), id="other-word"),
    pytest.param(with_content(lambda q: q.update(question=PRIVATE)), id="other-field"),
    pytest.param(with_content(lambda q: q.update(version=2)), id="version-in-content"),
    pytest.param(with_content(lambda q: q.update(period="DEFAULT")), id="answer-only-period"),
    pytest.param(lambda p: p["input"][0].update(content=p["input"][0]["content"] + " "), id="padded-content"),
    pytest.param(lambda p: p["input"][0].update(content="{" + PRIVATE), id="not-json"),
    pytest.param(lambda p: p["input"].append(dict(p["input"][0])), id="second-message"),
    pytest.param(lambda p: p["tools"].append({"type": "web_search"}), id="hosted-tool"),
    pytest.param(lambda p: p["tools"][0].update(strict=False), id="not-strict"),
    pytest.param(lambda p: p["tools"][0]["parameters"]["properties"].update(sql={"type": "string"}), id="parameter"),
    pytest.param(lambda p: p["tools"][0]["parameters"]["properties"]["calls"].update(maxItems=4), id="four-calls"),
    pytest.param(lambda p: p.update(tool_choice="auto"), id="not-forced"),
    pytest.param(lambda p: p.update(parallel_tool_calls=True), id="parallel"),
    pytest.param(lambda p: p.update(max_output_tokens=129), id="output-129"),
    pytest.param(lambda p: p.pop("max_output_tokens"), id="no-output-cap"),
])
def test_a_request_that_is_not_the_closed_one_is_never_claimed(peer, change):  # noqa: F811
    payload = copy.deepcopy(request_for())
    change(payload)
    assert coach_plan.is_closed_request(payload) is False
    with pytest.raises(PermissionError):
        hold().begin(payload, "coach")
    with pytest.raises(PermissionError):
        hold("nlp").begin(request_for(), "coach")
    assert peer.dials == []
    hold().begin(request_for(), "coach")
    assert len(peer.dials) == 1


# The word list

def test_the_list_has_one_word_per_line_whatever_the_editor_wrote(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_bytes("\ufeff일정\r\n다음주\r\n\r\n는".encode())
    assert coach_plan_v2.load_terms(path) == {"일정", "다음주", "는"}


@pytest.mark.parametrize("content", [None, b"", "일정".encode("utf-16"), "일정".encode("cp949")], ids=ascii)
def test_an_unusable_list_is_empty(tmp_path, content):
    path = tmp_path / "terms.txt"
    if content is not None:
        path.write_bytes(content)
    assert coach_plan_v2.load_terms(path) == frozenset()


def test_without_words_only_version_1_is_offered(readiness, monkeypatch):  # noqa: F811
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset())
    version, response = readiness()
    assert version == ["1"] and "x-fitcore-coach-plan-v2" not in response.headers


def test_without_words_only_version_1_is_served(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset())
    assert world.post(BODY).status_code == 422 and world.claims() == [] and world.provider.requests == []
    assert usage(world.post(BODY_V1)) == ["SETTLED"]


@pytest.mark.skipif(not coach_plan_v2.TERMS_FILE.exists(), reason="engines/coach_terms.txt is delivered separately")
def test_the_delivered_list_is_clean_and_its_largest_question_fits(world, monkeypatch):  # noqa: F811
    lines = coach_plan_v2.TERMS_FILE.read_text(encoding="utf-8").removesuffix("\n").split("\n")
    assert lines and len(set(lines)) == len(lines)
    assert not [line for line in lines if line.split() != [line] or unicodedata.normalize("NFC", line) != line]
    monkeypatch.setattr(coach_plan_v2, "TERMS", coach_plan_v2.load_terms(coach_plan_v2.TERMS_FILE))
    assert coach_plan_v2.TERMS == set(lines)
    longest = max(lines, key=lambda line: len(line.encode()))
    largest = {"version": 2, "terms": [longest] * 80, "selected": False, "topic": "CALORIE_DEFICIT",
               "period": "LAST_3_MONTHS"}
    answers(world, plan(("AGENDA", "TODAY")))
    assert usage(world.post(content=json.dumps(largest), X_Fitcore_Max_Input="16384")) == ["SETTLED"]


# Capability

@pytest.mark.parametrize("negotiated", [False, True])
def test_readiness_adds_one_header_and_changes_nothing_else(world, readiness, monkeypatch, negotiated):  # noqa: F811
    def ask():
        headers = {"X-Fitcore-Internal-Token": KEY, **({"X-Fitcore-Coach-Plan": "1"} if negotiated else {})}
        return world.client.get("/internal/ai/paid-readiness", headers=headers)

    response = ask()
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset())
    before = ask()
    assert response.content == before.content and ("coachPlanVersion" in response.json()) is negotiated
    assert response.headers.get_list("x-fitcore-coach-plan") == ["1"]
    assert response.headers.get_list("x-fitcore-coach-plan-v2") == ["1"]
    # Version 3 needs the same word list and is told by a header of its own (test_coach_plan_v3).
    assert {*response.headers} - {*before.headers} == {"x-fitcore-coach-plan-v2", "x-fitcore-coach-plan-v3"}


@pytest.mark.parametrize("name,value", [
    ("FITCORE_AI_PAID_ENABLED", "false"), ("OPENAI_API_KEY", " "), ("FITCORE_AI_CLAIM_URL", ""), ("APP_ENV", "local"),
    ("OPENAI_NLP_MODEL", "gpt-5.4")])
def test_version_2_is_offered_only_when_version_1_is(readiness, monkeypatch, name, value):  # noqa: F811
    monkeypatch.setenv(name, value)
    version, response = readiness()
    assert response.status_code == 200 and version == [] and "x-fitcore-coach-plan-v2" not in response.headers


def test_the_capability_needs_the_token(readiness):  # noqa: F811
    _, response = readiness("y" * 32)
    assert response.status_code == 403 and "x-fitcore-coach-plan-v2" not in response.headers
