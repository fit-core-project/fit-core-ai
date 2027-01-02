"""POST /api/ai/coach-plan version 3: listed words and earlier questions in, dated calls and a template out, one call.

Synthetic and offline, on the same real app and simulated peers as the version 1 tests, with the delivered word list.
What the model would choose for a real question is not tested here: these tests fix the sentence it reads and which of
its answers are accepted.
"""
import copy
import json
import logging
import re
from uuid import uuid4

import httpx
import pytest

from tests.test_coach_plan import (  # noqa: F401  (fixtures)
    BODY as BODY_V1, KEY, MODEL, PRIVATE, PROVIDER_KEY, USAGE, call, coach_plan, hold, http_reply, peer, readiness,
    result, text, usage, world)
from tests.test_coach_plan_v2 import BODY as BODY_V2, NAMES, PERIODS, plan as plan_v2, tool_calls
from engines import coach_plan_v2, coach_plan_v3

TEMPLATES = ["DIRECT", "SUMMARY", "COMPARE", "STEPS", "CLARIFY"]
BODY = {"version": 3, "terms": ["다음주", "월요일", "일정", "은"], "selected": True, "topic": "UNKNOWN", "period": "TODAY",
        "history": []}
NOTHING = {"version": 3, "toolCalls": [], "template": "CLARIFY"}
WORDS = sorted(coach_plan_v2.TERMS)


def past(topic, period):
    return {"topic": topic, "period": period}


def plan(template, *calls):
    return call("plan", json.dumps({"calls": [{"name": name, "period": period} for name, period in calls],
                                    "template": template}))


ONE = plan("DIRECT", ("AGENDA", "NEXT_WEEK_MON"))


def test_planner_distinguishes_period_totals_from_the_current_pt_ledger():
    payload = coach_plan_v3.build_request(MODEL, coach_plan_v3.parse_request({
        **BODY, "terms": ["이번달", "피티", "출석", "횟수"],
    }), 128)
    rules = payload["instructions"]
    assert "기간 내 완료" in rules and "누적 완료" in rules
    assert "등록 총량" in rules and "PT_BALANCE" in rules
    assert "두 도구" in rules
    assert payload["store"] is False


def answers(world, *output, **changes):  # noqa: F811
    world.provider.answer = lambda: httpx.Response(200, json=result(*output, **changes))


def message(terms, selected=True, topic="UNKNOWN", period="TODAY", history=()):
    terms = terms.split() if isinstance(terms, str) else terms
    return coach_plan_v3.render(coach_plan_v3.parse_request({
        "version": 3, "terms": terms, "selected": selected, "topic": topic, "period": period,
        "history": [past(*entry) for entry in history]}))


def said(terms, **changes):
    """The sentence alone, without the earlier questions and the phrase on the selection."""
    return message(terms, **changes).split("\n")[-1].partition(", ")[2]


def test_review_carries_only_closed_task_references():
    rendered = message(["다음주", "예약", "재조회", "추가_AGENDA_NEXT_WEEK"])
    assert "AGENDA / NEXT_WEEK" in rendered
    assert "추가_" not in rendered
    for code in ("추가_AGENDA_2027", "추가_AGENDA_SELECT", "추가_UNKNOWN_TODAY", "추가_GUIDE_DEFAULT"):
        with pytest.raises(ValueError):
            message(["예약", "재조회", code])


def test_review_does_not_expand_the_tool_limit_or_admit_unframed_references():
    code = "추가_PROTEIN_GOAL_TODAY"
    for words in (["단백질", code], ["단백질", "재조회"], ["재조회", code],
                  ["단백질", "재조회", code, code], ["단백질", "재조회", code, "오늘"]):
        with pytest.raises(ValueError):
            message(words)


def assert_nothing(response, receipt):
    assert response.status_code == 200 and response.json() == NOTHING and usage(response) == [receipt]
    assert ("x-fitcore-input-tokens" in response.headers) is (receipt == "SETTLED")


# The one call

def test_one_claimed_call_returns_the_plan_and_its_template(world):  # noqa: F811
    answers(world, ONE)
    rid = str(uuid4())
    response = world.post({**BODY, "history": [past("ATTENDANCE", "LAST_MONTH")]}, rid=rid)
    assert response.status_code == 200
    assert response.json() == {"version": 3, "template": "DIRECT",
                               "toolCalls": [{"name": "AGENDA", "arguments": {"period": "NEXT_WEEK_MON"}}]}
    receipt = {name: response.headers.get_list(name) for name in response.headers if name.startswith("x-fitcore-")}
    assert receipt == {"x-fitcore-reservation-id": [rid], "x-fitcore-usage": ["SETTLED"],
                       "x-fitcore-input-tokens": ["211"], "x-fitcore-output-tokens": ["17"]}

    assert world.claims() == [[rid, "WORKOUT", MODEL, "32768", "1536"]] and world.unused() == []
    [request] = world.provider.requests
    assert (request.method, str(request.url)) == ("POST", "https://api.openai.com/v1/responses")
    sent = json.loads(request.content)
    assert sent.pop("instructions") == coach_plan_v3._INSTRUCTIONS
    [tool] = sent.pop("tools")
    assert sent == {"model": MODEL, "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": 128,
                    "tool_choice": "required", "parallel_tool_calls": False, "input": [{"role": "user", "content": (
                        "직전 질문: 지난달 PT 출석 (ATTENDANCE, LAST_MONTH)\n"
                        "이번 질문: 선택한 회원 기준으로, 다음 주 월요일 일정은")}]}
    assert (tool["type"], tool["name"], tool["strict"]) == ("function", "plan", True)
    assert tool["parameters"] == {
        "type": "object", "additionalProperties": False, "required": ["calls", "template"], "properties": {
            "template": {"type": "string", "enum": TEMPLATES}, "calls": {
                "type": "array", "minItems": 1, "maxItems": 3, "items": {
                    "type": "object", "additionalProperties": False, "required": ["name", "period"], "properties": {
                        "name": {"type": "string", "enum": NAMES}, "period": {"type": "string", "enum": PERIODS}}}}}}
    wire = f"{request.headers.raw}{request.content}"
    assert KEY not in wire and rid not in wire and "fitcore" not in wire.lower()


def test_the_three_versions_are_served_side_by_side(world):  # noqa: F811
    assert world.post(BODY_V1).json() == {"version": 1, "toolCalls": [{"name": "BENCH_TREND", "arguments": {}}]}
    answers(world, ONE)
    assert world.post(BODY).json()["template"] == "DIRECT"
    assert world.post(BODY_V2).json() == {"version": 2, "toolCalls": []}  # Version 2 knows no template.
    assert world.post(BODY_V1).json() == {"version": 1, "toolCalls": []}
    answers(world, plan_v2(("AGENDA", "TODAY")))
    assert world.post(BODY_V2).json() == {"version": 2, "toolCalls": tool_calls(("AGENDA", "TODAY"))}
    assert world.post(BODY).json() == NOTHING  # Version 3 needs one.


def test_the_instructions_explain_every_choice():
    told = coach_plan_v3._INSTRUCTIONS
    assert not [name for name in [*NAMES, *TEMPLATES] if f"- {name}: " not in told]
    assert not [period for period in PERIODS[:8] if period not in told]
    assert "selected" not in told and "terms" not in told  # Fields of version 2 that this message does not show.


# The sentence

@pytest.mark.parametrize("terms,sentence", [
    # Time stays with what it qualifies, in the order in which it was said.
    ("다음주 월요일 일정 은", "다음 주 월요일 일정은"),
    ("지난달 출석 이랑 이번달 운동 알려줘", "지난달 출석이랑 이번 달 운동 알려줘"),
    ("이번달 운동 이랑 지난달 출석 알려줘", "이번 달 운동이랑 지난달 출석 알려줘"),
    ("최근 삼개월 동안 벤치 추이", "최근 3개월 동안 벤치 추이"),
    ("한달 째 운동 안 하다 회원", "한 달째 운동 안 하는 회원"),
    ("월요일 부터 수요일 까지 만 피티", "월요일부터 수요일까지만 PT"),
    # Negation and exclusion
    ("예약 없다 회원 누구", "예약 없는 회원 누구"), ("예약 있다 회원 누구", "예약 있는 회원 누구"),
    ("벤치 안 늘다", "벤치 안 늘어"), ("벤치 안늘다", "벤치 안 늘어"), ("벤치 늘다", "벤치 늘어"),
    ("단백질 못 채우다 날짜", "단백질 못 채우는 날짜"), ("출석 말고 일정 만", "출석 말고 일정만"),
    ("월요일 제외 일정", "월요일 제외 일정"), ("예약 없다 인지 확인", "예약 없는지 확인"), ("정체기 인지", "정체기인지"),
    # Comparison. "보다" is "than" after a time or a standard, and stays open where it may mean "to look".
    ("지난달 보다 출석 늘다", "지난달보다 출석 늘어"), ("지난달 보다 는 더 적다", "지난달보다는 더 적어"),
    ("이번주 랑 다음주 일정 비교", "이번 주랑 다음 주 일정 비교"), ("목표 보다 단백질 덜 먹다", "목표보다 단백질 덜 먹어"),
    ("일정 보다 출석 알려줘", "일정 보다 출석 알려줘"), ("일정 보다", "일정 봐"), ("일정 보다 방법", "일정 보는 방법"),
    # The particle fits the word, whichever form was sent.
    ("회원 는", "회원은"), ("추이 이", "추이가"), ("목표 을", "목표를"), ("출석 로", "출석으로"), ("요일 으로", "요일로"),
    ("수업 랑", "수업이랑"), ("이번달 에 는", "이번 달에는"), ("회원 별 로", "회원별로"), ("앱 에서 도", "앱에서도"),
    # Nothing is invented for a word that has nothing to attach to.
    ("이 회원", "이 회원"), ("은 일정", "은 일정"), ("인지", "인지"), ("회원 회원", "회원 회원"),
    ("회원 에 이 수업", "회원에 이 수업"), ("삭제", "삭제"),
])
def test_the_words_are_put_back_into_a_korean_sentence(terms, sentence):
    assert said(terms) == sentence


def test_no_word_is_lost_added_or_moved():
    """Every listed word, alone and between two others, is told once and in its place."""
    for term in WORDS:
        alone = said([term])
        assert alone and said(["운동", term, "운동"]).startswith("운동"), term
        between = said(["출석", term, "일정"])
        inner = between.removeprefix("출석").removesuffix("일정").strip()
        forms = {alone, term, *coach_plan_v3._VERBS.get(term, ()), *coach_plan_v3._PARTICLES.get(term, ())}
        assert between.startswith("출석") and between.endswith(" 일정") and inner in forms, term


def test_every_table_entry_is_a_listed_word():
    tables = [coach_plan_v3._SPELLING, coach_plan_v3._VERBS, coach_plan_v3._PARTICLES, coach_plan_v3._TIMES,
              coach_plan_v3._COMPARED, coach_plan_v3._DESCRIBED, coach_plan_v3._ONE_MEMBER, coach_plan_v3._WHO,
              {word for pair in coach_plan_v3._WHICH_MEMBERS for word in pair}]
    assert not set().union(*tables) - coach_plan_v2.TERMS
    # A new verb in the list needs its forms here. "나다" has none that is not misleading.
    assert {word for word in WORDS if word.endswith("다")} - coach_plan_v3._VERBS.keys() == {"나다"}
    assert coach_plan_v3._TOPIC_WORDS.keys() == {*NAMES} - {"UNKNOWN"}
    assert coach_plan_v3._PERIOD_WORDS.keys() == {*PERIODS} - {"DEFAULT"}


@pytest.mark.parametrize("terms,selected,scope", [
    ("출석 어때", True, "선택한 회원 기준으로"), ("출석 어때", False, "선택한 회원 없이"),
    ("이회원 출석", True, "선택한 회원 기준으로"), ("이회원 출석", False, "선택한 회원 없이"),
    ("누가 결석", True, "선택한 회원과 관계없이"), ("전체 회원 정체", True, "선택한 회원과 관계없이"),
    ("회원 목록", True, "선택한 회원과 관계없이"), ("누가 결석", False, "선택한 회원 없이"),
    ("전체 운동 기록", True, "선택한 회원 기준으로"), ("수업 목록", True, "선택한 회원 기준으로"),
    ("이회원 다른 회원 비교", True, "선택한 회원 기준으로"),
])
def test_the_selection_scopes_the_question(terms, selected, scope):
    assert message(terms, selected=selected).startswith(f"이번 질문: {scope}, ")


# The earlier questions

def test_history_is_told_oldest_first_and_the_context_is_the_latest():
    history = [("ATTENDANCE", "LAST_MONTH"), ("BENCH_TREND", "LAST_3_MONTHS"), ("AGENDA", "THIS_WEEK_FRI")]
    assert message("그럼 다음주 는", topic="AGENDA", period="NEXT_WEEK", history=history).split("\n") == [
        "이전 질문: 지난달 PT 출석 (ATTENDANCE, LAST_MONTH)",
        "이전 질문: 최근 3개월 벤치프레스 변화 (BENCH_TREND, LAST_3_MONTHS)",
        "이전 질문: 이번 주 금요일 PT 일정 (AGENDA, THIS_WEEK_FRI)",
        "직전 질문: 다음 주 PT 일정 (AGENDA, NEXT_WEEK)",
        "이번 질문: 선택한 회원 기준으로, 그럼 다음 주는"]


def test_the_context_is_not_told_twice_and_falls_back_to_the_history():
    history = [("ATTENDANCE", "LAST_MONTH"), ("AGENDA", "THIS_WEEK")]
    once = message("다시", topic="AGENDA", period="THIS_WEEK", history=history)
    assert once.count("AGENDA") == 1 and "직전 질문: 이번 주 PT 일정" in once
    assert message("다시", history=history) == once  # No context: the last of the history is the latest question.
    swapped = message("다시", history=history[::-1])
    assert "직전 질문: 지난달 PT 출석" in swapped and swapped != once
    assert message("다시") == message("다시", history=[("UNKNOWN", "TODAY")]) == "이번 질문: 선택한 회원 기준으로, 다시"


def test_a_pronoun_for_the_time_is_resolved_only_when_the_time_is_known():
    assert said("그때 는 출석 어때", topic="AGENDA", period="LAST_MONTH") == "지난달 그때는 출석 어때"
    assert said("그때 출석", history=[("AGENDA", "NEXT_WEEK_TUE")]) == "다음 주 화요일 그때 출석"
    assert said("그때 출석", topic="AGENDA", period="TODAY") == "그때 출석"  # TODAY may mean that none was named.
    assert said("그때 말고 이번달 출석", topic="AGENDA", period="LAST_MONTH") == "그때 말고 이번 달 출석"
    assert said("그때 출석") == "그때 출석"


def test_every_earlier_question_is_told_with_its_exact_names(world):  # noqa: F811
    answers(world, ONE)
    for topic, period in [*((name, "TODAY") for name in NAMES[:1] + NAMES[2:]),
                          *(("AGENDA", period) for period in PERIODS[1:])]:
        assert usage(world.post({**BODY, "history": [past(topic, period)]})) == ["SETTLED"]
        content = json.loads(world.provider.requests[-1].content)["input"][0]["content"]
        assert content.startswith("직전 질문: ") and f"({topic}, {period})\n" in content


# The body

def changed(**changes):
    return json.dumps({**BODY, **changes}, ensure_ascii=False)


TODAY = past("AGENDA", "TODAY")
INVALID = {
    **{f"without-{key}": json.dumps({name: BODY[name] for name in BODY if name != key}) for key in BODY},
    "question": changed(question=PRIVATE), "member": changed(memberId=1), "private-key": changed(**{PRIVATE: 1}),
    "version-2-body": json.dumps({**BODY_V2, "version": 3}), "version-2-with-history": changed(version=2),
    "duplicate-key": changed()[:-1] + ', "history": []}', "trailing": changed() + "{}",
    **{f"version-{value!r}": changed(version=value) for value in (1, 4, 3.0, True, "3", None, [3])},
    "terms-none": changed(terms=[]), "terms-81": changed(terms=["일정"] * 81), "terms-text": changed(terms="일정"),
    "term-private": changed(terms=["일정", PRIVATE]), "term-number": changed(terms=["80"]),
    "term-joined": changed(terms=["다음주 일정"]), "term-rendered": changed(terms=["다음 주"]),
    "term-list": changed(terms=[["일정"]]),
    **{f"selected-{value!r}": changed(selected=value) for value in (1, "true", None)},
    **{f"topic-{value!r}": changed(topic=value) for value in ("", "agenda", None, ["AGENDA"])},
    **{f"period-{value!r}": changed(period=value) for value in ("DEFAULT", "LAST_WEEK", "2026-12-29", None)},
    "history-null": changed(history=None), "history-object": changed(history=TODAY),
    "history-text": changed(history=""),
    "history-4": changed(history=[TODAY] * 4), "history-of-null": changed(history=[None]),
    "history-of-names": changed(history=["AGENDA"]), "history-of-lists": changed(history=[["AGENDA", "TODAY"]]),
    "past-empty": changed(history=[{}]), "past-without-period": changed(history=[{"topic": "AGENDA"}]),
    "past-answer": changed(history=[{**TODAY, "answer": PRIVATE}]), "past-default": changed(
        history=[past("AGENDA", "DEFAULT")]), "past-topic": changed(history=[past(PRIVATE, "TODAY")]),
    "past-topic-list": changed(history=[past(["AGENDA"], "TODAY")]), "past-period": changed(
        history=[TODAY, past("AGENDA", "LAST_WEEK")]), "past-period-null": changed(history=[past("AGENDA", None)]),
    "past-duplicate": changed(history=[TODAY]).replace('"topic": "AGENDA"', '"topic": "AGENDA", "topic": "AGENDA"'),
}


@pytest.mark.parametrize("content", INVALID.values(), ids=map(ascii, INVALID))
def test_any_other_body_is_refused_before_the_claim_and_not_repeated(world, content, caplog, capfd):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    response = world.post(content=content)
    assert response.status_code == 422 and response.json() == {"detail": "Invalid coach plan request"}
    assert world.claims() == [] and world.provider.requests == []
    seen = f"{response.headers}{caplog.text}{capfd.readouterr()}"
    assert not [part for part in (PRIVATE, "010-1234", KEY, PROVIDER_KEY) if part in seen]


def test_the_largest_question_fits_the_body_and_the_reservation_of_version_2(world):  # noqa: F811
    answers(world, ONE)
    longest = max(WORDS, key=lambda word: len(said([word]).encode()))
    largest = {**BODY, "terms": [longest] * 80, "topic": "CALORIE_DEFICIT", "period": "LAST_3_MONTHS",
               "history": [past("CALORIE_DEFICIT", "THIS_WEEK_WED")] * 3}
    escaped = json.dumps(largest)
    assert 2048 < len(escaped) < 8192
    assert usage(world.post(content=escaped.ljust(8192), X_Fitcore_Max_Input="16384")) == ["SETTLED"]
    assert world.post(content=escaped.ljust(8193)).status_code == 413
    assert world.post(content=changed(topic="?").ljust(3000)).status_code == 422
    assert len(world.claims()) == len(world.provider.requests) == 1


def test_only_listed_words_reach_the_provider(world):  # noqa: F811
    """Whatever the words are, the message has nothing but their forms, fixed phrases and three fixed figures."""
    answers(world, ONE)
    fixed = {*"직전 이전 이번 질문: 선택한 회원 기준으로, 관계없이, 없이, 회원과".split()}
    forms = {*WORDS, *coach_plan_v3._SPELLING.values(), *sum(coach_plan_v3._VERBS.values(), ())}
    parts = sorted({part for form in forms for part in form.split()} | {"지"}, key=len, reverse=True)
    listed = re.compile("(?:" + "|".join(map(re.escape, parts)) + ")+")
    for start in range(0, len(WORDS), 80):
        assert usage(world.post({**BODY, "terms": WORDS[start:start + 80]})) == ["SETTLED"]
        content = json.loads(world.provider.requests[-1].content)["input"][0]["content"]
        assert not [word for word in content.split() if word not in fixed and not listed.fullmatch(word)]
        assert {*re.findall("[0-9]+", content)} <= {"2", "3", "14"}  # 2주, 3개월, 14일


# What the model may answer

@pytest.mark.parametrize("template,calls", [
    ("DIRECT", [("AGENDA", "NEXT_WEEK_MON")]), ("SUMMARY", [("ATTENDANCE", "THIS_MONTH")]),
    ("STEPS", [("GUIDE", "DEFAULT")]), ("DIRECT", [("GUIDE", "DEFAULT")]), ("CLARIFY", [("UNKNOWN", "DEFAULT")]),
    ("COMPARE", [("ATTENDANCE", "THIS_MONTH"), ("ATTENDANCE", "LAST_MONTH")]),
    ("COMPARE", [("BENCH_TREND", "LAST_MONTH"), ("BODY_TREND", "LAST_MONTH")]),
    ("SUMMARY", [("PROTEIN_GOAL", "TODAY"), ("AGENDA", "TODAY")]),
    ("SUMMARY", [("LOW_ATTENDANCE", "LAST_MONTH"), ("BODY_TREND", "LAST_14_DAYS"), ("GUIDE", "DEFAULT")]),
], ids=str)
def test_a_plan_keeps_its_order_and_its_template(world, template, calls):  # noqa: F811
    answers(world, text("설명"), plan(template, *calls))
    response = world.post(BODY)
    assert response.json() == {"version": 3, "toolCalls": tool_calls(*calls), "template": template}
    assert usage(response) == ["SETTLED"] and len(world.provider.requests) == 1


def raw_plan(arguments):
    return call("plan", arguments if isinstance(arguments, str) else json.dumps(arguments))


NOW = {"name": "AGENDA", "period": "TODAY"}


@pytest.mark.parametrize("output", [
    [], [text(json.dumps({"calls": [NOW], "template": "DIRECT"}))], [ONE, ONE], [{**ONE, "status": "incomplete"}],
    [call("AGENDA", '{"period": "TODAY"}')], [call("answer", ONE["arguments"])], [raw_plan("")], [raw_plan([NOW])],
    [raw_plan({"calls": [NOW]})], [raw_plan({"template": "DIRECT"})], [raw_plan({"calls": [], "template": "CLARIFY"})],
    [raw_plan({"calls": [NOW], "template": "DIRECT", "answer": PRIVATE})],
    [raw_plan({"calls": [{**NOW, "value": 80}], "template": "DIRECT"})],
    [raw_plan('{"calls": [%s], "template": "STEPS", "template": "DIRECT"}' % json.dumps(NOW))],
    *([raw_plan({"calls": [NOW], "template": value})] for value in (PRIVATE, "direct", "", None, ["DIRECT"], 1)),
    [plan("DIRECT", ("DELETE_MEMBER", "TODAY"))], [plan("DIRECT", ("AGENDA", "LAST_WEEK"))],
    [plan("SUMMARY", ("AGENDA", "TODAY"), ("AGENDA", "TODAY"))],
    [plan("SUMMARY", *(("AGENDA", period) for period in PERIODS[:4]))],
    [plan("CLARIFY", ("UNKNOWN", "DEFAULT"), ("AGENDA", "TODAY"))],
    # A template that its calls cannot fill
    [plan("CLARIFY", ("AGENDA", "TODAY"))], [plan("DIRECT", ("UNKNOWN", "DEFAULT"))],
    [plan("COMPARE", ("ATTENDANCE", "THIS_MONTH"))], [plan("COMPARE", ("GUIDE", "DEFAULT"), ("AGENDA", "TODAY"))],
    [plan("STEPS", ("AGENDA", "TODAY"))],
], ids=lambda output: ascii(output)[:90])
def test_a_plan_that_breaks_the_contract_asks_again_and_is_not_repaired(world, output):  # noqa: F811
    answers(world, *output)
    response = world.post(BODY)
    assert_nothing(response, "SETTLED")
    assert len(world.provider.requests) == 1 and PRIVATE not in response.text


@pytest.mark.parametrize("changes,receipt", [
    ({"status": "incomplete"}, "SETTLED"), ({"usage": None}, "UNKNOWN"), ({"model": "gpt-5.4"}, "UNKNOWN"),
    ({"usage": {**USAGE, "total_tokens": 1}}, "UNKNOWN")], ids=str)
def test_a_plan_needs_a_complete_answer_and_a_usable_receipt(world, changes, receipt):  # noqa: F811
    answers(world, ONE, **changes)
    assert_nothing(world.post(BODY), receipt)


# Money

@pytest.mark.parametrize("reserved,asked", [("16", 16), ("64", 64), ("129", 128), ("8192", 128)])
def test_the_output_cap_is_the_one_of_version_1(world, reserved, asked):  # noqa: F811
    answers(world, ONE, usage={"input_tokens": 211, "output_tokens": 16, "total_tokens": 227})
    assert usage(world.post(BODY, X_Fitcore_Max_Output=reserved)) == ["SETTLED"]
    assert json.loads(world.provider.requests[0].content)["max_output_tokens"] == asked


def test_a_reservation_is_spent_once_across_versions(world):  # noqa: F811
    answers(world, ONE)
    rid = str(uuid4())
    assert usage(world.post(BODY, rid=rid)) == ["SETTLED"]
    assert_nothing(world.post(BODY, rid=rid), "UNKNOWN")
    assert usage(world.post(BODY_V2, rid=rid)) == usage(world.post(BODY_V1, rid=rid)) == ["UNKNOWN"]
    assert len(world.provider.requests) == 1


@pytest.mark.parametrize("failure", [400, 429, 500, httpx.ReadTimeout(PRIVATE), RuntimeError(PROVIDER_KEY)], ids=ascii)
def test_a_failed_call_is_not_repeated_and_leaves_no_trace(world, failure, caplog, capfd):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    if isinstance(failure, Exception):
        world.provider.fault = failure
    else:
        world.provider.answer = lambda: httpx.Response(failure, json=result(ONE))
    response = world.post(BODY)
    assert_nothing(response, "UNKNOWN")
    assert len(world.provider.requests) == len(world.claims()) == 1 and world.unused() == []
    logs = caplog.text + "".join(capfd.readouterr())
    assert not [part for part in (PRIVATE, PROVIDER_KEY, KEY, "AGENDA", "일정") if part in logs + response.text]


def test_a_successful_plan_is_not_logged(world, caplog, capfd):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    answers(world, ONE)
    assert usage(world.post({**BODY, "history": [TODAY]})) == ["SETTLED"]
    logs = caplog.text + "".join(capfd.readouterr())
    assert not [part for part in (PROVIDER_KEY, KEY, "AGENDA", "일정", "질문") if part in logs]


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


@pytest.mark.parametrize("header,value", [
    ("Internal_Token", None), ("Internal_Token", "y" * 32), ("Reservation_Id", "bogus"), ("Model", "gpt-5.4")])
def test_version_3_needs_the_same_token_and_reservation(world, header, value):  # noqa: F811
    assert world.post(BODY, **{"X_Fitcore_" + header: value}).status_code == 403
    assert world.peer.dials == [] and world.provider.requests == []


# The guard

def request_for(**changes):
    return coach_plan_v3.build_request(MODEL, coach_plan_v3.parse_request({**BODY, "history": [TODAY], **changes}), 128)


def with_message(change):
    """A message whose text and fields are both changed as given."""
    def apply(payload):
        old = payload["input"][0]["content"]
        question = copy.deepcopy(old.question)
        new = coach_plan_v3.Message(change(question) or old)
        new.question = question
        payload["input"][0]["content"] = new
    return apply


@pytest.mark.parametrize("change", [
    pytest.param(lambda p: p.update(service_tier="priority"), id="service-tier"),
    pytest.param(lambda p: p.update(store=True), id="stored"),
    pytest.param(lambda p: p.update(metadata={"member": "1"}), id="metadata"),
    pytest.param(lambda p: p.update(instructions=coach_plan_v2._INSTRUCTIONS), id="version-2-instructions"),
    pytest.param(lambda p: p["input"][0].update(content=str(p["input"][0]["content"])), id="plain-text"),
    pytest.param(lambda p: p["input"][0].update(content=p["input"][0]["content"] + " "), id="padded-text"),
    pytest.param(lambda p: p["input"][0].update(content=coach_plan_v3.Message(PRIVATE)), id="no-fields"),
    pytest.param(with_message(lambda q: PRIVATE), id="other-text"),
    pytest.param(with_message(lambda q: q["terms"].append("출석")), id="other-fields"),
    pytest.param(with_message(lambda q: q["terms"].append(PRIVATE) or coach_plan_v3.render(q)), id="unlisted-word"),
    pytest.param(with_message(lambda q: q.update(answer=PRIVATE) or coach_plan_v3.render(q)), id="unlisted-field"),
    pytest.param(with_message(lambda q: q["history"].extend([("AGENDA", "TODAY")] * 3) or coach_plan_v3.render(q)),
                 id="four-in-history"),
    pytest.param(lambda p: p["input"].append(dict(p["input"][0])), id="second-message"),
    pytest.param(lambda p: p["tools"].append({"type": "web_search"}), id="hosted-tool"),
    pytest.param(lambda p: p["tools"][0].update(strict=False), id="not-strict"),
    pytest.param(lambda p: p["tools"][0]["parameters"]["properties"].update(answer={"type": "string"}), id="free-text"),
    pytest.param(lambda p: p["tools"][0]["parameters"]["properties"]["template"].pop("enum"), id="open-template"),
    pytest.param(lambda p: p.update(tool_choice="auto"), id="not-forced"),
    pytest.param(lambda p: p.update(max_output_tokens=129), id="output-129"),
])
def test_a_request_that_is_not_the_closed_one_is_never_claimed(peer, change):  # noqa: F811
    payload = copy.deepcopy(request_for())
    assert coach_plan.is_closed_request(payload) is True
    change(payload)
    assert coach_plan.is_closed_request(payload) is False
    with pytest.raises(PermissionError):
        hold().begin(payload, "coach")
    with pytest.raises(PermissionError):
        hold("nlp").begin(request_for(), "coach")
    assert peer.dials == []
    hold().begin(request_for(), "coach")
    assert len(peer.dials) == 1


# Capability

@pytest.mark.parametrize("negotiated", [False, True])
def test_readiness_offers_version_3_beside_the_unchanged_others(world, readiness, negotiated):  # noqa: F811
    headers = {"X-Fitcore-Internal-Token": KEY, **({"X-Fitcore-Coach-Plan": "1"} if negotiated else {})}
    response = world.client.get("/internal/ai/paid-readiness", headers=headers)
    assert [response.headers.get_list("x-fitcore-coach-plan" + suffix) for suffix in ("", "-v2", "-v3")] == [["1"]] * 3
    assert response.json().keys() == {"paidReady", "readyFeatures", *(["coachPlanVersion"] if negotiated else [])}
    assert response.json().get("coachPlanVersion", 1) == 1


def test_without_words_version_3_is_not_offered(readiness, monkeypatch):  # noqa: F811
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset())
    version, response = readiness()
    assert version == ["1"] and "x-fitcore-coach-plan-v3" not in response.headers


def test_without_words_version_3_is_not_served(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(coach_plan_v2, "TERMS", frozenset())
    assert world.post(BODY).status_code == 422 and world.claims() == [] and world.provider.requests == []


@pytest.mark.parametrize("name,value", [
    ("FITCORE_AI_PAID_ENABLED", "false"), ("OPENAI_API_KEY", " "), ("FITCORE_AI_CLAIM_URL", ""), ("APP_ENV", "local"),
    ("OPENAI_NLP_MODEL", "gpt-5.4")])
def test_version_3_is_offered_only_when_version_1_is(readiness, monkeypatch, name, value):  # noqa: F811
    monkeypatch.setenv(name, value)
    version, response = readiness()
    assert response.status_code == 200 and version == [] and "x-fitcore-coach-plan-v3" not in response.headers


def test_the_capability_needs_the_token(readiness):  # noqa: F811
    _, response = readiness("y" * 32)
    assert response.status_code == 403 and "x-fitcore-coach-plan-v3" not in response.headers

@pytest.mark.parametrize("slot", list(coach_plan_v3._GAPS))
def test_anonymous_conditions_are_not_values(slot):
    asked = coach_plan_v3.parse_request({**BODY, "terms": ["운동", slot, "기록"]})
    rendered = coach_plan_v3.render(asked)
    assert "[" in rendered and "]" in rendered and slot not in rendered
    with pytest.raises(ValueError):
        coach_plan_v3.parse_request({**BODY, "terms": ["운동", slot + "15", "기록"]})


# The strict schema, the two placeholders of version 3, and what stays as it was

def objects(schema):
    if schema["type"] == "object":
        yield schema
        for inner in schema["properties"].values():
            yield from objects(inner)
    elif schema["type"] == "array":
        yield from objects(schema["items"])


def test_the_plan_schema_is_strict_and_closed():
    [tool] = request_for()["tools"]
    assert (tool["type"], tool["name"], tool["strict"]) == ("function", "plan", True)
    parameters = tool["parameters"]
    found = list(objects(parameters))
    assert len(found) == 2
    for schema in found:  # Strict mode: nothing unlisted, nothing optional.
        assert schema["additionalProperties"] is False and schema["required"] == list(schema["properties"])
    calls = parameters["properties"]["calls"]
    assert (calls["minItems"], calls["maxItems"]) == (1, 3)
    leaves = [*calls["items"]["properties"].values(), parameters["properties"]["template"]]
    assert [leaf["enum"] for leaf in leaves] == [NAMES, PERIODS, TEMPLATES]
    assert all(leaf.keys() == {"type", "enum"} and leaf["type"] == "string" for leaf in leaves)  # No free text or SQL.
    parameters["properties"]["sql"] = {"type": "string"}
    assert "sql" not in request_for()["tools"][0]["parameters"]["properties"]  # Made anew for each request.


@pytest.mark.parametrize("arguments", [
    None, "", [NOW], {"calls": NOW, "template": "DIRECT"}, {"calls": "AGENDA", "template": "DIRECT"},
    {"calls": (NOW,), "template": "DIRECT"}, {"calls": [NOW, None], "template": "SUMMARY"},
    {"calls": [["AGENDA", "TODAY"]], "template": "DIRECT"}, {"calls": [{"name": "AGENDA"}], "template": "DIRECT"},
    {"calls": [{**NOW, "sql": "SELECT 1"}], "template": "DIRECT"},
    {"calls": [{"name": "AGENDA", "arguments": {"period": "TODAY"}}], "template": "DIRECT"},
    {"calls": [{"name": ["AGENDA"], "period": "TODAY"}], "template": "DIRECT"},
    {"calls": [{"name": "AGENDA", "period": 1}], "template": "DIRECT"}, {"calls": [NOW] * 4, "template": "SUMMARY"},
], ids=ascii)
def test_malformed_arguments_give_no_plan(arguments):
    assert coach_plan_v3.read_plan("plan", arguments) == {}
    assert coach_plan_v3.read_plan("plan", {"calls": [NOW], "template": "DIRECT"}) == {
        "toolCalls": tool_calls(("AGENDA", "TODAY")), "template": "DIRECT"}


def test_three_calls_keep_their_order():
    calls = [("LOW_ATTENDANCE", "LAST_MONTH"), ("BODY_TREND", "LAST_14_DAYS"), ("GUIDE", "DEFAULT")]
    arguments = {"calls": [{"name": name, "period": period} for name, period in calls], "template": "SUMMARY"}
    assert coach_plan_v3.read_plan("plan", arguments) == {"toolCalls": tool_calls(*calls), "template": "SUMMARY"}
    assert coach_plan_v3.read_plan("plan", {**arguments, "calls": arguments["calls"][:1] * 2}) == {}


@pytest.mark.parametrize("slot", ["질문조건", "직전질문"])
def test_the_two_placeholders_are_known_to_version_3_only(slot):
    assert slot not in coach_plan_v2.TERMS and slot not in coach_plan_v3._GAPS
    assert coach_plan_v3.parse_request({**BODY, "terms": ["출석", slot]})["terms"] == ["출석", slot]
    with pytest.raises(ValueError):
        coach_plan_v2.parse_request({**BODY_V2, "terms": ["출석", slot]})
    with pytest.raises(ValueError):
        coach_plan_v3.parse_request({**BODY, "terms": ["출석", slot + PRIVATE]})


def test_an_unspecified_condition_is_left_out_and_a_continuation_is_told():
    assert said("이번달 질문조건 출석") == "이번 달 출석" and said("질문조건") == ""
    hidden = message("질문조건 출석 질문조건")
    assert hidden == message("출석") and "[" not in hidden  # Neither its name nor a literal in its place.
    history = [("ATTENDANCE", "LAST_MONTH"), ("AGENDA", "THIS_WEEK")]
    assert message("직전질문 다음주 는", history=history).split("\n") == [
        "이전 질문: 지난달 PT 출석 (ATTENDANCE, LAST_MONTH)", "직전 질문: 이번 주 PT 일정 (AGENDA, THIS_WEEK)",
        "이번 질문: 선택한 회원 기준으로, 직전 질문에 이어서 다음 주는"]
    told = coach_plan_v3._INSTRUCTIONS
    assert "직전 질문에 이어서" in told and "질문조건" not in told and "직전질문" not in told
    assert "직전 질문에 이어서" not in coach_plan_v2._INSTRUCTIONS


def test_placeholders_and_history_survive_the_guard():
    payload = request_for(terms=["직전질문", "질문조건", "출석"], history=[TODAY, past("ATTENDANCE", "LAST_MONTH")])
    assert coach_plan.is_closed_request(payload) is True
    sent = payload["input"][0]["content"]
    assert coach_plan_v3.rebuild_request(MODEL, sent, 128) == payload and sent.question["terms"][1] == "질문조건"
    assert "질문조건" not in json.dumps(payload, ensure_ascii=False) and "직전질문" not in sent


def test_unrelated_contracts_are_unchanged():
    assert (coach_plan_v3.VERSION, list(coach_plan_v3.TEMPLATES)) == (3, TEMPLATES)
    assert coach_plan_v3.NOTHING == {"toolCalls": [], "template": "CLARIFY"}
    assert coach_plan_v3._fits("CLARIFY", ["UNKNOWN"]) and not coach_plan_v3._fits("DIRECT", ["UNKNOWN"])
