"""Version 4 of the coach contract on its own: which request is accepted, what the model may pick, what comes back.

Offline and without the route. fixtures/coach_grounding_v4.json is the grammar agreed with the backend, unchanged.
Which heading the model prefers is not tested here, only that every one it can pick is agreed and reads well.
"""
import copy
import itertools
import json
import logging
import re
import unicodedata
from pathlib import Path

import pytest

from engines import coach_composition as v4, coach_plan_v2

GROUNDING = json.loads((Path(__file__).parent / "fixtures" / "coach_grounding_v4.json").read_text(encoding="utf-8"))
TOPICS = list(GROUNDING["nouns"])
DATA = [topic for topic in TOPICS if topic != "GUIDE"]
STYLES = ["COMPARE", "SUMMARY", "STEPS"]
MODEL = "gpt-5.4-nano"
PRIVATE = "김민지 010-1234-5678"


def slots(*pairs):
    return [{"topic": topic, "period": period} for topic, period in pairs]


BODY = {"version": 4, "style": "COMPARE", "slots": slots(("ATTENDANCE", "THIS_MONTH"), ("ATTENDANCE", "LAST_MONTH")),
        "guides": []}
THREE = {"version": 4, "style": "SUMMARY", "guides": [], "slots": slots(
    ("AGENDA", "NEXT_WEEK"), ("PT_BALANCE", "TODAY"), ("LOW_ATTENDANCE", "LAST_14_DAYS"))}
GUIDE = {"version": 4, "style": "STEPS", "slots": slots(("GUIDE", "TODAY")), "guides": ["pt-propose", "pt-change"]}


def every_question():
    """Each topic at each place in each style, alone if it is the guide."""
    for style in STYLES:
        yield v4.parse_request({**GUIDE, "style": style})
        for topic, other in zip(DATA, DATA[1:] + DATA[:1]):
            for period in ("THIS_WEEK", "LAST_MONTH"):
                yield v4.parse_request({**BODY, "style": style, "slots": slots((topic, period), (other, "TODAY"))})
            yield v4.parse_request({**BODY, "style": style, "slots": slots(
                (topic, "THIS_MONTH"), (topic, "LAST_MONTH"), (topic, "TODAY"))})


def choices(question):
    [tool] = v4.build_request(MODEL, question, 128)["tools"]
    return {key: value["enum"] for key, value in tool["parameters"]["properties"].items()}


# The agreed grammar

def test_the_phrases_are_exactly_the_agreed_ones():
    assert v4.HEADINGS == {topic: {"".join(parts) for parts in itertools.product(
        GROUNDING["prefix"], nouns, GROUNDING["suffix"])} for topic, nouns in GROUNDING["nouns"].items()}
    assert list(v4.CLOSINGS) == GROUNDING["closing"]
    assert set(v4.TOPICS) == set(TOPICS) == set(coach_plan_v2.NAMES) - {"UNKNOWN"}
    assert {slug: guide["title"] for slug, guide in v4.GUIDES.items()} == GROUNDING["guides"]


def test_no_phrase_holds_a_number_or_an_identifier():
    for phrase in [*itertools.chain(*v4.HEADINGS.values()), *v4.CLOSINGS]:
        assert re.fullmatch(r"(?:PT |[가-힣]+[ .,]?)*", phrase), phrase
        assert unicodedata.normalize("NFC", phrase) == phrase


def test_the_bundled_guides_are_public_trainer_text():
    assert len(v4.GUIDES) == 22 and not [slug for slug in v4.GUIDES if slug.startswith("me-")]
    for guide in v4.GUIDES.values():
        assert guide.keys() == {"title", "steps"} and guide["title"] and guide["steps"]
        for line in [guide["title"], *guide["steps"]]:
            assert type(line) is str and line == line.strip() == unicodedata.normalize("NFC", line) and line
            assert not re.search(r"https?:|www\.|@|/|\\|\d{3,}-|[{}<>]", line), line
    assert v4.GUIDES["pt-session-record"] == {
        "title": "끝난 PT 수업을 완료나 불참으로 기록하기",
        "steps": ["PT 캘린더 화면에서 회원을 고르고 PT 수업 관리에서 끝난 수업을 찾아요.", "수업 옆의 완료나 불참을 눌러요.",
                  "확인 창에서 완료로 기록하기나 불참으로 기록하기를 눌러요."]}


# The body

@pytest.mark.parametrize("body", [
    BODY, THREE, GUIDE, *({**BODY, "style": style} for style in STYLES),
    *({**GUIDE, "guides": [slug]} for slug in GROUNDING["guides"]),
    {**GUIDE, "guides": ["helper-ask", "member-code", "shared-records"]},
    *({**BODY, "slots": slots(("AGENDA", period), ("PLATEAU", period))} for period in coach_plan_v2.PERIODS[1:]),
], ids=lambda body: ascii(body)[14:100])
def test_a_valid_body_becomes_the_question_in_its_order(body):
    question = v4.parse_request(body)
    assert {"version": 4, **question} == body and list(question) == ["style", "slots", "guides"]


def test_key_order_does_not_matter():
    turned = {key: BODY[key] for key in reversed(BODY)}
    turned["slots"] = [dict(reversed(slot.items())) for slot in BODY["slots"]]
    first, second = (v4.build_request(MODEL, v4.parse_request(body), 128) for body in (BODY, turned))
    assert json.dumps(first) == json.dumps(second)


INVALID = {
    **{f"without-{key}": {name: BODY[name] for name in BODY if name != key} for key in BODY},
    "empty": {}, "question": {**BODY, "question": PRIVATE}, "member": {**BODY, "memberId": 1},
    "version-2-body": {"version": 2, "terms": ["일정"], "selected": True, "topic": "UNKNOWN", "period": "TODAY"},
    **{f"version-{value!r}": {**BODY, "version": value} for value in (1, 2, 3, 5, 4.0, True, "4", None)},
    **{f"style-{value!r}": {**BODY, "style": value}
       for value in ("compare", "DIRECT", "CLARIFY", "", None, ["COMPARE"])},
    **{f"slots-{value!r}": {**BODY, "slots": value}
       for value in ([], None, "AGENDA", {}, [None, None], ["AGENDA"] * 2)},
    **{f"topic-{value!r}": {**BODY, "slots": slots(("AGENDA", "TODAY"), (value, "TODAY"))}
       for value in ("UNKNOWN", "GUIDE", "agenda", PRIVATE, None, ["AGENDA"])},
    **{f"period-{value!r}": {**BODY, "slots": slots(("AGENDA", "TODAY"), ("PLATEAU", value))}
       for value in ("DEFAULT", "TOMORROW", "2026-12-29", "", None, ["TODAY"])},
    "slot-extra-key": {**BODY, "slots": [{**slot, "count": 3} for slot in BODY["slots"]]},
    "slot-without-period": {**BODY, "slots": [{"topic": "AGENDA"}, {"topic": "PLATEAU"}]},
    "one-data-slot": {**BODY, "slots": slots(("AGENDA", "TODAY"))},
    "four-slots": {**BODY, "slots": slots(*((topic, "TODAY") for topic in DATA[:4]))},
    "same-slot-twice": {**BODY, "slots": slots(("AGENDA", "TODAY"), ("AGENDA", "TODAY"))},
    "guides-with-data": {**BODY, "guides": ["pt-change"]}, "guides-null": {**BODY, "guides": None},
    "guide-first": {**GUIDE, "slots": slots(("GUIDE", "TODAY"), ("AGENDA", "TODAY"))},
    "two-guide-slots": {**GUIDE, "slots": slots(("GUIDE", "TODAY"), ("GUIDE", "THIS_WEEK"))},
    "guide-default-period": {**GUIDE, "slots": slots(("GUIDE", "DEFAULT"))},
    **{f"guides-{value!r}": {**GUIDE, "guides": value} for value in (
        [], None, "pt-change", {"pt-change": 1}, ["me-pt"], ["pt-change "], ["PT-CHANGE"], ["guide-pt-change"],
        ["pt-change", "pt-change"], [PRIVATE], [None], [["pt-change"]], list(GROUNDING["guides"])[:4])},
}


@pytest.mark.parametrize("body", INVALID.values(), ids=map(ascii, INVALID))
def test_any_other_body_is_refused_without_repeating_it(body):
    with pytest.raises(ValueError) as refused:
        v4.parse_request(body)
    assert str(refused.value) == ""


# The request to the provider

def test_the_whole_request_for_a_comparison():
    payload = v4.build_request(MODEL, v4.parse_request(BODY), 128)
    [message], [tool] = payload.pop("input"), payload.pop("tools")
    assert payload == {"model": MODEL, "store": False, "reasoning": {"effort": "none"}, "max_output_tokens": 128,
                       "instructions": v4._INSTRUCTIONS, "tool_choice": "required", "parallel_tool_calls": False}
    assert message["role"] == "user" and json.loads(message["content"]) == {"style": "COMPARE", "guides": [], "slots": [
        {"slot": 0, "topic": "ATTENDANCE", "period": "THIS_MONTH"},
        {"slot": 1, "topic": "ATTENDANCE", "period": "LAST_MONTH"}]}
    parameters = tool.pop("parameters")
    assert tool == {"type": "function", "name": "compose", "description": "항목별 제목과 마무리 문구", "strict": True}
    keys = ["slot0_ATTENDANCE", "slot1_ATTENDANCE", "closing"]
    assert parameters.pop("properties") == {key: {"type": "string", "enum": phrases} for key, phrases in zip(keys, [
        ["수업 출석", "수업 출석 요약", "수업 출석 확인", "수업 출석 살펴보기",
         "출석 현황", "출석 현황 요약", "출석 현황 확인", "출석 현황 살펴보기",
         "먼저 살펴볼 수업 출석", "함께 확인할 수업 출석", "비교할 수업 출석",
         "먼저 살펴볼 출석 현황", "함께 확인할 출석 현황", "비교할 출석 현황"],
        ["수업 출석", "수업 출석 요약", "수업 출석 확인", "수업 출석 살펴보기",
         "출석 현황", "출석 현황 요약", "출석 현황 확인", "출석 현황 살펴보기",
         "이어서 볼 수업 출석", "함께 확인할 수업 출석", "비교할 수업 출석",
         "이어서 볼 출석 현황", "함께 확인할 출석 현황", "비교할 출석 현황"],
        ["항목별로 조회 기간을 확인해 주세요.", "비교할 때는 각 기록의 기간을 함께 확인해 주세요."]])}
    assert parameters == {"type": "object", "additionalProperties": False, "required": keys}


def test_guides_are_sent_with_their_public_text():
    payload = v4.build_request(MODEL, v4.parse_request(GUIDE), 128)
    assert json.loads(payload["input"][0]["content"])["guides"] == [
        {"slug": slug, **v4.GUIDES[slug]} for slug in ("pt-propose", "pt-change")]
    assert choices(v4.parse_request(GUIDE)) == {
        "slot0_GUIDE": [noun + suffix for noun in GROUNDING["nouns"]["GUIDE"] for suffix in GROUNDING["suffix"]],
        "closing": ["자세한 절차는 연결된 안내에서 확인할 수 있어요."]}


def test_every_offered_phrase_is_agreed_and_reads_well():
    for question in every_question():
        *headings, closings = choices(question).values()
        assert len(headings) == len(question["slots"])
        for index, (slot, offered) in enumerate(zip(question["slots"], headings)):
            assert set(offered) <= v4.HEADINGS[slot["topic"]] and len(set(offered)) == len(offered) >= 8
            assert {noun for noun in GROUNDING["nouns"][slot["topic"]] if noun in offered}  # The plain noun is there.
            for heading in offered:
                assert not [word for word in ("확인", "비교", "살펴") if heading.count(word) > 1], heading
                assert not (heading.startswith("먼저") and index) and not (heading.startswith("이어서") and not index)
                assert question["style"] == "COMPARE" or not heading.startswith("비교할")
                assert question["style"] == "SUMMARY" or not heading.startswith("정리할")
        assert closings and "" not in closings and set(closings) <= set(GROUNDING["closing"])
        assert any("안내" in closing for closing in closings) is bool(question["guides"])


def test_the_schema_is_one_that_strict_mode_accepts():
    for question in every_question():
        [tool] = v4.build_request(MODEL, question, 128)["tools"]
        parameters = tool["parameters"]
        assert parameters["required"] == list(parameters["properties"]) and parameters["additionalProperties"] is False
        assert all(re.fullmatch(r"[A-Za-z0-9_]{1,64}", key) for key in parameters["properties"])


def test_the_largest_request_fits_the_reservation_of_version_2():
    def size(question):  # As ai_budget counts it, margin included.
        return len(json.dumps(v4.build_request(MODEL, question, 128), ensure_ascii=False).encode()) + 2048

    longest = sorted(v4.GUIDES, key=lambda slug: -len(json.dumps(v4.GUIDES[slug], ensure_ascii=False).encode()))[:3]
    questions = [*every_question(), v4.parse_request({**GUIDE, "guides": longest})]
    assert max(map(size, questions)) <= 16384


# The guard

def test_the_message_leads_back_to_the_same_request():
    for question in every_question():
        payload = v4.build_request(MODEL, question, 128)
        assert v4.parse_content(payload["input"][0]["content"]) == question
        assert v4.build_request(MODEL, v4.parse_content(payload["input"][0]["content"]), 128) == payload


def edited(body, change):
    sent = json.loads(v4._content(v4.parse_request(body)))
    change(sent)
    return json.dumps(sent, ensure_ascii=False)


@pytest.mark.parametrize("content", [
    "", "{", "[]", "null", "{}", PRIVATE, v4._content(v4.parse_request(BODY)) + " ",
    json.dumps(json.loads(v4._content(v4.parse_request(GUIDE)))),  # The same data, escaped.
    edited(BODY, lambda sent: sent.update(question=PRIVATE)), edited(BODY, lambda sent: sent.update(version=4)),
    edited(BODY, lambda sent: sent["slots"][0].update(count=3)), edited(BODY, lambda sent: sent["slots"].reverse()),
    edited(BODY, lambda sent: sent["slots"][0].update(slot=False)), edited(BODY, lambda sent: sent.update(slots=None)),
    edited(GUIDE, lambda sent: sent["guides"][0].update(title=PRIVATE)),
    edited(GUIDE, lambda sent: sent["guides"][0]["steps"].append(PRIVATE)),
    edited(GUIDE, lambda sent: sent["guides"][0].update(slug="pt-change")),
    edited(GUIDE, lambda sent: sent["guides"][0].pop("steps")),
    json.dumps({"terms": ["일정"], "selected": True, "topic": "UNKNOWN", "period": "TODAY"}, ensure_ascii=False),
], ids=lambda content: ascii(content)[:60])
def test_any_other_message_is_refused(content):
    with pytest.raises(ValueError):
        v4.parse_content(content)


def test_version_2_does_not_take_a_version_4_message():
    for body in (BODY, THREE, GUIDE):
        with pytest.raises(ValueError):
            coach_plan_v2.parse_content(v4._content(v4.parse_request(body)))


# What the model may answer

ANSWER = {"slot0_AGENDA": "먼저 살펴볼 수업 일정", "slot1_PT_BALANCE": "남은 수업 확인",
          "slot2_LOW_ATTENDANCE": "출석률 비교 요약", "closing": "항목별로 조회 기간을 확인해 주세요."}


def test_an_answer_becomes_numbered_blocks_and_a_closing():
    blocks = [{"slot": 0, "heading": "먼저 살펴볼 수업 일정"}, {"slot": 1, "heading": "남은 수업 확인"},
              {"slot": 2, "heading": "출석률 비교 요약"}]
    expected = {"blocks": blocks, "closing": "항목별로 조회 기간을 확인해 주세요."}
    assert v4.read_plan("compose", ANSWER) == expected
    assert v4.read_plan("compose", dict(reversed(ANSWER.items()))) == expected
    assert v4.read_plan("compose", {**ANSWER, "closing": ""}) == {**expected, "closing": ""}
    assert v4.read_plan("compose", {"slot0_GUIDE": "사용 순서", "closing": GROUNDING["closing"][2]}) == {
        "blocks": [{"slot": 0, "heading": "사용 순서"}], "closing": GROUNDING["closing"][2]}


def test_everything_the_model_can_pick_is_accepted_for_its_own_slots():
    for question in every_question():
        offered = choices(question)
        for picks in itertools.zip_longest(*offered.values()):
            arguments = {key: pick or offered[key][0] for key, pick in zip(offered, picks)}
            assert v4.read_plan("compose", arguments) == {
                "blocks": [{"slot": index, "heading": arguments[key]} for index, key in enumerate(list(offered)[:-1])],
                "closing": arguments["closing"]}


def test_every_agreed_heading_is_accepted_for_its_topic_only():
    for topic, headings in v4.HEADINGS.items():
        for heading in headings:
            for asked in TOPICS:
                second = {} if asked == "GUIDE" else {"slot1_AGENDA": "PT 예약"}
                read = v4.read_plan("compose", {f"slot0_{asked}": heading, **second, "closing": ""})
                assert bool(read) is (heading in v4.HEADINGS[asked]) and (read or asked != topic)


def without(*keys):
    return {key: value for key, value in ANSWER.items() if key not in keys}


@pytest.mark.parametrize("name,arguments", [
    ("plan", ANSWER), ("", ANSWER), ("Compose", ANSWER), (None, ANSWER),
    *(("compose", value) for value in (None, [], "", [ANSWER], {}, {"closing": ""})),
    ("compose", {"blocks": [{"slot": 0, "heading": "수업 일정"}], "closing": ""}),
    ("compose", without("closing")), ("compose", without("slot0_AGENDA")), ("compose", without("slot1_PT_BALANCE")),
    ("compose", without("slot1_PT_BALANCE", "slot2_LOW_ATTENDANCE")),
    ("compose", {**ANSWER, "slot3_PLATEAU": "정체 여부"}), ("compose", {**ANSWER, "slot1_PLATEAU": "정체 여부"}),
    ("compose", {**ANSWER, "note": PRIVATE}), ("compose", {**ANSWER, "slot0_GUIDE": "사용 순서"}),
    ("compose", {"slot0_GUIDE": "사용 순서", "slot1_AGENDA": "수업 일정", "closing": ""}),
    ("compose", {"slot0_AGENDA": "수업 일정", "slot1_UNKNOWN": "수업 일정", "closing": ""}),
    ("compose", {"slot0_AGENDA": "수업 일정", "slot1_": "수업 일정", "closing": ""}),
    *(("compose", {**ANSWER, "slot0_AGENDA": heading}) for heading in (
        "", None, 1, ["수업 일정"], "일정", "수업  일정", "수업 일정 ", "수업 일정.", "수업 일정 3건", "수업 일정 요약 확인",
        "비교할 먼저 살펴볼 수업 일정", "남은 수업", "이번 주 수업 일정", "수업 일정이 줄었어요", PRIVATE, "https://example.com",
        unicodedata.normalize("NFD", "수업 일정"))),
    *(("compose", {**ANSWER, "closing": closing}) for closing in (
        None, 0, [""], " ", "항목별로 조회 기간을 확인해 주세요", "출석이 좋아졌어요.", "3건을 확인해 주세요.", PRIVATE)),
], ids=lambda value: ascii(value)[:80])
def test_an_answer_outside_the_grammar_is_nothing_and_not_repaired(name, arguments):
    before = copy.deepcopy(arguments)
    assert v4.read_plan(name, arguments) == {} and arguments == before


# The bundled file

@pytest.mark.parametrize("content", [
    None, b"", b"[]", b"{}", b'{"guides": []}', b'{"guides": {"pt-change": {"title": "PT"}}}',
    '{"guides": {}}'.encode("utf-16")], ids=ascii)
def test_without_usable_guides_nothing_is_accepted(tmp_path, monkeypatch, caplog, content):
    path = tmp_path / "guides.json"
    if content is not None:
        path.write_bytes(content)
    with caplog.at_level(logging.ERROR):
        guides = v4.load_guides(path)
    assert guides == {} and "version 4 is off" in caplog.text and str(tmp_path) not in caplog.text
    monkeypatch.setattr(v4, "GUIDES", guides)
    for body in (BODY, THREE, GUIDE):
        with pytest.raises(ValueError):
            v4.parse_request(body)
