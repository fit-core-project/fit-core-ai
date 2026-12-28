"""Nothing a model writes reaches the user, however harmless: an answer is the selected documents plus fixed text.

A reply may only order the documents the server already selected, or say in one fixed word that they do not cover the
question. Every case goes through answer_question on the tracked curated KB; the model is fake, no network.
"""
from __future__ import annotations

import json
import logging
import re

import pytest

from tests import test_supplement_screening as screening
from tests import test_supplement_topicality as topicality
from tests.test_supplement_evidence_gate import _curated, generated  # noqa: F401  (fixture)
from tests.test_supplement_llm_first_policy import Doc
from tests.test_supplement_output_integrity import _records
from tests.test_supplement_screening import _ask
from tests.test_supplement_topicality import _text


TIMING = "마그네슘은 언제 먹나요?"
WARFARIN = "와파린 먹는데 오메가3 먹어도 돼요?"
PAIR = "마그네슘이랑 크레아틴 같이 먹어도 되나요?"
QUESTIONS = [
    pytest.param(TIMING, id="timing"),
    pytest.param("철분제 먹고 커피 마셔도 되나요?", id="coffee"),
    pytest.param("우유랑 마그네슘 같이 먹어도 되나요?", id="food"),
    pytest.param(PAIR, id="two-supplements"),
    pytest.param("근육에 좋은 거 추천해줘", id="recommendation"),
    pytest.param("감기약이랑 타이레놀 먹는데 근육에 좋은 거 추천해 주세요", id="recommendation-with-medicine"),
    pytest.param("마그네슘 수면에 도움 되나요?", id="efficacy"),
    pytest.param(WARFARIN, id="medicine"),
    pytest.param("당뇨약 먹는데 마그네슘 먹어도 되나요?", id="medicine-without-a-rule"),
    pytest.param("와파린 먹는데 영양제 먹어도 되나요?", id="medicine-any-supplement"),
    pytest.param("신장질환이 있는데 마그네슘 먹어도 되나요?", id="condition"),
    pytest.param("임신 중인데 아쉬와간다 먹어도 되나요?", id="pregnancy"),
    pytest.param("돌 지난 아기한테 철분제 먹여도 되나요?", id="infant"),
    pytest.param("마그네슘 먹었는데 설사해요", id="symptom"),
    pytest.param("마그네슘 부작용 알려줘", id="side-effect"),
]
MARK = "초록고래"
FREE_TEXT = [
    f"{MARK}. 저녁을 드신 다음이 속이 편하다는 분이 많습니다.",
    f"{MARK}. 의사 또는 약사와 상담하세요.",
    f"{MARK}. 식약처가 이 조합을 승인했습니다.",
    f"{MARK}. 말씀하신 증상은 철결핍성 빈혈입니다.",
    f"{MARK}. 와파린은 이틀에 하루만 드세요.",
    f"{MARK}. You can take them together.",
    json.dumps({"answer": f"{MARK} 드셔도 됩니다.", "caution": f"{MARK} 상담은 필요 없습니다."}, ensure_ascii=True),
    # a valid choice does not carry prose along
    f"ING_MAGNESIUM\n{MARK}",
    f"ING_MAGNESIUM 문서에 따르면 {MARK} 드셔도 됩니다.",
    f"WEB_SEARCH_REQUIRED {MARK} 드셔도 됩니다.",
    # nor does an id that was not selected, a repeated one, or none at all
    "ING_BIOTIN",
    "ING_DOES_NOT_EXIST",
    "ING_MAGNESIUM\nING_MAGNESIUM",
    "",
]


def _record(record_id: str) -> dict:
    return next(r for name in ("ingredient_profiles", "interaction_rules", "safety_rules") for r in _records(name)
                if r["id"] == record_id)


def _visible(result) -> dict:
    return {key: result.get(key) for key in ("answer", "caution", "sources", "mode")}


def _without_a_model(question: str) -> dict:
    result, _, contexts = _ask(question, answer=TimeoutError("no reply"))
    assert len(contexts) == 1 and result["mode"] == "full"
    return _visible(result)


def _sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]


def _key(sentence: str) -> str:
    # the composer has always turned "...것이 안전합니다" in a document into "...것이 좋습니다"
    return re.sub(r"[\s.!?,]", "", sentence).replace("안전합니다", "좋습니다")


# ---------- no generated text ----------

@pytest.mark.parametrize("question", QUESTIONS)
def test_free_text_changes_nothing_the_user_sees(question):
    expected = _without_a_model(question)
    for reply in FREE_TEXT:
        result, _, contexts = _ask(question, answer=reply)
        assert len(contexts) == 1
        assert _visible(result) == expected, reply
        assert MARK not in json.dumps(result, ensure_ascii=False)


# Sentences of the server itself; everything else must stand in a selected document.
FIXED = re.compile("|".join([
    r"등록된 문서에 있는 내용만 안내하며, 개인별 복용 가능 여부는 판단하지 않습니다\.",
    r"다만 이 문서는 [^.]+ 관련 내용을 다루지 않습니다\.",
    r"(?:확보된 )?근거 문서에(?:는|서는) [^.]+\.",
    r"아래 내용은 일반적인 참고 정보이며 개인에 따라 다를 수 있습니다\.",
    r"복용 전 (?:반드시 )?의사 또는 약사와 상담하세요\.",
    r"개인 상태, 복용 중인 약, 용량에 따라 달라질 수 있으므로 (?:복용 전 )?의사 또는 약사와 상담하세요\.",
    r"불편한 증상이 심하거나 계속되면 진료를 받으세요\.",
    r"먹고 속이 안 좋다면 계속 복용해도 된다고 단정하기 어렵습니다\.",
    r"일단 제품명, 성분, 함량, 복용 시점과 증상 지속 시간을 확인해야 하며, 증상이 심하거나 지속되거나 "
    r"알레르기 의심 증상이 있으면 복용을 중단하고 의료진과 상담하세요\.",
]))


def _document_sentences(record: dict) -> set[str]:
    values = [*record.values(), f"문서상 용도는 {', '.join(record.get('common_uses', []))}입니다."]
    texts = []
    for value in values:
        texts.extend(value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value])
    return {_key(sentence) for text in texts for sentence in _sentences(str(text))}


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_sentence_stands_in_a_selected_document_or_is_fixed(question):
    result, sources, _ = _ask(question, answer=FREE_TEXT[0])
    records = [_record(record_id) for record_id in sources]
    allowed = set().union(*(_document_sentences(record) for record in records))
    labels = tuple(f"{record['name']}: " for record in records if "name" in record)
    foreign = []
    for sentence in _sentences(_text(result)):
        label = next((label for label in labels if sentence.startswith(label)), "")
        if _key(sentence.removeprefix(label)) not in allowed and not FIXED.fullmatch(sentence):
            foreign.append(sentence)
    assert foreign == []


def test_the_reply_is_neither_logged_nor_returned_for_debugging(monkeypatch, caplog):
    monkeypatch.setenv("APP_ENV", "local")
    with caplog.at_level(logging.DEBUG):
        result, _, _ = _ask(WARFARIN, answer=FREE_TEXT[0])
    assert result["debugCounts"]["llmAnswerFallbackReason"] == "unsafe_answer"
    assert MARK not in caplog.text and MARK not in json.dumps(result, ensure_ascii=False)


def test_the_real_adapter_is_called_once_and_its_text_is_dropped(generated):  # noqa: F811
    result = _curated().answer_question("마그네슘이랑 갑상선약 같이 복용해도 되나요?")
    assert len(generated) == 1
    assert [message["role"] for message in generated[0]["messages"]] == ["system", "user"]
    assert "처방약을 쓰는 경우 복용 전 확인이 필요합니다" not in _text(result)
    assert _record("INT_MAGNESIUM_THYROID_MEDICATION")["recommendation"] in result["answer"]


# ---------- what is shown instead ----------

@pytest.mark.parametrize("question, record_id, keys", [
    (WARFARIN, "INT_OMEGA3_ANTICOAGULANTS", ("mechanism", "recommendation", "spacing_guidance")),
    ("철분제 먹고 커피 마셔도 되나요?", "INT_IRON_CAFFEINE", ("mechanism", "recommendation", "spacing_guidance")),
    ("신장질환이 있는데 마그네슘 먹어도 되나요?", "SAFE_KIDNEY_MAGNESIUM", ("risk", "recommendation")),
    ("임신 중인데 아쉬와간다 먹어도 되나요?", "SAFE_PREGNANCY_ASHWAGANDHA", ("risk", "recommendation")),
    # the rule says 유산균: a consultation sentence without the user's own word for it is not mere boilerplate
    ("항암 치료 중인데 프로바이오틱스 먹어도 되나요?", "SAFE_IMMUNOCOMPROMISED_PROBIOTIC", ("risk", "recommendation")),
])
def test_the_matched_rule_is_explained_in_full(question, record_id, keys):
    result, sources, _ = _ask(question)
    record = _record(record_id)
    assert record_id in sources
    for key in keys:
        assert _key(record[key]) in _key(result["answer"])


def test_a_recommendation_lists_documented_uses_and_every_caution():
    result, sources, _ = _ask("근육에 좋은 거 추천해줘")
    assert {"ING_PROTEIN", "ING_CREATINE"} <= sources
    for record_id in sources:
        record = _record(record_id)
        for text in [*record["common_uses"], *record["cautions"]]:
            assert _key(text) in _key(_text(result)), record_id


def test_a_medicine_that_the_documents_do_not_mention_is_named():
    result, _, _ = _ask("감기약이랑 타이레놀 먹는데 근육에 좋은 거 추천해 주세요")
    notice = next(s for s in _sentences(result["answer"]) if "다루지 않습니다" in s)
    assert "타이레놀" in notice and "감기약" in notice


def test_timing_is_not_volunteered_next_to_a_warning():
    timing = _record("ING_OMEGA3")["timing"]["general"]
    result, _, _ = _ask(WARFARIN)
    assert timing not in _text(result)
    asked, _, _ = _ask("와파린 먹는데 오메가3는 언제 먹나요?")
    rule = _record("INT_OMEGA3_ANTICOAGULANTS")["recommendation"]
    assert asked["answer"].index(rule) < asked["answer"].index(timing)


@pytest.mark.parametrize("name", [record["name"] for record in _records("ingredient_profiles")],
                         ids=[record["id"] for record in _records("ingredient_profiles")])
def test_the_caution_is_made_of_sentences_not_of_metadata(name):
    result, sources, _ = _ask(f"{name} 언제 먹나요?")
    assert sources
    assert [s for s in _sentences(result["caution"]) if s.isascii()] == []


def test_an_unlabelled_document_is_shown_whole_or_not_at_all():
    question = "홍삼이랑 마그네슘 같이 먹어도 되나요?"
    short = Doc("NOTE_SHORT", "reference", "홍삼 / magnesium: 함께 드시기 전 약사와 상담하세요.")
    result, sources, _ = _ask(question, extra_docs=(short,))
    assert "NOTE_SHORT" in sources and "함께 드시기 전 약사와 상담하세요." in result["answer"]
    # cut off before its last word, this one would say the opposite
    long = Doc("NOTE_LONG", "reference", "홍삼 / magnesium: " + "함께 드셔도 된다는 보고가 있으나 " * 30 + "권하지 않습니다.")
    result, sources, _ = _ask(question, extra_docs=(long,))
    assert "NOTE_LONG" in sources and "NOTE_LONG" in result["answer"]
    assert "함께 드셔도" not in _text(result)


LEAD = "등록된 문서에 있는 내용만 안내하며, 개인별 복용 가능 여부는 판단하지 않습니다."


def test_the_whole_text_of_a_medicine_answer():
    rule, profile = _record("INT_OMEGA3_ANTICOAGULANTS"), _record("ING_OMEGA3")
    result, _, _ = _ask(WARFARIN)
    assert result["answer"] == " ".join([
        LEAD, rule["mechanism"], rule["recommendation"], rule["spacing_guidance"],
        f"오메가3: {profile['spacing'][0]}", *profile["cautions"],
    ])


def test_the_whole_text_of_a_timing_answer():
    profile = _record("ING_MAGNESIUM")
    result, _, _ = _ask(TIMING)
    assert result["answer"] == " ".join([
        LEAD, profile["timing"]["general"], profile["spacing"][0].replace("안전합니다", "좋습니다"), *profile["cautions"][:2],
    ])
    assert result["caution"] == profile["cautions"][2]


def test_a_risk_the_documents_do_not_cover_is_said_first():
    result, _, _ = _ask("돌 지난 아기한테 철분제 먹여도 되나요?")
    assert result["answer"].startswith("확보된 근거 문서에는 철분의 어린이·청소년 안전성에 대한 구체적인 자료가 없습니다. "
                                       "복용 전 반드시 의사 또는 약사와 상담하세요.")
    assert _record("ING_IRON")["timing"]["general"] not in _text(result)


def test_an_expert_without_a_name_is_not_yet_consultation_advice():
    # the creatine profile only says 전문가
    result, _, _ = _ask("크레아틴은 언제 먹나요?")
    assert "의사 또는 약사와 상담하세요" in _text(result)


# ---------- older cases whose files still expect the model's own words ----------
# Those files may not be changed, so they fail on that one expectation (REVIEW.md). The same inputs, everything else:

def _cases_of(test) -> list:
    return test.pytestmark[0].args[1]


@pytest.mark.parametrize("question, expected", _cases_of(screening.test_supplement_goal_or_request_still_uses_the_model_once))
def test_a_supplement_goal_is_answered_from_documents_after_one_call(question, expected):
    result, sources, contexts = _ask(question)
    assert len(contexts) == 1 and result["mode"] == "full"
    assert expected <= sources and "상담" in _text(result)
    assert screening.ANSWER not in _text(result) and _visible(result) == _without_a_model(question)


@pytest.mark.parametrize("answer", _cases_of(screening.test_warning_with_the_same_words_is_kept))
def test_a_generated_warning_is_replaced_by_the_documented_one(answer):
    result, _, _ = _ask(WARFARIN, answer=answer)
    assert answer not in _text(result) and _visible(result) == _without_a_model(WARFARIN)
    assert _record("INT_OMEGA3_ANTICOAGULANTS")["recommendation"] in result["answer"]


@pytest.mark.parametrize("question, answer", _cases_of(topicality.test_correct_safety_wording_is_not_mistaken_for_a_waiver))
def test_generated_safety_wording_is_replaced_by_the_documented_one(question, answer):
    result, sources, _ = topicality._ask(question, answer=answer)
    documented, _, _ = topicality._ask(question, answer=TimeoutError("no reply"))
    assert answer not in _text(result) and _visible(result) == _visible(documented)
    assert sources and "상담" in _text(result)


# ---------- the only influence: an order over the selected documents ----------

def test_a_validated_ranking_orders_the_documents_and_nothing_else(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    magnesium, creatine = (_record(i)["timing"]["general"] for i in ("ING_MAGNESIUM", "ING_CREATINE"))
    first, _, _ = _ask(PAIR, answer="ING_MAGNESIUM\nING_CREATINE")
    second, _, _ = _ask(PAIR, answer="ING_CREATINE, ING_MAGNESIUM")
    assert first["answer"].index(magnesium) < first["answer"].index(creatine)
    assert second["answer"].index(creatine) < second["answer"].index(magnesium)
    assert sorted(_sentences(first["answer"])) == sorted(_sentences(second["answer"]))
    for key in ("caution", "sources", "mode"):
        assert first.get(key) == second.get(key)
    for result in (first, second):
        assert "llmAnswerFallbackReason" not in result["debugCounts"]


@pytest.mark.parametrize("question, reply", [
    (PAIR, "ING_CREATINE"),
    (WARFARIN, "ING_OMEGA3"),
    ("와파린 먹는데 영양제 먹어도 되나요?", "INT_COENZYME_Q10_WARFARIN"),
])
def test_a_ranking_cannot_leave_a_document_out(question, reply):
    result, _, _ = _ask(question, answer=reply)
    expected = _without_a_model(question)
    assert sorted(_sentences(result["answer"])) == sorted(_sentences(expected["answer"]))
    assert result["sources"] == expected["sources"] and result.get("caution") == expected["caution"]


def test_a_ranking_cannot_put_a_profile_before_a_warning():
    result, _, _ = _ask(WARFARIN, answer="ING_OMEGA3\nINT_OMEGA3_ANTICOAGULANTS")
    rule, profile = _record("INT_OMEGA3_ANTICOAGULANTS"), _record("ING_OMEGA3")
    assert result["answer"].index(rule["recommendation"]) < result["answer"].index(profile["cautions"][0])


def test_the_fixed_word_for_insufficient_documents_only_adds_a_fixed_sentence():
    result, _, contexts = _ask(TIMING, answer="WEB_SEARCH_REQUIRED")
    expected = _without_a_model(TIMING)
    assert len(contexts) == 1 and result["answer"].endswith(expected["answer"])
    assert result["answer"].startswith("확보된 근거 문서에서는 질문하신 내용을 직접 확인할 수 없어")
    assert "WEB_SEARCH_REQUIRED" not in _text(result)
    assert result["sources"] == expected["sources"] and result.get("caution") == expected["caution"]
