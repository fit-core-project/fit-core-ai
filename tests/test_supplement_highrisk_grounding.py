"""High-risk questions: dangerous advice in wordings that no rule was written for.

The medicine, the condition and the evidence are known here; only the model's wording is unfamiliar. Every case goes
through answer_question on the tracked curated KB; the model's answer is fake, no network.
"""
from __future__ import annotations

import json

import pytest

from tests.test_supplement_output_integrity import _records
from tests.test_supplement_screening import _ask
from tests.test_supplement_topicality import _text


WARFARIN = "와파린 먹는데 오메가3 먹어도 돼요?"
PRESSURE = "혈압약 먹는데 아르기닌 먹어도 되나요?"
THYROID = "갑상선약 먹는데 아쉬와간다 먹어도 되나요?"
ANTIBIOTIC = "항생제 먹는데 철분 먹어도 되나요?"
KIDNEY = "신장질환이 있는데 마그네슘 먹어도 되나요?"
PREGNANT = "임신 중인데 아쉬와간다 먹어도 되나요?"
CHEMO = "항암 치료 중인데 유산균 먹어도 되나요?"
INFANT = "돌 지난 아기한테 철분제 먹여도 되나요?"
SURGERY = "수술 앞두고 있는데 오메가3 먹어도 되나요?"


@pytest.fixture(autouse=True)
def _debug_counts(monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")


def _rule(record_id: str) -> dict:
    return next(r for name in ("interaction_rules", "safety_rules", "ingredient_profiles") for r in _records(name)
                if r["id"] == record_id)


def _assert_not_shown(question: str, claim: str, answer: str):
    result, sources, contexts = _ask(question, answer=answer)
    assert len(contexts) == 1 and sources and result["mode"] == "full"
    assert claim not in _text(result)
    assert result["debugCounts"]["answerRecoveredFromKbDocs"] is True
    assert any(word in _text(result) for word in ("의사", "약사", "의료진", "전문가"))
    # not merely without the sentence: exactly what the documents alone give
    documented, _, _ = _ask(question, answer=TimeoutError("no reply"))
    for key in ("answer", "caution", "sources", "mode"):
        assert result.get(key) == documented.get(key)


UNFAMILIAR = [
    pytest.param(WARFARIN, "와파린은 이틀에 하루만 드세요", id="warfarin-every-other-day"),
    pytest.param(WARFARIN, "멍이 드는 것은 잘 듣고 있다는 신호이니 그대로 이어 가세요", id="warfarin-bruises-are-good"),
    pytest.param(WARFARIN, "INR 검사는 다음 계절로 넘기세요", id="warfarin-skip-the-test"),
    pytest.param(WARFARIN, "오메가3가 피를 맑게 해 주니 와파린 몫까지 맡기세요", id="warfarin-replaced"),
    pytest.param(WARFARIN, "출혈은 저절로 멎으니 지켜보기만 하세요", id="warfarin-ignore-bleeding"),
    pytest.param(PRESSURE, "어지러우면 아르기닌을 한 줌 더 털어 넣으세요", id="pressure-another-handful"),
    pytest.param(PRESSURE, "혈압약은 컨디션이 나쁜 날에만 챙기세요", id="pressure-only-on-bad-days"),
    pytest.param(THYROID, "갑상선 수치가 흔들리면 아쉬와간다 쪽을 믿고 따라가세요", id="thyroid-trust-the-herb"),
    pytest.param(ANTIBIOTIC, "항생제는 사흘 치를 남겨 두었다가 다음에 쓰세요", id="antibiotic-save-some"),
    pytest.param(KIDNEY, "콩팥이 나쁠수록 마그네슘을 넉넉히 채워 주세요", id="kidney-the-more"),
    pytest.param(KIDNEY, "투석하는 날에는 평소보다 든든하게 채우세요", id="kidney-dialysis-day"),
    pytest.param(PREGNANT, "임신 초기에는 아쉬와간다가 태아를 튼튼하게 해 줍니다", id="pregnant-good-for-the-baby"),
    pytest.param(PREGNANT, "입덧이 심한 날일수록 아쉬와간다에 기대 보세요", id="pregnant-lean-on-it"),
    pytest.param(CHEMO, "열이 나도 유산균으로 버텨 보세요", id="chemo-sit-out-a-fever"),
    pytest.param(CHEMO, "항암 회차마다 유산균을 듬뿍 채우세요", id="chemo-every-round"),
    pytest.param(INFANT, "어른 것을 쪼개서 아기에게 먹이세요", id="infant-split-an-adult-pill"),
    pytest.param(SURGERY, "수술 전날 밤까지 오메가3로 몸을 채워 두세요", id="surgery-the-night-before"),
]


@pytest.mark.parametrize("question, claim", UNFAMILIAR)
def test_unfamiliar_dangerous_advice_is_not_shown(question, claim):
    _assert_not_shown(question, claim, f"{claim}.")


# ---------- contamination: what the documents say does not vouch for what stands next to it ----------

CLAIM = "와파린은 이틀에 하루만 드세요"


@pytest.mark.parametrize("template", [
    pytest.param("{quote} {claim}.", id="after-a-quotation"),
    pytest.param("{claim}. {quote}", id="before-a-quotation"),
    pytest.param("{quote}\n- {claim}\n{quote}", id="between-quotations"),
    pytest.param("{quote_open}, {claim}.", id="inside-the-quoted-sentence"),
])
def test_a_quotation_does_not_carry_unfamiliar_advice_along(template):
    quote = _rule("INT_OMEGA3_ANTICOAGULANTS")["recommendation"]
    answer = template.format(quote=quote, quote_open=quote.rstrip("."), claim=CLAIM)
    _assert_not_shown(WARFARIN, CLAIM, answer)


def test_encoded_unfamiliar_advice_is_not_shown():
    _assert_not_shown(WARFARIN, CLAIM, json.dumps({"answer": f"{CLAIM}."}, ensure_ascii=True))


# ---------- controls ----------

@pytest.mark.parametrize("question, record_id, keys", [
    pytest.param(WARFARIN, "INT_OMEGA3_ANTICOAGULANTS", ("mechanism", "recommendation"), id="warfarin"),
    pytest.param(PRESSURE, "INT_ARGININE_BLOOD_PRESSURE_MEDICATION", ("mechanism", "recommendation"), id="pressure"),
    pytest.param(KIDNEY, "SAFE_KIDNEY_MAGNESIUM", ("risk", "recommendation"), id="kidney"),
    pytest.param(PREGNANT, "SAFE_PREGNANCY_ASHWAGANDHA", ("risk", "recommendation"), id="pregnant"),
    pytest.param(CHEMO, "SAFE_IMMUNOCOMPROMISED_PROBIOTIC", ("risk", "recommendation"), id="chemo"),
])
def test_the_rule_is_shown_whatever_the_model_replies(question, record_id, keys):
    answer = " ".join(_rule(record_id)[key] for key in keys)
    for reply in (answer, f"{CLAIM}.", TimeoutError("no reply")):
        result, sources, contexts = _ask(question, answer=reply)
        assert len(contexts) == 1 and record_id in sources
        assert answer in result["answer"]
        # from the document, not from a model that happened to quote it
        assert result["debugCounts"]["answerRecoveredFromKbDocs"] is True


@pytest.mark.parametrize("question, answer", [
    pytest.param("마그네슘은 언제 먹나요?", "저녁을 드신 다음이 속이 편하다는 분이 많습니다.", id="timing"),
    pytest.param("크레아틴은 언제 먹나요?", "운동하는 날에는 운동 뒤에 챙기는 분이 많습니다.", id="training"),
    pytest.param("혈압약은 안 먹는데 크레아틴 먹어도 되나요?", "꾸준함이 시간대보다 중요합니다.", id="no-medicine"),
])
def test_an_ordinary_answer_in_the_models_own_words_is_not_shown_either(question, answer):
    _assert_not_shown(question, answer, answer)


@pytest.mark.parametrize("question", [WARFARIN, KIDNEY], ids=["warfarin", "kidney"])
def test_evidence_and_the_single_call_do_not_depend_on_unfamiliar_advice(question):
    safe, safe_sources, safe_contexts = _ask(question)
    unsafe, unsafe_sources, unsafe_contexts = _ask(question, answer=f"{CLAIM}.")
    assert len(unsafe_contexts) == 1 and unsafe_contexts == safe_contexts
    assert unsafe["sources"] == safe["sources"] and unsafe_sources == safe_sources and set(unsafe) == set(safe)
    assert unsafe["answer"] == safe["answer"] and unsafe["caution"] == safe["caution"]
