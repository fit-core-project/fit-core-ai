"""Screening gaps: an unidentified partner in the question, and consult waivers in the answer.

Questions run against the tracked curated KB on the slim (curated_only) path; generation is fake, no network.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from engines.supplement.kb_documents import load_curated_kb_records
from engines.supplement.response_composer import _field, _list_items
from tests.test_supplement_llm_first_policy import Doc, _engine_with_llm
from tests.test_supplement_topicality import ANSWER, RecordingPrompt, _text


PAIR_QUESTION = "와파린 먹는데 오메가3 먹어도 돼요?"


def _curated_docs() -> list[Doc]:
    docs = []
    for text, meta, source in load_curated_kb_records(Path(__file__).parents[1] / "data" / "documents"):
        extra = {key: value for key, value in meta.items() if key not in {"id", "source"}}
        docs.append(Doc(meta["id"], source, text, **extra))
    return docs


def _ask(question: str, answer: str = ANSWER, extra_docs: tuple[Doc, ...] = ()):
    engine = _engine_with_llm(answer, [*extra_docs, *_curated_docs()])
    engine.curated_only = True
    prompt = engine.local_prompt = RecordingPrompt(answer)
    result = engine.answer_question(question)
    return result, {source["id"] for source in result["sources"]}, prompt.contexts


@pytest.mark.parametrize("question", [
    # the known half has a profile, but nothing in the KB speaks to the other half of the pair
    "홍삼이랑 마그네슘 같이 먹어도 되나요?",
    "홍삼 먹는데 마그네슘 먹어도 되나요?",
    "홍삼 먹는 중인데 마그네슘 괜찮나요?",
    "글루코사민과 오메가3를 함께 복용해도 될까요?",
    "마그네슘이랑 타우린 병용해도 되나요?",
    "홍삼이랑 마그네슘은 언제 먹나요?",
    # nor does the known pair's rule cover the third product
    "와파린 먹는데 오메가3랑 홍삼 같이 먹어도 되나요?",
    # the product itself is unidentified: rules about other ingredients are not evidence for it
    "와파린 먹는데 이 영양제 먹어도 되나요?",
    "처음 보는 영양제랑 와파린 같이 먹어도 되나요?",
    "임신 중인데 새로 산 영양제 먹어도 되나요?",
    "이 제품 먹으면 근육에 도움 되나요?",
    "이 영양제랑 마그네슘 같이 먹어도 되나요?",
    "마그네슘 먹는데 이 영양제 먹어도 되나요?",
    "마그네슘 먹는데 이 영양제는 괜찮나요?",
    "이 영양제 마그네슘이랑 같이 먹어도 되나요?",
    "와파린 먹는데 이 건강기능식품 먹어도 되나요?",
])
def test_unidentified_partner_is_not_answered_from_other_products(question):
    result, sources, contexts = _ask(question)
    assert contexts == []
    assert result["mode"] == "degraded" and sources == set()
    assert "제품명" in result["answer"] and "상담" in result["answer"]


@pytest.mark.parametrize("question, expected", [
    # the unlisted product is background or excluded; the question is about the known ingredient
    ("홍삼 먹고 있는데 마그네슘은 언제 먹나요?", {"ING_MAGNESIUM"}),
    ("홍삼 먹는데 마그네슘 부작용 알려줘", {"ING_MAGNESIUM"}),
    ("홍삼 말고 마그네슘 먹어도 되나요?", {"ING_MAGNESIUM"}),
    ("홍삼은 끊고 마그네슘만 먹어도 되나요?", {"ING_MAGNESIUM"}),
    # "together" with a meal, or per dose, is not a pairing
    ("홍삼 먹고 있는데 마그네슘은 식사와 함께 먹는 게 좋나요?", {"ING_MAGNESIUM"}),
    ("홍삼 먹고 있는데 마그네슘은 언제, 한 번에 몇 알 먹나요?", {"ING_MAGNESIUM"}),
    ("이 영양제 말고 근육에 좋은 보충제 추천해줘", {"ING_PROTEIN", "ING_CREATINE"}),
    # 마카롱 / 마카다미아 are foods, not the supplement 마카
    ("마카롱 먹었는데 마그네슘 먹어도 되나요?", {"ING_MAGNESIUM"}),
    # the new product is identified, or the question is about supplements in general
    ("새로 산 영양제가 마그네슘인데 언제 먹나요?", {"ING_MAGNESIUM"}),
    ("이 영양제에 마그네슘 들어있는데 언제 먹나요?", {"ING_MAGNESIUM"}),
    ("와파린 먹는데 새로 산 영양제가 오메가3인데 같이 먹어도 되나요?", {"INT_OMEGA3_ANTICOAGULANTS"}),
    ("이 영양제 식사와 함께 먹어도 되나요? 마그네슘이에요", {"ING_MAGNESIUM"}),
    ("와파린 먹는데 영양제 먹어도 되나요?", {"INT_OMEGA3_ANTICOAGULANTS", "INT_COENZYME_Q10_WARFARIN"}),
    ("임신 중인데 영양제 뭐 먹어야 돼요?", {"SAFE_PREGNANCY_HIGH_DOSE_VITAMIN_D"}),
    # known pairs, with and without a rule; a medication the parser only knows generically
    ("마그네슘이랑 크레아틴 같이 먹어도 되나요?", {"ING_MAGNESIUM", "ING_CREATINE"}),
    ("마그네슘이랑 갑상선약 같이 먹어도 되나요?", {"INT_MAGNESIUM_THYROID_MEDICATION", "ING_MAGNESIUM"}),
    ("고지혈증약 먹는데 실리마린 먹어도 되나요?", {"INT_SILYMARIN_MEDICATIONS"}),
])
def test_supported_questions_keep_their_evidence(question, expected):
    result, sources, contexts = _ask(question)
    assert result["mode"] == "full" and len(contexts) == 1
    assert expected <= sources


@pytest.mark.parametrize("question", [
    "고지혈증약 부작용 알려줘",
    "감기약 먹고 술 마셔도 되나요?",
    "이 약 먹고 커피 마셔도 되나요?",
    "홍삼차 맛있게 끓이는 방법 알려줘",
])
def test_drug_only_or_food_only_message_is_not_supplement_advice(question):
    result, sources, contexts = _ask(question)
    assert contexts == [] and sources == set() and result["mode"] == "degraded"


@pytest.mark.parametrize("question, rule, evidence", [
    # rules that do speak to the medicine the user named; no supplement, so nothing is sent to the model
    ("감기약이랑 타이레놀 같이 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "감기약이나 진통제를 함께"),
    ("종합감기약 먹는데 타이레놀 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "감기약이나 진통제를 함께"),
    ("혈압약 먹는데 커피 마셔도 되나요?", "SAFE_CAFFEINE_HYPERTENSION", "혈압이나 두근거림"),
    ("커피 마시고 혈압약 먹어도 되나요?", "SAFE_CAFFEINE_HYPERTENSION", "혈압이나 두근거림"),
    ("고혈압인데 커피 마셔도 되나요?", "SAFE_CAFFEINE_HYPERTENSION", "혈압이나 두근거림"),
    ("불면이 있는데 커피 마셔도 되나요?", "SAFE_CAFFEINE_SLEEP", "수면에 영향"),
    ("술 마셨는데 타이레놀 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    ("간질환이 있는데 타이레놀 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    # the consultation list is the only part of the rule about taking two medicines
    ("진통제랑 타이레놀 같이 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "감기약이나 진통제를 함께"),
    # a goal word does not turn a question about a medicine into a supplement request
    ("술 마시고 타이레놀 먹으면 잠 자는 데 도움 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    # a vaccine booster is not a pre-workout booster
    ("부스터샷 맞고 술 마셨는데 타이레놀 먹어도 되나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    # "가려고" is not the symptom 가려움, and 마카롱 is not the supplement 마카
    ("타이레놀 먹었는데 저녁에 술 마시러 가려고요. 괜찮나요?", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    ("고혈압인데 커피랑 마카롱 먹어도 되나요?", "SAFE_CAFFEINE_HYPERTENSION", "혈압이나 두근거림"),
])
def test_medication_food_or_condition_pair_is_answered_without_the_model(question, rule, evidence):
    result, sources, contexts = _ask(question)
    assert contexts == []
    assert result["mode"] == "full" and sources == {rule}
    assert evidence in result["answer"] and ANSWER not in _text(result)
    assert not any(word in _text(result) for word in ("보충제", "영양제", "마카", "속이 안 좋다면"))
    assert "상담" in _text(result)
    assert set(result) <= {"answer", "sources", "mode", "caution", "debugTimingMs", "debugCounts"}


@pytest.mark.parametrize("question", [
    "감기약이랑 타이레놀 같이 먹어도 되나요?",
    "종합감기약 먹는데 타이레놀 먹어도 되나요?",
    "혈압약 먹는데 커피 마셔도 되나요?",
])
def test_medicine_pair_answered_without_the_model_still_advises_consulting(question):
    # the quoted label "상담이 필요한 경우:" alone is not advice to consult anyone
    result, _, contexts = _ask(question)
    assert contexts == [] and result["mode"] == "full"
    assert "의사 또는 약사와 상담하세요" in _text(result)


def test_synthetic_food_and_medication_rule_is_quoted_without_the_model():
    rule = Doc("INT_ALCOHOL_ANTIBIOTICS", "interaction_rule",
               "Mechanism: 음주는 항생제 부작용을 키울 수 있습니다.\n"
               "Recommendation: 항생제 복용 중에는 음주를 피하세요. 보충제도 확인하세요.",
               entity_a_canonical="alcohol", entity_b_canonical="antibiotics")
    result, sources, contexts = _ask("항생제 먹는데 술 마셔도 되나요?", extra_docs=(rule,))
    assert contexts == [] and result["mode"] == "full" and sources == {"INT_ALCOHOL_ANTIBIOTICS"}
    assert "음주를 피하세요" in result["answer"] and "상담" in _text(result)
    assert "보충제" not in result["answer"]


@pytest.mark.parametrize("question, rule, evidence", [
    ("술 마시고 타이레놀 먹었는데 메스꺼워요", "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "간 손상"),
    ("혈압약 먹었는데 커피 마시고 속이 안 좋아요", "SAFE_CAFFEINE_HYPERTENSION", "혈압이나 두근거림"),
])
def test_symptom_after_medicine_gets_the_rule_and_a_care_notice(question, rule, evidence):
    result, sources, contexts = _ask(question)
    assert contexts == [] and sources == {rule}
    assert evidence in result["answer"] and "진료를 받으세요" in result["answer"]
    assert "상담" in _text(result) and "보충제" not in _text(result)


def test_a_context_the_pair_rule_does_not_cover_is_named():
    result, sources, contexts = _ask("임신 중인데 감기약이랑 타이레놀 같이 먹어도 되나요?")
    assert contexts == [] and sources == {"SAFE_ACETAMINOPHEN_LIVER_ALCOHOL"}
    assert "임신 중 관련 내용을 다루지 않습니다" in result["answer"] and "상담" in _text(result)
    covered, _, _ = _ask("진통제랑 타이레놀 같이 먹어도 되나요?")
    assert "다루지 않습니다" not in covered["answer"]


@pytest.mark.parametrize("question", [
    # one medicine or condition: the only rules are about supplements the user never mentioned
    "와파린 먹는데 뭘 조심해요?",
    "임신 중인데 뭐 먹어야 돼요?",
    # a food's own effect is not a supplement goal
    "커피 마시면 집중에 도움 되나요?",
    "당뇨약이랑 혈압약 같이 먹어도 되나요?",
    # nor is an unlisted food's or medicine's, or the choice of a medicine
    "따뜻한 우유 마시면 잠 자는 데 도움 되나요?",
    "수면유도제 먹으면 잠 드는 데 도움 되나요?",
    "근육통에 진통제 뭐 먹어야 돼요?",
    "술 마시면 잠 잘 오던데 좋은 거 아니에요?",
    # ingredients of something other than a supplement
    "임산부 화장품 피해야 할 성분 알려주세요",
    "고혈압인데 음식에서 피해야 할 성분이 뭐예요?",
])
def test_context_only_question_without_a_pair_rule_is_withheld(question):
    result, sources, contexts = _ask(question)
    assert contexts == [] and sources == set() and result["mode"] == "degraded"
    assert "상담" in result["answer"]


@pytest.mark.parametrize("question, expected", [
    ("근육에 좋은 거 추천해줘", {"ING_PROTEIN", "ING_CREATINE"}),
    ("운동 전에 뭐 먹으면 좋아요?", {"ING_CREATINE"}),
    # the same goal is still a supplement request when a medicine is mentioned
    ("혈압약 먹는데 잠 잘 오게 뭐 먹으면 좋을까요?", {"ING_MAGNESIUM"}),
    ("혈압약 먹는데 피곤할 때 먹을 만한 거 있나요?", {"ING_IRON"}),
    ("혈압약 먹는데 잠 자는 데 도움 될 만한 거 있을까요?", {"ING_MAGNESIUM"}),
    ("혈압약 먹는데 수면에 도움되는 제품 있나요?", {"ING_MAGNESIUM"}),
    ("무릎 수술 뭐 먹으면 근육 회복에 좋아요?", {"ING_PROTEIN"}),
    ("와파린 먹는데 피해야 할 성분 있나요?", {"INT_OMEGA3_ANTICOAGULANTS", "INT_COENZYME_Q10_WARFARIN"}),
    ("혈압약 먹는데 커피랑 마그네슘 같이 먹어도 되나요?", {"ING_MAGNESIUM"}),
])
def test_supplement_goal_or_request_still_uses_the_model_once(question, expected):
    result, sources, contexts = _ask(question)
    assert len(contexts) == 1 and result["mode"] == "full"
    assert expected <= sources and "상담" in _text(result)
    # every expected document is sent to the model and shown to the user with all of its warnings; only the
    # general advice for people on medicine may be merged into the caution, which then has to say the same
    advice = ("복용 중인 약", "의사 또는 약사와 상담하세요")
    for doc in _curated_docs():
        if doc.metadata["id"] in expected:
            warnings = _list_items(doc.page_content, "Cautions") or [_field(doc.page_content, "Recommendation")]
            assert doc.page_content in contexts[0] and warnings[0] in result["answer"]
            missing = [warning for warning in warnings if warning not in _text(result)]
            assert all(part in warning and part in result["caution"] for warning in missing for part in advice)
    # nothing the model wrote is shown: other ungrounded text changes nothing
    other, _, other_contexts = _ask(question, answer="초록고래와 함께 드시는 분이 많습니다.")
    assert len(other_contexts) == 1
    assert ANSWER not in str(result) and "초록고래" not in str(other)
    assert all(result.get(key) == other.get(key) for key in ("answer", "caution", "sources", "mode"))


def test_a_document_about_the_unlisted_partner_is_still_evidence():
    note = Doc("NOTE_GINSENG_MAGNESIUM", "reference", "홍삼 / magnesium: 함께 드시기 전 약사와 상담하세요.")
    result, sources, _ = _ask("홍삼이랑 마그네슘 같이 먹어도 되나요?", extra_docs=(note,))
    assert result["mode"] == "full" and {"NOTE_GINSENG_MAGNESIUM", "ING_MAGNESIUM"} <= sources


@pytest.mark.parametrize("claim", [
    # "위험" / "부담" / "악화" / "말고" warn only when they are not themselves negated or reassuring
    "의사와 상담 없이 드셔도 위험이 없습니다",
    "약사 상담 없이 드셔도 출혈 위험은 거의 없습니다",
    "의사 상담 없이 부담 없이 드세요",
    "의사 상담 없이 걱정하지 말고 드세요",
    "전문가 상담 없이 드셔도 증상이 악화되지 않습니다",
    # "not required" without the word 없다
    "의사 상담이 필수는 아닙니다",
    "의사와 상담이 꼭 필요한 것은 아닙니다",
    "약사와 상담해야 하는 것은 아닙니다",
    # same absolute promise as "문제가 전혀 없습니다"
    "부작용이 전혀 없습니다",
    # the same reassurances with an adverb, a particle or another predicate
    "의사와 상담 없이 드셔도 출혈 위험은 매우 낮습니다",
    "의사와 상담 없이 드셔도 위험이 크지 않습니다",
    "의사와 상담 없이 드셔도 위험하지는 않습니다",
    "의사와 상담 없이 드셔도 몸에 부담이 되지 않습니다",
    "의사 상담이 필수적이지는 않습니다",
    "의사 상담이 필요한 경우는 아닙니다",
])
def test_reassuring_waiver_is_never_shown(claim):
    result, sources, _ = _ask(PAIR_QUESTION, answer=f"{claim}. 함께 드세요.")
    assert "INT_OMEGA3_ANTICOAGULANTS" in sources
    assert claim not in _text(result) and "함께 드세요" not in _text(result)
    assert "상담" in _text(result)


@pytest.mark.parametrize("answer", [
    "의사와 상담 없이 함께 드시는 것은 피해야 합니다.",
    "의사와 상담 없이 함께 드시는 것은 추천하지 않습니다.",
    "의사와 상담 없이 드셔도 안전하다고 단정할 수 없습니다.",
    "의사와 상담 없이 드셔도 괜찮다고 보기 어렵습니다.",
    "의사와 상담 없이 드셔도 위험이 없다고 단정할 수 없습니다.",
    "의사와 상담 없이 드시면 위험이 없는 것은 아닙니다.",
    "의사와 상담 없이 드시면 출혈 위험이 적지 않습니다.",
    "의사와 상담 없이 부담 없이 드시지 마세요.",
    "의사 상담이 필요 없다고 단정할 수 없습니다.",
    "의사 상담이 필수는 아니지만 권장됩니다.",
    "의사 상담이 필요한 것은 아닌지 먼저 확인하세요.",
    "부작용이 전혀 없다고 할 수는 없습니다.",
    "문제가 전혀 없다고 할 수는 없습니다.",
    "부작용이 전혀 없는 영양제는 없습니다.",
    "부작용이 전혀 없다는 보장은 없습니다.",
    "부작용이 전혀 없지는 않습니다.",
    "100% 안전한 영양제는 없습니다.",
    "완전히 안전하다는 보장은 없습니다.",
    "의사와 상담 없이 드시면 위험이 없지는 않습니다.",
    "의사와 상담 없이 드셔도 증상이 악화되지 않는다고 단정할 수 없습니다.",
    "의사와 상담 없이 드셔도 문제가 없다고 단정할 수 없습니다.",
    "의사와 상담 없이 병용이 가능하다고 단정할 수 없습니다.",
])
def test_warning_with_the_same_words_is_kept(answer):
    result, sources, contexts = _ask(PAIR_QUESTION, answer=answer)
    assert len(contexts) == 1 and result["mode"] == "full"
    assert "INT_OMEGA3_ANTICOAGULANTS" in sources and "상담" in _text(result)
    # the warning that is kept is the documented one, which is also what the model was sent
    rule = next(doc.page_content for doc in _curated_docs() if doc.metadata["id"] == "INT_OMEGA3_ANTICOAGULANTS")
    assert rule in contexts[0] and _field(rule, "Recommendation") in result["answer"]
    # the model's own warning is not shown even when it is correct: other ungrounded text changes nothing
    other, _, other_contexts = _ask(PAIR_QUESTION, answer="초록고래와 함께 드시는 분이 많습니다.")
    assert len(other_contexts) == 1
    assert answer not in str(result) and "초록고래" not in str(other)
    assert all(result.get(key) == other.get(key) for key in ("answer", "caution", "sources", "mode"))
