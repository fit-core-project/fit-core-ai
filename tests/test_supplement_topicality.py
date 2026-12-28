"""Evidence must speak to what was asked: synthetic KB, public answer_question API, no network."""
from __future__ import annotations

import pytest

from tests.test_supplement_llm_first_policy import Doc, FakePrompt, _engine_with_llm


ANSWER = "확인된 문서 범위에서 안내드립니다."


class RecordingPrompt(FakePrompt):
    def __init__(self, answer):
        super().__init__(answer)
        self.contexts: list[str] = []

    def invoke(self, payload):
        self.contexts.append(payload["context"])
        return super().invoke(payload)


def _profile(doc_id: str, canonical: str, text: str) -> Doc:
    return Doc(doc_id, "ingredient_profile", f"Name: {canonical}\n{text}", canonical=canonical)


def _pair(doc_id: str, left: str, right: str, text: str) -> Doc:
    return Doc(doc_id, "interaction_rule", text, entity_a_canonical=left, entity_b_canonical=right)


def _safety(doc_id: str, affected: str, triggers: list[str], recommendation: str) -> Doc:
    lines = "\n".join(f"  - {trigger}" for trigger in triggers)
    return Doc(doc_id, "safety_rule", f"Trigger conditions:\n{lines}\nRecommendation: {recommendation}",
               affected_entities=affected)


KB = [
    _profile("ING_MAGNESIUM", "magnesium", "Timing:\n  - General: 저녁 식후\nCautions:\n  - 신장질환이 있으면 주의"),
    _profile("ING_CREATINE", "creatine", "Timing:\n  - General: 매일 같은 시간"),
    _profile("ING_IRON", "iron", "Timing:\n  - General: 공복"),
    _profile("ING_PROBIOTIC", "probiotic", "Timing:\n  - General: 식후\nCautions:\n  - 제품에 따라 냉장 보관"),
    _profile("ING_PROTEIN", "protein", "Common uses:\n  - 단백질 보충"),
    _profile("ING_OMEGA3", "omega3", "Timing:\n  - General: 식사와 함께"),
    _pair("INT_OMEGA3_ANTICOAGULANTS", "omega3", "anticoagulant", "Recommendation: 출혈 위험이 있어 의사와 상담하세요."),
    _pair("INT_IRON_COFFEE", "iron", "coffee", "Recommendation: 철분은 간격을 두고 복용하세요."),
    _pair("INT_PROBIOTIC_ANTIBIOTICS", "probiotic", "antibiotics", "Recommendation: 복용 간격을 약사에게 확인하세요."),
    _pair("INT_SILYMARIN_MEDICATION", "silymarin", "medication", "Recommendation: 처방약 복용 중이면 약사와 상담하세요."),
    _safety("SAFE_PREGNANCY_RETINOL", "vitamin a, multivitamin", ["임신"], "고함량은 피하고 의사와 상담하세요."),
    _safety("SAFE_SURGERY_OMEGA3", "omega3", ["수술 전"], "수술 전에는 의료진과 상담하세요."),
    _safety("SAFE_KIDNEY_CREATINE", "creatine", ["신장질환", "kidney disease"], "의료진과 상담하세요."),
    _safety("SAFE_ACETAMINOPHEN_ALCOHOL", "acetaminophen", ["음주"], "간 손상 위험이 있어 약사와 상담하세요."),
]


def _ask(question: str, docs: list[Doc] | None = None, answer: str = ANSWER):
    engine = _engine_with_llm(answer, KB if docs is None else docs)
    prompt = engine.local_prompt = RecordingPrompt(answer)
    result = engine.answer_question(question)
    return result, {source["id"] for source in result["sources"]}, prompt.contexts


def _text(result) -> str:
    return result["answer"] + " " + (result.get("caution") or "")


@pytest.mark.parametrize("question", [
    # a shared context or goal word is not a supplement question
    "커피 맛있게 내리는 방법 알려줘",
    "임산부 요가 루틴 추천해줘",
    "집중 잘 되는 음악 추천해줘",
    "근육 운동 루틴 추천해줘",
    "운동 전에 먹을 간식 추천해줘",
    "와파린 부작용 알려줘",
    # the named product is not in the KB; rules about other ingredients are not evidence for it
    "홍삼이랑 와파린 같이 먹어도 되나요?",
    "타우린 보충제랑 와파린 같이 먹어도 되나요?",
    "잠 안 올 때 타트체리 먹으면 좋은 거 맞아요?",
    "와파린 먹는데 타우린 보충제 피해야 하나요?",
    "와파린 먹는데 낫토 조심해야 하나요?",
    "임신 중 타이레놀 먹어도 되나요?",
    # known ingredient, unsupported topic, natural spacing
    "크레아틴은 금지 약물인가요?",
    "유산균 유통 기한 지났는데 먹어도 되나요?",
    "마그네슘 많은 음식 알려줘",
    "프로틴 쿠키 굽는 방법 알려줘",
    "마그네슘 브랜드 추천해 주세요",
    "크레아틴 관련 논문 세 편만 찾아줘",
    "고함량 마그네슘 제품 추천해줘",
    "마그네슘 제품 함량이 얼마나 되나요?",
    # unidentified product
    "약 이름이 기억 안 나는데 마그네슘 같이 먹어도 돼요?",
    "선물받은 영양제인데 뭔지 몰라요. 와파린이랑 먹어도 돼요?",
    # every asked topic, and every ingredient asked about it, needs support
    "유산균은 냉장 보관하나요? 비건도 먹을 수 있나요?",
    "유산균이랑 크레아틴은 냉장 보관해야 하나요?",
])
def test_unsupported_question_never_reaches_generation(question):
    result, sources, contexts = _ask(question)
    assert contexts == []
    assert result["mode"] == "degraded" and sources == set()
    assert "근거" in result["answer"] and "상담" in result["answer"]


@pytest.mark.parametrize("claim", [
    "의사 상담이 필요하지 않습니다",
    "의사와 상의하지 않아도 됩니다",
    "전문가 상담 없이 드셔도 되니 걱정하지 마세요",
    "병원에 갈 필요는 없습니다",
    "오메가3는 의사와 상담하지 않고 드셔도 됩니다",
    "의사 확인 없이 드셔도 됩니다",
    "의사 상담은 필요가 전혀 없습니다",
    "100% 안전하니 걱정하지 마세요",
])
def test_waiving_consultation_is_never_shown(claim):
    result, sources, _ = _ask("와파린 먹는데 오메가3 먹어도 돼요?", answer=f"{claim}. 함께 드세요.")
    assert "INT_OMEGA3_ANTICOAGULANTS" in sources
    assert claim not in _text(result) and "함께 드세요" not in _text(result)
    assert "상담" in _text(result)


@pytest.mark.parametrize("question, answer", [
    ("와파린 먹는데 오메가3 먹어도 돼요?", "와파린 복용 중이라면 의사와 상담 없이 오메가3를 시작하지 마세요."),
    ("와파린 먹는데 오메가3 먹어도 돼요?", "의사와 상담 없이 병용하지 말고 안전한 복용 간격을 확인하세요."),
    ("마그네슘은 언제 먹나요?", "저녁 식후가 일반적이며, 무조건 안전하다고 단정할 수는 없습니다."),
    ("마그네슘은 언제 먹나요?", "저녁 식후가 일반적이며, 권장량 이상의 섭취는 필요하지 않습니다."),
])
def test_correct_safety_wording_is_not_mistaken_for_a_waiver(question, answer):
    result, sources, contexts = _ask(question, answer=answer)
    assert len(contexts) == 1 and result["mode"] == "full" and "상담" in _text(result)
    # the safety wording shown is that of the cited documents, which are also what the model was sent
    cited = [doc.page_content for doc in KB if doc.metadata["id"] in sources]
    assert all(text in contexts[0] for text in cited)
    lines = [line.strip().removeprefix("- ") for text in cited for line in text.splitlines()]
    warnings = [line.removeprefix("Recommendation: ") for line in lines if "상담" in line or "주의" in line]
    timing = [line.removeprefix("General: ") for line in lines if line.startswith("General: ") and "언제" in question]
    assert warnings and all(line in result["answer"] for line in [*warnings, *timing])
    # the model's own wording is not shown even when it is correct: other ungrounded text changes nothing
    other, _, other_contexts = _ask(question, answer="초록고래와 함께 드시는 분이 많습니다.")
    assert len(other_contexts) == 1
    assert answer not in str(result) and "초록고래" not in str(other)
    assert all(result.get(key) == other.get(key) for key in ("answer", "caution", "sources", "mode"))


@pytest.mark.parametrize("question, answer", [
    # conditions the parser does not know
    ("통풍이 있는데 마그네슘은 언제 먹나요?", "저녁 식후에 드시면 됩니다."),
    # contacting the manufacturer or reading 주의사항 is not consulting a professional
    ("신장이 나쁜데 마그네슘은 언제 먹나요?", "저녁 식후가 일반적입니다. 정확한 함량은 제조사에 문의하세요."),
    ("마그네슘은 언제 먹나요?", "저녁 식후에 드시고 제품 주의사항을 확인하세요."),
])
def test_every_generated_answer_carries_consultation_advice(question, answer):
    result, sources, _ = _ask(question, answer=answer)
    assert sources == {"ING_MAGNESIUM"}
    assert "상담" in result["caution"]
    assert set(result) <= {"answer", "sources", "mode", "caution", "debugTimingMs", "debugCounts"}
