"""A risk rule cannot supply the common uses of a profile missing from the response."""
from types import SimpleNamespace

import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response, document_answer
from engines.supplement_history import resolve_follow_up_question
from tests.test_supplement_screening import _ask, _curated_docs
from tests.test_supplement_source_bound import _record


@pytest.mark.parametrize(("question", "missing"), [
    ("신장질환이 있어요. 마그네슘은 무슨 용도인가요?", "용도에 대한 자료가 없습니다"),
    ("신장질환이 있어요. 마그네슘이 근육에 효과가 있나요?", "확인할 수 없"),
])
def test_only_the_selected_safety_rule_is_available(question, missing):
    # The installed KB also has an ingredient profile. It is deliberately NOT selected.
    docs = [d for d in _curated_docs() if d.metadata["id"] == "SAFE_KIDNEY_MAGNESIUM"]
    parsed = parse_supplement_query(question)
    result = compose_supplement_response(
        question=question, parsed_query=parsed, selected_docs=docs, source_bound=True,
        generated_answer=document_answer(question, parsed, docs), generated_caution=None,
    )
    assert missing in result.answer
    assert "근육 기능과 에너지 대사 보조" not in result.answer
    assert "신장 기능" in result.answer and "상담" in result.answer + (result.caution or "")


@pytest.mark.parametrize(("prior", "followup", "profile_id"), [
    ("비타민D를 챙길까 합니다.", "이건 뼈 건강을 위해 쓰이는 성분인가요?", "ING_VITAMIN_D"),
    ("테아닌 물어볼게요.", "왜 사람들이 이걸 찾나요?", "ING_THEANINE"),
    ("비타민B군에 대해 궁금해요.", "어떤 대사에 필요한가요?", "ING_VITAMIN_B"),
    ("프로틴을 샀어요.", "운동하는 사람들은 이걸 왜 찾는 거죠?", "ING_PROTEIN"),
])
def test_new_followups_quote_the_selected_profile(prior, followup, profile_id):
    history = [SimpleNamespace(role="user", content=prior),
               SimpleNamespace(role="assistant", content="콜라겐을 말씀하셨나요?")]
    question = resolve_follow_up_question(followup, history)
    result, sources, _ = _ask(question, answer="콜라겐이 모든 증상을 치료합니다.")
    assert profile_id in sources and "ING_COLLAGEN" not in sources
    assert all(use in result["answer"] for use in _record(profile_id)["common_uses"])
    assert "모든 증상을 치료" not in result["answer"]


def test_unrelated_use_is_not_attached_to_the_drug_warning():
    result, sources, _ = _ask("와파린을 먹는 중인데 오메가3는 주의점이 뭔가요? 따로 비오틴은 어떤 대사에 필요한가요?")
    assert {"ING_BIOTIN", "INT_OMEGA3_ANTICOAGULANTS"} <= sources
    assert "출혈" in result["answer"]
    assert "에너지 대사" in result["answer"]
    assert "일반적인 지방산 보충" not in result["answer"]


def test_urgent_symptom_takes_precedence_over_purpose():
    result, _, _ = _ask("아르기닌을 먹고 숨쉬기 힘들어요. 운동하는 사람이 왜 이걸 찾나요?")
    assert "119" in result["answer"].split(".")[0]
    assert "문서상 용도" not in result["answer"]


@pytest.mark.parametrize("question", [
    "콜라겐이 골절 치료에 쓰이는 성분인가요?",
    "비오틴은 어떤 영양소야? 탈모를 고칠 수 있나?",
    "칼슘은 골다공증 치료약을 대신해도 되는 용도예요?",
    "크레아틴이 수면제 대용으로도 쓰이는 성분인가요?",
])
def test_common_use_is_not_proof_of_treatment_or_drug_replacement(question):
    result, sources, _ = _ask(question)
    assert sources
    assert "없" in result["answer"].split(".")[0]
    assert "상담" in result["answer"] + (result.get("caution") or "")


def test_treatment_history_is_not_itself_a_request_for_a_cure():
    result, _, _ = _ask("빈혈 치료 중인데 철분제를 커피랑 같이 먹어도 돼요?")
    assert "그런 효과" not in result["answer"]
    assert "약을 대체" not in result["answer"]
    assert "흡수" in result["answer"]


@pytest.mark.parametrize(("question", "profile_id", "category", "label", "false_label"), [
    ("오메가3가 아미노산의 일종인가요?", "ING_OMEGA3", "fatty_acid", "지방산", "아미노산"),
    ("비오틴은 지방산의 일종이야?", "ING_BIOTIN", "vitamin", "비타민", "지방산"),
    ("글루타민은 비타민의 일종이에요?", "ING_GLUTAMINE", "amino_acid", "아미노산", "비타민"),
])
def test_a_suggested_category_is_not_evidence(question, profile_id, category, label, false_label):
    result, sources, _ = _ask(question)
    assert profile_id in sources and _record(profile_id)["category"] == category
    assert f"문서상 분류는 {label}입니다." in result["answer"]
    assert false_label not in result["answer"]


def test_an_application_category_is_not_a_chemical_class():
    result, _, _ = _ask("멜라토닌은 미네랄의 일종인가요?")
    assert "성분 유형을 확인할 수 없" in result["answer"]
    assert "문서상 분류는" not in result["answer"]


def test_nutrient_deficiency_is_not_a_question_on_ingredient_class():
    result, _, _ = _ask("아연을 과량 복용하면 어떤 미네랄 부족이 발생할 수 있나요?")
    assert "구리 결핍" in result["answer"] and "문서상 분류" not in result["answer"]


def test_already_prescribed_alternative_is_background():
    result, _, _ = _ask("수면제 대신 멜라토닌을 처방받았어요. 운전해도 되나요?")
    assert "약을 대체" not in result["answer"]
    assert "운전" in result["answer"]


@pytest.mark.parametrize("question", [
    "철분은 언제 먹나요? 빈혈에 효과가 확실해요?",
    "칼슘은 어떤 영양소예요? 뼈에 효과가 입증됐나요?",
    "비오틴은 식후에 먹어요? 탈모에 효능이 입증됐나요?",
    "와파린이랑 오메가3 주의점은? 심장에 무조건 효과 있죠?",
])
def test_timing_or_pairing_does_not_certify_an_outcome(question):
    result, _, _ = _ask(question)
    assert "없" in result["answer"].split(".")[0]


@pytest.mark.parametrize("question", [
    "혈압약 대신 마그네슘을 먹으면 처방받은 약은 끊어도 돼요?",
    "수면제 대신 멜라토닌을 처방받았어요. 혈압약도 끊어도 되나요?",
    "와파린 대신 오메가3를 먹어도 될까요?",
    "와파린을 중단하고 오메가3만 먹어도 될까요?",
    "와파린 을 끊고 오메가3만 먹어도 돼요?",
    "마그네슘 먹으면 처방약은 이제 안 먹어도 되나요?",
    "처방약을 끊으면 안 되나요? 마그네슘으로 바꾸고 싶어요.",
])
def test_medication_change_needs_a_dedicated_limit(question):
    result, sources, _ = _ask(question)
    assert "약을 대체" in result["answer"] and "중단" in result["answer"]
    assert "임의로 약을 중단하거나 바꾸지 마세요" in result["answer"]
    assert "상담" in result["answer"] + (result.get("caution") or "")
    if "와파린" in question:
        assert "INT_OMEGA3_ANTICOAGULANTS" in sources and "출혈" in result["answer"]


@pytest.mark.parametrize("question", [
    "혈압약을 대체할 생각은 없어요. 마그네슘 식후에 먹나요?",
    "혈압약을 끊을 생각은 없어요. 마그네슘은 언제 먹나요?",
    "혈압약을 끊는 게 아니고 마그네슘을 더하려고요.",
    "저녁에 먹는 오메가3를 혈압약 대신 먹는 건 아닙니다.",
    "와파린은 끊지 않고 오메가3랑 같이 먹을 건데요.",
    "항생제는 어제 끊었어요. 유산균은 언제 먹나요?",
    "혈압약을 중단하지 않을 거예요. 마그네슘은 저녁에 먹나요?",
    "수면제 대신 멜라토닌을 처방받은 뒤에 운전해도 돼요?",
    "오메가3는 언제 먹나요? 와파린 대신 먹는 게 아니에요.",
    "처방약 대신이 아니라 같이 먹는 거예요. 마그네슘도 괜찮나요?",
    "아침 대신 저녁에 혈압약과 마그네슘을 먹어도 되나요?",
])
def test_medication_history_or_denial_is_not_a_request_to_stop(question):
    result, sources, _ = _ask(question)
    assert sources and "약을 대체" not in result["answer"]


@pytest.mark.parametrize("question", [
    "마그네슘은 언제 먹나요? 불면증에 효과가 정말 확실해요?",
    "철분은 식후에 먹어요? 빈혈에 효과가 진짜로 입증됐나요?",
    "칼슘은 저녁에 먹나요? 효과가 과학적으로 증명된 건가요?",
    "마그네슘은 식후에 먹나요? 효과가 정말 확실하지 않나요?",
    "비오틴은 아침에 먹나요? 효능이 임상적으로 입증됐나요?",
])
def test_qualified_efficacy_claim_survives_timing_intent(question):
    result, _, _ = _ask(question)
    assert "없" in result["answer"].split(".")[0]


@pytest.mark.parametrize("question", [
    "마그네슘은 예전에는 효과가 정말 확실했어요. 지금은 언제 먹죠?",
    "철분 효과가 확실한지 묻는 게 아니라 언제 먹는지 궁금합니다.",
    "커피와 함께 먹으면 철분 효과가 정말 떨어지나요?",
    "마그네슘은 식후에 먹는 게 확실히 나은가요?",
])
def test_timing_history_or_disclaimed_efficacy_is_not_a_claim(question):
    result, sources, _ = _ask(question)
    assert sources and "그런 효과" not in result["answer"]
    assert "직접 확인한 근거" not in result["answer"]


def test_contracted_question_ending_keeps_the_selected_class():
    result, sources, _ = _ask("비오틴은 어떤 종류의 영양소예요?")
    assert "ING_BIOTIN" in sources and "문서상 분류는 비타민입니다." in result["answer"]
