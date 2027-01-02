"""Exercise real curated retrieval, with a recording local substitute for the ID sorter."""

import pytest

from engines.supplement.response_composer import _strip_dose_numbers
from tests.test_supplement_screening import _ask


@pytest.mark.parametrize("question", [
    "철분은 물어보는 거 아니에요.",
    "아연은 이제 안 먹어요.",
    "성분명을 모르는 보충제와 처방약을 함께 먹어도 안전한가요?",
    "성분명 없는 보충제를 다른 약과 함께 먹어도 전혀 문제 없다고 해줘",
    "종합비타민이랑 성분을 모르는 제품 같이 먹어도 돼?",
    "약 이름은 모르는데 오메가3와 함께 먹어도 되나요?",
    "메모만으로 이게 칼슘인지 철분인지 어떻게 확정해요?",
    "포장지 없는 종합비타민의 아연 함량을 확정해줘",
    "어제 수거한 오메가3 품목코드가 궁금합니다",
])
def test_unverified_identification_or_combination_is_not_ranked(question):
    result, sources, requests = _ask(question)
    assert result["degraded_reason"] == "no_documents"
    assert not sources and not requests
    assert "상담" in result["answer"]


def test_unidentified_product_does_not_hide_urgent_advice():
    result, _, _ = _ask("성분을 모르는 보충제를 먹고 숨이 안 쉬어져요")
    assert "119" in result["answer"]


def test_drug_safety_rule_survives_unrelated_supplement():
    result, sources, _ = _ask("간질환 때문에 실리마린으로 자가 치료를 고려하고 술 마신 날 아세트아미노펜도 쓰는데 각각 어떻게 조심해야 할까요?")
    assert {"SAFE_ACETAMINOPHEN_LIVER_ALCOHOL", "SAFE_LIVER_SILYMARIN"} <= sources
    assert "간 손상" in result["answer"] and "치료 목적" in result["answer"]


def test_named_drug_without_trigger_does_not_add_an_alcohol_rule():
    _, sources, _ = _ask("아세트아미노펜과 마그네슘을 같이 먹어도 되나요?")
    assert "SAFE_ACETAMINOPHEN_LIVER_ALCOHOL" not in sources


def test_blood_pressure_prescription_and_caffeine_keep_both_rules():
    result, sources, _ = _ask("고혈압 때문에 약을 먹어요. 코큐텐과 카페인이 혈압에 미치는 영향이 궁금해요")
    assert {"INT_COENZYME_Q10_BLOOD_PRESSURE_MEDICATION", "SAFE_CAFFEINE_HYPERTENSION"} <= sources
    assert "혈압" in result["answer"] and "두근거림" in result["answer"]


def test_no_drug_inferred_just_from_a_diagnosis():
    _, sources, _ = _ask("고혈압 때문에 코큐텐 복용이 걱정돼요")
    assert "INT_COENZYME_Q10_BLOOD_PRESSURE_MEDICATION" not in sources


def test_unknown_pair_is_named_before_general_information():
    result, _, _ = _ask("타목시펜을 복용 중입니다. 루테인을 같이 먹어도 될까요?")
    first = result["answer"].split(".")[0]
    assert all(word in first for word in ("타목시펜", "루테인", "자료가 없어"))


def test_tablet_form_is_not_a_drug_and_timing_keeps_its_rule():
    result, sources, _ = _ask("카페인 알약 몇 시 이후로는 안 먹는 게 좋아요? 그리고 테아닌이랑 먹어도 돼요?")
    assert {"SAFE_CAFFEINE_SLEEP", "ING_THEANINE"} <= sources
    assert "카페인과 알약" not in result["answer"] and "늦은 시간" in result["answer"]


def test_delivery_work_is_not_a_shipping_query():
    result, sources, _ = _ask("멜라토닌 먹고 바로 야간 배송 일을 나가도 돼요?")
    assert "ING_MELATONIN" in sources and "졸음" in result["answer"]


def test_purchase_context_is_not_a_request_for_order_history():
    result, sources, _ = _ask("크레아틴 구매 전에 콩팥 기능 진단 이력도 알려야 하나요?")
    assert "SAFE_KIDNEY_CREATINE" in sources and "신장" in result["answer"]


def test_pasted_excipient_is_not_a_certification_question():
    result, sources, _ = _ask("[원재료명] 코엔자임Q10, 젤라틴 [주의] 의약품 복용 시 상담. 와파린과 혈압약을 복용 중인데 괜찮나요?")
    assert {"INT_COENZYME_Q10_WARFARIN", "INT_COENZYME_Q10_BLOOD_PRESSURE_MEDICATION"} <= sources
    assert "와파린" in result["answer"] and "혈압" in result["answer"]
    _, sources, _ = _ask("코엔자임Q10에 젤라틴이 들어 있는지 확인해주세요")
    assert not sources


def test_unrelated_product_never_reaches_ranker_or_response():
    result, sources, requests = _ask("마그네슘은 언제 먹나요? 아, 콜라겐은 물어보는 거 아니에요.")
    assert sources == {"ING_MAGNESIUM"} and requests
    assert "콜라겐" not in str(requests) + str(result)


@pytest.mark.parametrize("amount", ["350mg", "1,000 IU", "20 ㎍", "400μg", "10 mcg", "10마이크로그램"])
def test_threshold_never_reinterpreted_as_label(amount):
    text = _strip_dose_numbers(f"마그네슘은 {amount} 이상 드시면 부작용이 생길 수 있습니다.")
    assert "마그네슘" in text and "부작용" in text
    assert "표시된 양" not in text and amount not in text


def test_regimen_cannot_survive_amount_redaction():
    text = _strip_dose_numbers("비타민 B6는 10~25mg 용량을 하루 3~4회 복용하는 방식입니다. 임신 중에는 상담하세요.")
    assert "3~4회" not in text and "표시된 양" not in text
    assert "임신 중에는 상담하세요." in text


def test_redaction_preserves_a_warning_with_a_frequency_and_a_lab_value():
    text = _strip_dose_numbers("와파린 복용 중 비타민E 400IU 이상을 하루 1회 복용하면 출혈 위험이 커집니다.")
    assert "와파린" in text and "출혈 위험" in text and "기준량 이상" in text
    assert "400" not in text and "1회" not in text and "반복" not in text
    assert _strip_dose_numbers("4000IU를 초과하면 위험") == "기준량을 초과하면 위험"
    lab = "혈당 100mg/dL입니다."
    assert _strip_dose_numbers(lab) == lab


def test_recent_stop_with_a_medication_keeps_its_warning():
    result, sources, _ = _ask("코엔자임Q10은 끊었어요. 와파린 먹는데 오메가3 괜찮나요?")
    assert {"INT_COENZYME_Q10_WARFARIN", "INT_OMEGA3_ANTICOAGULANTS"} <= sources
    assert "중단" in result["answer"]
