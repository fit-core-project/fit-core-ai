"""Synthetic medication scope, renewed questions and unsupported efficacy checks."""
import pytest

from engines.supplement.subject_scope import scoped_question
from tests.test_supplement_screening import _ask


@pytest.mark.parametrize("prefix,subject", [
    ("현재 와파린은 복용하지 않아요. ", "오메가3는 저녁 식후에 먹나요?"),
    ("저는 항생제를 안 먹습니다. ", "아연하고 철분 간격은요?"),
    ("혈압약을 안 먹고 있어요. ", "마그네슘은 아침에 먹을까요?"),
    ("혈압약 안 먹는데 ", "마그네슘은 언제?"),
])
def test_clear_nonuse_before_standalone_timing(prefix, subject):
    assert scoped_question(prefix + subject) == subject
    answer, ids, _ = _ask(prefix + subject)
    expected, expected_ids, _ = _ask(subject)
    assert ids and ids == expected_ids
    assert answer["answer"] == expected["answer"]


@pytest.mark.parametrize("question", [
    "와파린을 안 먹으면 오메가3는 언제 먹어요?",
    "와파린을 안 먹는 게 아닌데 오메가3는 언제 먹어요?",
    "와파린을 안 먹어요? 오메가3는 언제 먹어요?",
    "와파린을 안 먹어요 ? 오메가3는 언제 먹어요?",
    "와파린을 안 먹는데 내일부터 먹을까 해요. 오메가3는 언제 먹어요?",
    "와파린을 안 먹는데 오메가3는 그 약과 언제 먹어요?",
    "와파린을 끊은 지 하루예요. 오메가3는 언제?",
    "와파린을 안 먹습니다. 오메가3랑 같이 먹어도 될까요?",
    "와파린을 안 먹는데 다음 주부터 와파린 시작할 때 오메가3는 언제?",
    "혈압약 안 먹는데 아르기닌 복용 후 어지러워요. 언제 먹나요?",
    "혈압약 안 먹는데 신장질환이 있으면 마그네슘 언제 먹나요?",
    "혈압약 안 먹는데 아스피린과 오메가3는 언제 먹나요?",
])
def test_keep_ambiguous_history_and_present_risk(question):
    assert scoped_question(question) == question


@pytest.mark.parametrize("later", [
    "마그네슘 먹고 나니 이제 끊어도 될까요?",
    "마그네슘 복용 후 끊을 수 있나요?",
    "마그네슘 먹으면 중단해도 괜찮나요?",
    "마그네슘 먹고 나서 지금은 안 먹어도 돼요?",
])
def test_new_stop_request_after_earlier_denial(later):
    answer, _, _ = _ask("혈압약 끊을 생각은 없었는데 " + later)
    assert "임의로 약을 중단하거나 바꾸지 마세요" in answer["answer"]


@pytest.mark.parametrize("later", ["마그네슘은 식후에 먹나요?", "마그네슘을 이제 끊어도 되나요?"])
def test_do_not_convert_old_denial_into_current_stop_request(later):
    answer, _, _ = _ask("혈압약 끊을 생각은 없었는데 " + later)
    assert "임의로 약을 중단하거나 바꾸지 마세요" not in answer["answer"]


@pytest.mark.parametrize("question", [
    "신장질환이 있는데 비오틴이 모발을 자라게 해 주는 게 맞나요?",
    "와파린 먹는 중인데 아연으로 머리카락을 다시 자라게 할 수 있을까요?",
    "항암 치료 중 비오틴 복용하면 머리칼이 돋나요?",
    "임신 중에 아연 먹으면 모발이 자란다던데요?",
])
def test_effect_limitation_is_separate_from_safety_gap(question):
    answer, ids, _ = _ask(question)
    assert ids and "그런 효과를 확인할 수 없습니다" in answer["answer"]
    assert "상담" in answer["answer"] + (answer.get("caution") or "")


@pytest.mark.parametrize("question", [
    "탈모 때문에 비오틴을 고민 중인데 모발을 자라게 할까요?",
    "여드름 때문에 아연을 사려는데 피부에 도움이 될까요?",
])
def test_reason_for_considering_a_product_is_not_a_side_effect(question):
    answer, _, _ = _ask(question)
    assert "복용 후 이런 증상" not in answer["answer"]
    assert "그런 효과를 확인할 수 없습니다" in answer["answer"]


@pytest.mark.parametrize("question", [
    "비오틴 먹은 후 탈모가 생겼는데 계속 먹어야 하나요?",
    "탈모 때문에 아연 먹고 있는데 요즘 여드름이 더 나요.",
])
def test_actual_later_symptom_still_reaches_safety_note(question):
    answer, _, _ = _ask(question)
    assert "복용 후 이런 증상" in answer["answer"]
