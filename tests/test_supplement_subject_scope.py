from __future__ import annotations

import pytest

from engines.supplement.subject_scope import scoped_question

QUESTION = "마그네슘은 언제 먹는 게 좋나요?"

EXCLUSIONS = [
    "아, 밀크씨슬은 물어보는 거 아니에요",
    "밀크씨슬은 물어보는 거 아니에요",
    "아연은 끊은 지 오래예요",
    "철분은 부모님 드실 거라 나중에 물을게요",
    "콜라겐은 동생 줬어요",
    "단백질 보충제는 안 먹으니까 신경 안 쓰셔도 돼요",
    "프로틴은 지난번에 답을 들었으니 빼고요",
    "실리마린은 아내가 먹는 거고 제 질문은 따로 있어요",
    "멜라토닌을 사려다 말았어요",
    "글루타민은 이제 안 먹어요",
    # the same rules with other supplements and wordings
    "루테인은 궁금한 게 아닙니다",
    "비오틴은 끊은 지 3개월 됐어요",
    "엽산은 언니한테 줬어요",
    "유산균은 남편이 먹는 거예요",
    "크레아틴은 요즘 안 먹고 있어요",
    "아르기닌은 복용 안 해요",
    "테아닌은 나중에 물어볼게요",
    "아연이랑 철분은 이제 안 먹어요",
    "오메가3는 살까 하다가 안 샀어요",
    "그리고 셀레늄은 예전에 끊었어요",
]


@pytest.mark.parametrize("clause", EXCLUSIONS)
def test_excluded_clause_is_removed_before_the_question(clause):
    assert scoped_question(f"{clause}. {QUESTION}") == QUESTION
    assert scoped_question(f"{clause} {QUESTION}") == QUESTION


@pytest.mark.parametrize("clause", EXCLUSIONS)
def test_excluded_clause_is_removed_after_the_question(clause):
    assert scoped_question(f"{QUESTION} {clause}.") == QUESTION
    assert scoped_question(f"{QUESTION} {clause}") == QUESTION


@pytest.mark.parametrize("clause", EXCLUSIONS)
def test_exclusion_without_a_remaining_subject_cannot_start_a_recommendation(clause):
    assert scoped_question(clause) == ""


@pytest.mark.parametrize("question, expected", [
    ("임신 중인데 글루타민은 이제 안 먹어요. 마그네슘 먹어도 되나요?", "임신 중인데 마그네슘 먹어도 되나요?"),
    ("와파린 먹고 있어요. 콜라겐은 동생 줬어요. 오메가3 먹어도 되나요?", "와파린 먹고 있어요. 오메가3 먹어도 되나요?"),
    ("신장질환은 없어요. 아연은 끊은 지 오래예요. 크레아틴 먹어도 되나요?", "신장질환은 없어요. 크레아틴 먹어도 되나요?"),
    ("아연은 안 먹고, 마그네슘은 언제 먹나요?", "마그네슘은 언제 먹나요?"),
    ("아연은 이제 안 먹어요. 콜라겐은 동생 줬어요. 마그네슘은 언제 먹나요?", "마그네슘은 언제 먹나요?"),
    ("마그네슘 먹고 있어요. 글루타민은 이제 안 먹어요. 언제 먹는 게 좋나요?", "마그네슘 먹고 있어요. 언제 먹는 게 좋나요?"),
    ("마그네슘 먹으면 설사해요. 아연은 이제 안 먹어요.", "마그네슘 먹으면 설사해요."),
    ("마그네슘은 언제 먹나요?\n아연은 이제 안 먹어요\n임신 중이에요", "마그네슘은 언제 먹나요?\n임신 중이에요"),
])
def test_everything_else_is_preserved(question, expected):
    assert scoped_question(question) == expected


@pytest.mark.parametrize("question", [
    "",
    QUESTION,
    # stopped because of a symptom
    "아연은 속이 쓰려서 끊었어요. 마그네슘 먹어도 되나요?",
    "속이 쓰려서 아연은 끊었어요. 마그네슘 먹어도 되나요?",
    "아연은 끊었어요. 속이 너무 쓰렸거든요. 마그네슘 먹어도 되나요?",
    "아연은 끊었는데 설사가 계속돼요. 마그네슘 먹어도 되나요?",
    "밀크씨슬은 물어보는 거 아니에요. 알레르기가 있어요. 마그네슘 먹어도 되나요?",
    # a condition is the reason
    "철분은 당뇨라서 안 먹어요. 마그네슘 먹어도 되나요?",
    "철분은 임신한 아내가 먹는 거예요. 마그네슘 먹어도 되나요?",
    # conditions and medicines
    "신장질환은 없어요. 크레아틴 먹어도 되나요?",
    "임신은 아니에요. 비타민A 먹어도 되나요?",
    "혈압약 먹고 있는데 마그네슘 먹어도 되나요?",
    "와파린은 끊은 지 오래예요. 오메가3 먹어도 되나요?",
    "와파린이랑 아연은 이제 안 먹어요. 마그네슘 먹어도 되나요?",
    "와파린, 아연은 이제 안 먹어요. 마그네슘 먹어도 되나요?",
    # the clause is what the question is about
    "철분은 요즘 안 먹는데 다시 먹어도 되나요?",
    "아연은 안 먹어도 되나요?",
    "철분은 궁금하지 않아요. 토했는데 칼슘 계속 먹어도 되나요?",
    "아연은 안 먹으면 안 되나요?",
    "아연은 이제 안 먹어요?",
    "아연은 끊을까요?",
    "멜라토닌을 사려다 말았어요. 먹어도 될까요?",
    "마그네슘 먹고 있어요. 아연은 끊었어요. 다시 먹어도 되나요?",
    "아연은 이제 안 먹어요. 아연이 꼭 필요한가요? 마그네슘은요?",
    "콜라겐은 동생이 줬어요. 언제 먹는 게 좋나요?",
    # asked for a relative
    "어머니가 와파린을 드시는데 오메가3 드셔도 되나요?",
    "철분은 엄마가 드시는 건데 칼슘이랑 같이 드셔도 되나요?",
    "철분은 엄마가 드실 거예요. 혈압약도 드세요. 괜찮을까요?",
    "콜라겐은 동생 줬어요. 동생이 먹어도 되나요?",
])
def test_kept_as_written(question):
    assert scoped_question(question) == question


def test_topic_preface_does_not_transfer_the_previous_persons_ingredient():
    text = "콜라겐은 동생 줬어요. 저는 이게 궁금해요. 비타민B군은요?"
    assert scoped_question(text) == "저는 이게 궁금해요. 비타민B군은요?"


def test_followup_does_not_resurrect_an_excluded_ingredient():
    from types import SimpleNamespace
    from engines.supplement_history import resolve_follow_up_question

    history = [SimpleNamespace(role="user", content="아연은 끊은 지 오래예요. 마그네슘은 언제 먹죠?")]
    followup = resolve_follow_up_question("공복에는요?", history)
    assert "마그네슘" in followup and "아연" not in followup
