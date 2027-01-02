"""Dose-number removal must replace the number only: real text, cautions and evidence stay readable.

All responses below are synthetic. Exact comparisons also prove that nothing is added to the text.
"""

import ast
import unicodedata
from pathlib import Path

import pytest

from engines.supplement import response_composer
from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response

AMOUNT = "제품에 표시된 양"
TIMING_QUESTION = "마그네슘은 언제 먹는 게 좋아?"


class Doc:
    def __init__(self, doc_id, source, page_content):
        self.metadata = {"id": doc_id, "source": source}
        self.page_content = page_content


def _compose(answer, *, caution=None, docs=(), question=TIMING_QUESTION):
    result = compose_supplement_response(
        question=question,
        parsed_query=parse_supplement_query(question),
        generated_answer=answer,
        generated_caution=caution,
        selected_docs=list(docs),
    )
    assert _control_chars(result.answer) == []
    assert _control_chars(result.caution or "") == []
    return result


def _control_chars(text):
    return [hex(ord(ch)) for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\r\t"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("마그네슘은 하루 300mg, 400mg 제품이 있어 라벨을 확인하세요.", f"마그네슘은 {AMOUNT} 제품이 있어 라벨을 확인하세요."),
        ("마그네슘은 100mg, 200mg, 300mg 제품이 있습니다.", f"마그네슘은 {AMOUNT} 제품이 있습니다."),
    ],
)
def test_repeated_amounts_collapse_to_one_readable_phrase(raw, expected):
    assert _compose(raw).answer == expected


@pytest.mark.parametrize("amount", ["300mg~400mg", "300 mg ~ 400 mg", "300mg∼400mg", "300mg-400mg"])
def test_range_with_a_unit_on_both_sides_collapses(amount):
    assert _compose(f"마그네슘은 {amount} 제품이 있습니다.").answer == f"마그네슘은 {AMOUNT} 제품이 있습니다."


@pytest.mark.parametrize(
    ("name", "amount"),
    [("오메가3", "1000mg"), ("비타민D3", "1000 IU"), ("비타민B12", "500mcg"), ("코엔자임Q10", "100~200mg")],
)
def test_digit_in_an_ingredient_name_is_not_part_of_the_amount(name, amount):
    assert _compose(f"{name} {amount} 제품은 라벨을 확인하세요.").answer == f"{name} {AMOUNT} 제품은 라벨을 확인하세요."


def test_caution_keeps_its_warning_after_repeated_amounts():
    result = _compose(
        "마그네슘은 식후에 드시는 방식이 무난합니다.",
        caution="마그네슘은 하루 350mg 이상, 500mg 이상 드시면 설사가 생길 수 있어 주의하세요.",
    )
    assert "설사가 생길 수 있어 주의하세요" in result.caution
    assert "기준량 이상" in result.caution and AMOUNT not in result.caution


def test_lower_and_upper_bounds_are_not_replaced_by_a_label_dose():
    result = _compose("마그네슘은 300mg 이상, 400mg 이하로 표시되기도 합니다.")
    assert "이상" in result.answer and "이하" in result.answer
    assert AMOUNT not in result.answer


def test_risk_answer_keeps_ingredient_bleeding_risk_and_consultation():
    result = _compose(
        "오메가3 1000mg, 2000mg 제품은 와파린과 함께 드시면 출혈 위험이 커질 수 있어 의사와 상담하세요.",
        question="와파린 먹는데 오메가3 먹어도 돼?",
    )
    assert f"오메가3 {AMOUNT} 제품은 와파린과 함께 드시면 출혈 위험이 커질 수 있어 의사와 상담하세요." in result.answer
    assert "상담" in result.caution


def test_evidence_text_survives_in_kb_fallback():
    doc = Doc(
        "ING_MAGNESIUM",
        "ingredient_profile",
        "\n".join(
            [
                "[Ingredient profile]",
                "ID: ING_MAGNESIUM",
                "Name: 마그네슘",
                "Timing:",
                "  - General: 300mg, 400mg 제품 모두 식후 복용이 무난합니다.",
                "Cautions:",
                "  - 신장질환이 있으면 전문가 상담이 필요합니다.",
            ]
        ),
    )
    result = _compose("{}", docs=[doc])
    assert result.used_kb_fallback is True
    assert result.answer == f"{AMOUNT} 제품 모두 식후 복용이 무난합니다."
    assert result.caution == "신장질환이 있으면 전문가 상담이 필요합니다."


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # amounts of different ingredients are not duplicates of each other
        ("마그네슘 300mg, 아연 10mg 제품입니다.", f"마그네슘 {AMOUNT}, 아연 {AMOUNT} 제품입니다."),
        ("마그네슘은 하루 300~400mg 제품이 있습니다.", f"마그네슘은 {AMOUNT} 제품이 있습니다."),
        ("마그네슘 300-mg 제품입니다.", f"마그네슘 {AMOUNT} 제품입니다."),
        ("비타민C500mg 제품입니다.", f"비타민C{AMOUNT} 제품입니다."),
        # list items stay separate items
        ("제품 예시\n- 300mg\n- 400mg", f"제품 예시\n- {AMOUNT}\n- {AMOUNT}"),
        ("마그네슘은 항생제와 2시간 간격을 두세요.", "마그네슘은 항생제와 2시간 간격을 두세요."),
    ],
)
def test_behaviour_that_must_not_change(raw, expected):
    assert _compose(raw).answer == expected


def test_composer_string_literals_have_no_control_characters():
    # such a byte is invisible in editors and diffs, so guard every string the module can emit
    tree = ast.parse(Path(response_composer.__file__).read_text(encoding="utf-8"))
    literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    assert [text for text in literals if _control_chars(text)] == []
