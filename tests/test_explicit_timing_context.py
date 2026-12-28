"""An explicit timing cue picks the same profile line however it is spaced, and an excluded cue picks none.

The records are synthetic: every field is a neutral marker, so a sentence can only come from the field that holds it.
"""
from __future__ import annotations

import json

import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response
from engines.supplement.supplement_engine import SupplementRAGEngine
from tests import test_document_multi_cue as multi
from tests import test_supplement_source_bound as bound
from tests.test_supplement_local_documents import FLAG, outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import _text


MAGNESIUM = multi.MAGNESIUM
FOOD, ACTIVE, BED = "with_food", "exercise_related", "before_bed"


def _assert_quotes(question: str, keys: tuple[str, ...]) -> None:
    """The general line, the lines of `keys`, and every spacing and caution line: nothing missing, nothing else."""
    lines = multi._sections(multi._answer(question, MAGNESIUM))["마그네슘"]
    assert sorted(lines) == multi._expected(MAGNESIUM, keys)


# ---------- spelling ----------

@pytest.mark.parametrize("cue, key", [
    ("자기 전", BED), ("자기전", BED), ("자기  전", BED), ("자기 직전", BED), ("자기 30분 전", BED), ("잠자기 전", BED),
    ("취침 전", BED), ("취침전", BED), ("취침 직전", BED), ("취침 1시간 전", BED), ("취침 한 시간 전", BED),
    ("공복", FOOD), ("빈속", FOOD), ("빈 속", FOOD),
    ("식후", FOOD), ("식 후", FOOD), ("식전", FOOD), ("식 전", FOOD),
])
def test_a_cue_picks_its_line_however_it_is_spaced(cue, key):
    _assert_quotes(f"마그네슘은 {cue}에 먹나요?", (key,))


@pytest.mark.parametrize("question", [
    "갑자기 전보다 피곤한데 마그네슘은 언제 먹나요?",
    "헤모글로빈 속 성분이 궁금한데 마그네슘은 언제 먹나요?",
    "취침약 먹는데 마그네슘은 언제 먹나요?",
])
def test_a_lookalike_is_not_a_cue(question):
    _assert_quotes(question, ())


# ---------- exclusion ----------

@pytest.mark.parametrize("asked, keys", [
    ("식후 말고 자기 전에 먹나요?", (BED,)),
    ("식후말고 자기전에 먹나요?", (BED,)),
    ("식 후 말고 취침 전에 먹나요?", (BED,)),
    ("식후에 먹지 말고 취침 전에 먹나요?", (BED,)),
    ("식후 대신 자기 전에 먹나요?", (BED,)),
    ("식후가 아니라 운동 후에 먹나요?", (ACTIVE,)),
    ("식후나 운동 후 말고 자기 전에 먹나요?", (BED,)),
    ("저녁 식후 말고 운동 후에 먹나요?", (ACTIVE,)),
    ("운동 후 말고 식후에 먹나요?", (FOOD,)),
    ("자기 전 말고 식후에 먹나요?", (FOOD,)),
    ("잠자기 전 말고 식후에 먹나요?", (FOOD,)),
    ("빈속 말고 자기 전에 먹나요?", (BED,)),
    ("공복 말고 식후에 먹나요?", (FOOD,)),  # both are about meals: the one still asked about keeps the line
    ("식후 말고 언제 먹나요?", ()),
])
def test_an_excluded_cue_picks_no_line(asked, keys):
    _assert_quotes(f"마그네슘은 {asked}", keys)


@pytest.mark.parametrize("asked, keys", [
    ("식후 말고도 자기 전에 먹나요?", (FOOD, BED)),  # "as well as"
    ("식후 말고는 안 되나요?", (FOOD,)),  # "only after a meal?"
    ("식후가 아니라도 되나요?", (FOOD,)),  # "even if not after a meal"
    ("식후가 아닌가요?", (FOOD,)),
    ("운동 전 말고 후에 먹나요?", (ACTIVE,)),  # still about exercise: "후" leans on the excluded word
    ("자기 직전 말고 1시간 전에 먹나요?", (BED,)),
    ("식사 직후 말고 한 시간 뒤에 먹나요?", (FOOD,)),
    ("식후에 먹나요, 식후 말고 자기 전에 먹나요?", (FOOD, BED)),  # asked about once, excluded once
])
def test_a_context_still_asked_about_keeps_its_line(asked, keys):
    _assert_quotes(f"마그네슘은 {asked}", keys)


# ---------- warnings ----------

def test_an_excluded_cue_leaves_the_rule_first_and_in_full():
    answer = multi._answer("갑상선약 먹는데 마그네슘은 식후 말고 취침 전에 언제 먹나요?", MAGNESIUM, multi.RULE)
    before, _, after = answer.partition("마그네슘: ")
    assert all(multi.RULE[key] in before for key in ("mechanism", "recommendation", "spacing_guidance"))
    assert sorted(bound._sentences(after)) == multi._expected(MAGNESIUM, (BED,))


def _fallback_lines(question: str, *cautions: str) -> list[str]:
    record = {**MAGNESIUM, "cautions": list(cautions)}
    composed = compose_supplement_response(question, parse_supplement_query(question), None, None, [multi._doc(record)])
    assert composed.used_kb_fallback
    return bound._sentences(composed.answer)


@pytest.mark.parametrize("cue", ["", "취침 전에 ", "자기전에 ", "빈속에 "])
def test_a_recognised_cue_costs_no_warning_in_the_fallback(cue):
    meal, first, second = "가람 유의 문구 공복.", "가람 유의 문구 임신 하나.", "가람 유의 문구 임신 둘."
    lines = _fallback_lines(f"임신 중인데 마그네슘은 {cue}언제 먹나요?", meal, first, second)
    assert first in lines and second in lines


def test_an_excluded_cue_costs_no_warning_in_the_fallback():
    meal, other = "가람 유의 문구 공복.", "가람 유의 문구 위장."
    lines = _fallback_lines("마그네슘은 식후 말고 자기 전에 먹나요?", meal, other)
    assert meal in lines and other in lines
    assert MAGNESIUM["timing"][BED] in lines and MAGNESIUM["timing"][FOOD] not in lines


# ---------- through the engine, in both modes ----------

@pytest.mark.parametrize("flag", ["true", "false"])
@pytest.mark.parametrize("asked, key", [("식후 말고 취침 전에", BED), ("자기전에", BED), ("자기 전 말고 빈속에", FOOD)])
def test_the_engine_quotes_only_the_context_asked_about(asked, key, flag, outside, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "supplement_ingredient_profiles.json").write_text(
        json.dumps([MAGNESIUM], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(FLAG, flag)
    result = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(f"마그네슘은 {asked} 먹나요?")
    assert result["mode"] == "full"
    lines = bound._sentences(result["answer"].replace("마그네슘: ", ""))
    assert MAGNESIUM["timing"]["general"] in lines and MAGNESIUM["timing"][key] in lines
    for other in {FOOD, ACTIVE, BED} - {key}:
        assert MAGNESIUM["timing"][other] not in _text(result)
    for warning in [*MAGNESIUM["spacing"], *MAGNESIUM["cautions"]]:
        assert warning in _text(result)
