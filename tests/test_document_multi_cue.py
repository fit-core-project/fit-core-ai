"""Several timing contexts in one question: each one the profile documents is quoted, under its own ingredient.

The records are synthetic: every field is a neutral marker, so a sentence can only come from the field that holds it.
"""
from __future__ import annotations

import json
import re

import pytest

from engines.supplement.kb_documents import (
    format_ingredient_profile_text,
    format_interaction_rule_text,
    ingredient_profile_metadata,
    interaction_rule_metadata,
)
from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response, document_answer
from engines.supplement.supplement_engine import SupplementRAGEngine
from tests import test_supplement_source_bound as bound
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_llm_first_policy import Doc
from tests.test_supplement_local_documents import FLAG, outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import _text


ASKED_AS = {"with_food": "식후", "exercise_related": "운동 후", "before_bed": "자기 전"}
SEVERAL = [
    ("with_food", "exercise_related"),
    ("with_food", "before_bed"),
    ("exercise_related", "before_bed"),
    ("with_food", "exercise_related", "before_bed"),
]


def _profile(record_id: str, name: str, mark: str, **timing) -> dict:
    return {
        "id": record_id, "type": "ingredient_profile", "name": name,
        "timing": {"general": f"{mark} 기본 문구.", "with_food": f"{mark} 식사 문구.",
                   "before_bed": f"{mark} 취침 문구.", "exercise_related": f"{mark} 활동 문구.", **timing},
        "spacing": [f"{mark} 분리 문구."],
        "cautions": [f"{mark} 유의 문구 갑상선.", f"{mark} 유의 문구 기타."],
    }


MAGNESIUM = _profile("ING_MAGNESIUM", "마그네슘", "가람")
CREATINE = _profile("ING_CREATINE", "크레아틴", "나루")
RULE = {
    "id": "INT_SYNTHETIC", "type": "interaction_rule",
    "entity_a": {"label": "마그네슘", "canonical": "magnesium", "type": "supplement_ingredient"},
    "entity_b": {"label": "갑상선약", "canonical": "thyroid medication", "type": "drug_or_drug_class"},
    "mechanism": "다솜 기전 문구.", "recommendation": "다솜 권고 문구.", "spacing_guidance": "다솜 분리 문구.",
}


def _doc(record: dict) -> Doc:
    if record["type"] == "interaction_rule":
        text, meta = format_interaction_rule_text(record), interaction_rule_metadata(record, "synthetic.json")
    else:
        text, meta = format_ingredient_profile_text(record), ingredient_profile_metadata(record, "synthetic.json")
    return Doc(meta.pop("id"), meta.pop("source"), text, **meta)


def _question(subject: str, asked: tuple[str, ...]) -> str:
    return f"{subject} {', '.join(ASKED_AS[key] for key in asked)} 중 언제 먹나요?"


def _answer(question: str, *records: dict) -> str:
    return document_answer(question, parse_supplement_query(question), [_doc(record) for record in records])


def _sections(answer: str) -> dict[str, list[str]]:
    """The sentences that follow each ingredient's name."""
    parts = re.split(r"(마그네슘|크레아틴): ", answer)
    return {name: bound._sentences(text) for name, text in zip(parts[1::2], parts[2::2])}


def _expected(record: dict, asked: tuple[str, ...]) -> list[str]:
    timing = [record["timing"][key] for key in ("general", *asked)]
    return sorted(text for text in [*timing, *record["spacing"], *record["cautions"]] if text)


# ---------- the documents in their own words ----------

@pytest.mark.parametrize("asked", SEVERAL, ids="+".join)
def test_every_requested_context_is_quoted_under_its_own_ingredient(asked):
    sections = _sections(_answer(_question("마그네슘이랑 크레아틴은", asked), MAGNESIUM, CREATINE))
    # nothing missing, nothing from a context that was not asked about, nothing from the other ingredient
    assert {name: sorted(lines) for name, lines in sections.items()} == {
        "마그네슘": _expected(MAGNESIUM, asked), "크레아틴": _expected(CREATINE, asked)}


def test_a_context_the_profile_does_not_document_is_left_out():
    asked = SEVERAL[-1]
    creatine = _profile("ING_CREATINE", "크레아틴", "나루", before_bed="")
    sections = _sections(_answer(_question("마그네슘이랑 크레아틴은", asked), MAGNESIUM, creatine))
    assert MAGNESIUM["timing"]["before_bed"] in sections["마그네슘"]
    assert sorted(sections["크레아틴"]) == _expected(creatine, asked) and len(sections["크레아틴"]) == 6


def test_contexts_with_the_same_wording_are_quoted_once():
    same = _profile("ING_MAGNESIUM", "마그네슘", "가람", before_bed="가람 식사 문구.")
    lines = _sections(_answer(_question("마그네슘은", SEVERAL[-1]), same))["마그네슘"]
    assert lines.count("가람 식사 문구.") == 1 and same["timing"]["exercise_related"] in lines


@pytest.mark.parametrize("asked", [(), *((key,) for key in ASKED_AS)], ids=lambda asked: "+".join(asked) or "none")
def test_one_context_or_none_brings_no_other_context(asked):
    question = _question("마그네슘은", asked) if asked else "마그네슘은 언제 먹나요?"
    assert sorted(_sections(_answer(question, MAGNESIUM))["마그네슘"]) == _expected(MAGNESIUM, asked)


# ---------- warnings ----------

def test_the_rule_still_comes_first_and_in_full():
    asked = SEVERAL[-1]
    answer = _answer(_question("갑상선약 먹는데 마그네슘은", asked), MAGNESIUM, RULE)
    before, _, after = answer.partition("마그네슘: ")
    assert all(RULE[key] in before for key in ("mechanism", "recommendation", "spacing_guidance"))
    assert sorted(bound._sentences(after)) == _expected(MAGNESIUM, asked)


@pytest.mark.parametrize("asked", SEVERAL, ids="+".join)
def test_more_timing_does_not_push_a_warning_out_of_the_fallback(asked):
    # the composer's own answer, when it is given none, has a length limit of its own
    question = _question("갑상선약이랑 간격을 두고 마그네슘은", asked)
    composed = compose_supplement_response(question, parse_supplement_query(question), None, None,
                                           [_doc(RULE), _doc(MAGNESIUM)])
    lines = bound._sentences(composed.answer)
    assert composed.used_kb_fallback
    for text in [*(MAGNESIUM["timing"][key] for key in ("general", *asked)),
                 RULE["recommendation"], MAGNESIUM["cautions"][0], *MAGNESIUM["spacing"]]:
        assert text in lines
    assert lines.index(RULE["recommendation"]) < lines.index(MAGNESIUM["timing"]["general"])


# ---------- through the engine, in both modes ----------

@pytest.mark.parametrize("asked", SEVERAL, ids="+".join)
def test_both_modes_quote_every_requested_context(asked, outside, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "supplement_ingredient_profiles.json").write_text(
        json.dumps([MAGNESIUM, CREATINE], ensure_ascii=False), encoding="utf-8")
    question = _question("마그네슘이랑 크레아틴은", asked)
    results = {}
    for flag, calls in (("true", []), ("false", ["model constructed", "budget claimed", ("sent", question)])):
        monkeypatch.setenv(FLAG, flag)
        outside.clear()
        result = results[flag] = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(question)
        assert outside == calls and result["mode"] == "full"
        sections = _sections(result["answer"])
        for record in (MAGNESIUM, CREATINE):
            for key in ("general", *asked):
                assert record["timing"][key] in sections[record["name"]]
            for key in ASKED_AS.keys() - set(asked):
                assert record["timing"][key] not in _text(result)
            for warning in [*record["spacing"], *record["cautions"]]:
                assert warning in _text(result)
    assert sorted(bound._sentences(results["true"]["answer"])) == sorted(bound._sentences(results["false"]["answer"]))


@pytest.mark.parametrize("question, record_id, keys", [
    pytest.param("마그네슘은 식후랑 자기 전 중 언제 먹나요?", "ING_MAGNESIUM", ("with_food", "before_bed"), id="magnesium"),
    pytest.param("크레아틴은 식후에 먹나요, 운동 후에 먹나요?", "ING_CREATINE", ("with_food", "exercise_related"), id="creatine"),
])
def test_the_tracked_profiles_answer_both_contexts(question, record_id, keys, outside, monkeypatch):  # noqa: F811
    monkeypatch.setenv(FLAG, "true")
    result, record = _curated().answer_question(question), bound._record(record_id)
    assert outside == []
    lines = bound._sentences(result["answer"])
    for key in ("general", *keys):
        assert record["timing"][key] in lines
    for warning in [*record["spacing"], *record["cautions"]]:
        assert bound._key(warning) in bound._key(_text(result))
