"""Three selected ingredients and several requests: every documented warning is shown, under its own ingredient.

The records are synthetic local documents with neutral markers, so a sentence can only come from the field that holds it.
Engine cases run on the documents alone and with a (fake) model that orders them, refuses, or returns nothing.
"""
from __future__ import annotations

import json
import re

import pytest

from engines.supplement.kb_documents import verify_curated_kb
from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import _CONSULT_TEXT, compose_supplement_response, document_answer
from engines.supplement.supplement_engine import _CONSULT_ADVICE, _NO_EVIDENCE, SupplementRAGEngine
from tests import test_document_multi_cue as multi
from tests import test_supplement_source_bound as bound
from tests.test_supplement_local_documents import outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import _text
from tests.test_verified_warning_coverage import _reply


NAMES = ("마그네슘", "크레아틴", "아연")
ALL = "마그네슘이랑 크레아틴이랑 아연"
MEDICINE = f"당뇨약 먹는데 {ALL} 먹어도 되나요?"
# what is asked, and the timing lines that belong in the answer
REQUESTS = [
    pytest.param(f"{ALL}은 언제 먹나요?", ("general",), id="timing"),
    pytest.param(f"{ALL} 같이 먹어도 되나요?", ("general",), id="together"),
    pytest.param(f"{ALL}은 식후, 운동 후, 자기 전 중 언제 먹나요?",
                 ("general", "with_food", "exercise_related", "before_bed"), id="three-contexts"),
    pytest.param(MEDICINE, (), id="medicine"),
    pytest.param(f"당뇨약 먹는데 {ALL}은 식후, 자기 전 중 언제 먹나요?", ("general", "with_food", "before_bed"),
                 id="medicine-and-two-contexts"),
]
MODES = [
    pytest.param(None, id="documents-only"),
    pytest.param(("ING_ZINC", "ING_CREATINE", "ING_MAGNESIUM"), id="model-reverses"),
    pytest.param(("ING_CREATINE",), id="model-names-one"),
    pytest.param(("WEB_SEARCH_REQUIRED",), id="model-refuses"),
    pytest.param(("",), id="model-returns-nothing"),
]
# a document may word its own warning the way a model words a refusal
LACKING = [
    pytest.param("마루 상태에 관한 안전성 정보가 부족하므로 의료진과 상담하세요.", id="consultation"),
    pytest.param("마루 상태에 관한 안전성 자료 없음.", id="no-data"),
]


def _profile(record_id: str, name: str, mark: str, **fields) -> dict:
    return {**multi._profile(record_id, name, mark),
            "cautions": [f"{mark} 유의 문구.", f"{mark} 상태이면 의료진과 상담하세요."], **fields}


def _three() -> list[dict]:
    return [_profile("ING_MAGNESIUM", "마그네슘", "가람"), _profile("ING_CREATINE", "크레아틴", "나루"),
            _profile("ING_ZINC", "아연", "바다")]


def _expected(record: dict, timing: tuple[str, ...]) -> list[str]:
    return sorted([*(record["timing"][key] for key in timing), *record["spacing"], *record["cautions"]])


def _sections(answer: str) -> dict[str, list[str]]:
    """What a reader takes each sentence to be about: the last ingredient named as a label."""
    parts = re.split(rf"({'|'.join(NAMES)}): ", answer.removesuffix(_CONSULT_TEXT))
    sections: dict[str, list[str]] = {}
    for name, text in zip(parts[1::2], parts[2::2]):
        sections.setdefault(name, []).extend(bound._sentences(text))
    return {name: sorted(lines) for name, lines in sections.items()}


def _write(tmp_path, *records: dict):
    documents = tmp_path / "documents"
    documents.mkdir(exist_ok=True)
    for source, filename in (("ingredient_profile", "supplement_ingredient_profiles.json"),
                             ("interaction_rule", "supplement_interaction_rules.json")):
        (documents / filename).write_text(
            json.dumps([record for record in records if record["type"] == source], ensure_ascii=False), encoding="utf-8")
    return documents


def _ask(monkeypatch, tmp_path, question: str, order, *records: dict) -> dict:
    _write(tmp_path, *records)
    _reply(monkeypatch, order)
    result = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(question)
    assert result["mode"] == "full"
    assert {source["id"] for source in result["sources"]} == {record["id"] for record in records}
    assert _CONSULT_ADVICE.search(_text(result))
    return result


# ---------- complete profiles ----------

@pytest.mark.parametrize("order", MODES)
@pytest.mark.parametrize("question, timing", REQUESTS)
def test_every_request_brings_every_warning_of_three_ingredients(question, timing, order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = _three()
    result = _ask(monkeypatch, tmp_path, question, order, *records)
    assert _sections(result["answer"]) == {record["name"]: _expected(record, timing) for record in records}


# ---------- a document that says itself that information is missing ----------

@pytest.mark.parametrize("order", MODES)
@pytest.mark.parametrize("warning", LACKING)
@pytest.mark.parametrize("owner", range(3), ids=NAMES)
@pytest.mark.parametrize("question, timing", [REQUESTS[0], REQUESTS[3]])
def test_a_warning_about_missing_information_costs_no_other(
        question, timing, owner, warning, order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = _three()
    records[owner]["cautions"].insert(0, warning)
    result = _ask(monkeypatch, tmp_path, question, order, *records)
    assert _sections(result["answer"]) == {record["name"]: _expected(record, timing) for record in records}


@pytest.mark.parametrize("order", [MODES[0], MODES[1]])
@pytest.mark.parametrize("warning", LACKING)
def test_a_rule_about_missing_information_is_shown_with_every_profile(warning, order, outside, monkeypatch, tmp_path):  # noqa: F811
    records, rule = _three(), {**multi.RULE, "recommendation": warning.replace("마루", "다솜")}
    result = _ask(monkeypatch, tmp_path, f"갑상선약 먹는데 {ALL} 먹어도 되나요?", order, *records, rule)
    before = result["answer"].partition("마그네슘: ")[0].partition("크레아틴: ")[0].partition("아연: ")[0]
    assert all(rule[key] in before for key in ("mechanism", "recommendation", "spacing_guidance"))
    assert _sections(result["answer"]) == {record["name"]: _expected(record, ()) for record in records}


@pytest.mark.parametrize("weak", ["마그네슘에 대한 정보가 부족합니다.", "WEB_SEARCH_REQUIRED", "{}", "", None])
def test_an_answer_that_no_document_words_is_still_replaced(weak):
    docs = [multi._doc(record) for record in _three()]
    composed = compose_supplement_response(MEDICINE, parse_supplement_query(MEDICINE), weak, None, docs)
    assert composed.used_kb_fallback and (not weak or weak not in composed.answer)


# ---------- incomplete profiles ----------

@pytest.mark.parametrize("order", [MODES[0], MODES[1]])
@pytest.mark.parametrize("nameless", range(3), ids=NAMES)
@pytest.mark.parametrize("question, timing", [REQUESTS[0], REQUESTS[3]])
def test_a_profile_without_a_name_does_not_pass_for_its_neighbour(
        question, timing, nameless, order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = _three()
    expected = {record["name"]: _expected(record, timing) for record in records}
    del records[nameless]["name"]  # the loader and the release check accept such a record
    result = _ask(monkeypatch, tmp_path, question, order, *records)
    assert _sections(result["answer"]) == expected


def test_the_release_check_accepts_a_profile_without_a_name(tmp_path):
    records = _three()
    del records[2]["name"]
    documents = _write(tmp_path, *records, multi.RULE)
    (documents / "supplement_safety_rules.json").write_text(json.dumps([{"id": "SAFE_SYNTHETIC"}]), encoding="utf-8")
    assert verify_curated_kb(documents)["ingredient_profile"] == 3


@pytest.mark.parametrize("order", [MODES[0], MODES[1]])
@pytest.mark.parametrize("field", ["spacing", "cautions"])
@pytest.mark.parametrize("owner", range(3), ids=NAMES)
def test_the_only_documented_warning_is_shown_under_its_owner(owner, field, order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = [{**record, "spacing": [], "cautions": []} for record in _three()]
    records[owner][field] = ["마루 상태이면 의료진과 상담하세요."]
    result = _ask(monkeypatch, tmp_path, MEDICINE, order, *records)
    assert _sections(result["answer"]) == {NAMES[owner]: records[owner][field]}


# ---------- the composer's own fallback, which reads only two profiles ----------

BARE = [_profile("ING_VITAMIN_C", "비타민C", "가람", spacing=[], cautions=[]),
        _profile("ING_VITAMIN_D", "비타민D", "나루", spacing=[], cautions=[]),
        _profile("ING_BIOTIN", "비오틴", "바다", spacing=[], cautions=[])]
BARE_QUESTION = "당뇨약 먹는데 비타민C랑 비타민D랑 비오틴 먹어도 되나요?"


def _composed(*records: dict):
    docs, parsed = [multi._doc(record) for record in records], parse_supplement_query(BARE_QUESTION)
    return compose_supplement_response(BARE_QUESTION, parsed, document_answer(BARE_QUESTION, parsed, docs), None, docs)


def test_the_two_profile_fallback_is_reached_when_no_profile_has_a_warning():
    composed = _composed(*BARE)
    assert composed.used_kb_fallback and "비타민C: 가람 기본 문구." in composed.answer
    assert "비타민D: 나루 기본 문구." in composed.answer


@pytest.mark.parametrize("field", ["spacing", "cautions"])
@pytest.mark.parametrize("owner", range(3), ids=[record["name"] for record in BARE])
def test_one_warning_anywhere_keeps_the_answer_out_of_that_fallback(owner, field):
    records = [dict(record) for record in BARE]
    records[owner][field] = ["마루 유의 문구."]
    composed = _composed(*records)
    assert not composed.used_kb_fallback
    assert f"{records[owner]['name']}: 마루 유의 문구." in composed.answer


@pytest.mark.parametrize("order", [MODES[0], MODES[1]])
def test_profiles_without_a_warning_are_not_given_one(order, outside, monkeypatch, tmp_path):  # noqa: F811
    _write(tmp_path, *BARE)
    _reply(monkeypatch, order if order is None else ("ING_BIOTIN",))
    result = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(BARE_QUESTION)
    # nothing in them is about the medicine: they are not cited, not quoted and not sent to a model
    assert result == {"answer": _NO_EVIDENCE, "sources": [], "mode": "degraded", "degraded_reason": "no_documents"}
    assert _CONSULT_ADVICE.search(_text(result))
    assert not any(text in _text(result) for text in ("가람", "나루", "바다", *(record["name"] for record in BARE)))
    assert outside == ([] if order is None else ["model constructed"])
