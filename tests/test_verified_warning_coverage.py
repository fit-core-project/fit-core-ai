"""Several ingredients in one question: each documented warning is shown under every ingredient that documents it.

The synthetic records hold neutral markers, so a sentence can only come from the field that holds it. Every engine case
runs on the documents alone and with a (fake) model that proposes each order of the ids.
"""
from __future__ import annotations

import json
import re

import httpx
import pytest

from engines.supplement.query_understanding import parse_supplement_query
from engines.supplement.response_composer import compose_supplement_response, document_answer
from engines.supplement.supplement_engine import SupplementRAGEngine
from tests import test_supplement_source_bound as bound
from tests.test_document_multi_cue import RULE, _doc
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_local_documents import FLAG, outside  # noqa: F401  (fixture)
from tests.test_supplement_topicality import _text


IDS = {"마그네슘": "ING_MAGNESIUM", "크레아틴": "ING_CREATINE", "아연": "ING_ZINC"}
ORDERS = [None, ("ING_MAGNESIUM", "ING_CREATINE"), ("ING_CREATINE", "ING_MAGNESIUM"), ("ING_CREATINE",)]
ORDER_IDS = ["documents-only", "magnesium-first", "creatine-first", "creatine-named-alone"]
TIMING = "마그네슘이랑 크레아틴은 언제 먹나요?"
TOGETHER = "마그네슘이랑 크레아틴 같이 먹어도 되나요?"
MEDICINE = "당뇨약 먹는데 마그네슘이랑 크레아틴 먹어도 되나요?"  # timing is not volunteered here

SPACING = "다솜 성분과는 간격 문구."
CONSULT = "라온 상태이면 의료진과 상담하세요."
GENERAL = "복용 중인 약이 있으면 의사 또는 약사와 상담하세요."


def _profile(name: str, mark: str, *, general: str | None = None, spacing=(), cautions=()) -> dict:
    return {"id": IDS[name], "type": "ingredient_profile", "name": name,
            "timing": {"general": general or f"{mark} 기본 문구."},
            "spacing": list(spacing) or [f"{mark} 분리 문구."], "cautions": list(cautions) or [f"{mark} 유의 문구."]}


def _pair(**same) -> tuple[dict, dict]:
    return _profile("마그네슘", "가람", **same), _profile("크레아틴", "나루", **same)


def _sections(answer: str) -> dict[str, list[str]]:
    """What a reader takes each sentence to be about: the last ingredient named as a label."""
    parts = re.split(rf"({'|'.join(IDS)}): ", answer)
    sections: dict[str, list[str]] = {}
    for name, text in zip(parts[1::2], parts[2::2]):
        sections.setdefault(name, []).extend(bound._sentences(text))
    return {name: sorted(lines) for name, lines in sections.items()}


def _expected(*records: dict, timing: bool = True) -> dict[str, list[str]]:
    return {record["name"]: sorted(
        sentence for text in [*([record["timing"]["general"]] if timing else []), *record["spacing"], *record["cautions"]]
        for sentence in bound._sentences(text)) for record in records}


def _composed(question: str, *records: dict):
    docs, parsed = [_doc(record) for record in records], parse_supplement_query(question)
    return compose_supplement_response(question, parsed, document_answer(question, parsed, docs), None, docs)


def _reply(monkeypatch, order) -> None:
    monkeypatch.setenv(FLAG, "false" if order else "true")
    monkeypatch.setattr(httpx, "post", lambda url, **_kwargs: httpx.Response(
        200, request=httpx.Request("POST", url),
        json={"choices": [{"finish_reason": "stop", "message": {"content": "\n".join(order or ())}}]}))


def _ask(monkeypatch, tmp_path, question: str, order, *records: dict) -> dict:
    (tmp_path / "documents").mkdir(exist_ok=True)
    (tmp_path / "documents" / "supplement_ingredient_profiles.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8")
    _reply(monkeypatch, order)
    result = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(question)
    assert result["mode"] == "full" and {source["id"] for source in result["sources"]} == {r["id"] for r in records}
    return result


CASES = [
    pytest.param(_pair(spacing=[SPACING]), id="same-spacing"),
    pytest.param(_pair(cautions=[CONSULT]), id="same-consultation"),
    pytest.param(_pair(spacing=[SPACING], cautions=[CONSULT]), id="same-spacing-and-consultation"),
    pytest.param((_profile("마그네슘", "가람", cautions=[f"가람 설명 문구. {CONSULT}"]),
                  _profile("크레아틴", "나루", cautions=[f"나루 설명 문구. {CONSULT}", "나루 다음 문구."])),
                 id="same-second-sentence"),
    pytest.param((_profile("마그네슘", "가람", cautions=["가람 상태이면 의료진과 상담하세요."]),
                  _profile("크레아틴", "나루", cautions=["나루 상태이면 의료진과 상담하세요.", "나루 다음 문구."])),
                 id="own-consultations"),
    # the first line names the ingredient, but not as the one that the following lines are about
    pytest.param((_profile("마그네슘", "가람"), _profile("크레아틴", "나루", general="바다 제품에도 크레아틴 문구.")),
                 id="name-inside-the-first-line"),
    pytest.param(_pair(general="마그네슘, 크레아틴 공통 문구."), id="same-first-line"),
]


# ---------- each warning under its own ingredient ----------

@pytest.mark.parametrize("records", CASES)
@pytest.mark.parametrize("turned", [False, True], ids=["as-asked", "turned"])
def test_the_composer_attributes_every_warning(records, turned):
    composed = _composed(TIMING, *(records[::-1] if turned else records))
    assert _sections(composed.answer) == _expected(*records)


@pytest.mark.parametrize("records", CASES)
@pytest.mark.parametrize("order", ORDERS, ids=ORDER_IDS)
@pytest.mark.parametrize("question", [TIMING, TOGETHER], ids=["timing", "together"])
def test_every_mode_and_order_attributes_every_warning(question, order, records, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, order, *records)
    assert _sections(result["answer"]) == _expected(*records)


@pytest.mark.parametrize("order", ORDERS, ids=ORDER_IDS)
def test_a_medicine_in_the_question_costs_no_warning(order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = _pair(spacing=[SPACING], cautions=[CONSULT, "마루 유의 문구."])
    result = _ask(monkeypatch, tmp_path, MEDICINE, order, *records)
    assert _sections(result["answer"]) == _expected(*records, timing=False)
    assert "상담" in result["caution"]


def test_an_amount_that_is_not_shown_does_not_merge_two_warnings():
    # different in the documents, the same once the composer has taken the amounts out
    records = (_profile("마그네슘", "가람", cautions=["다솜 100mg 유의 문구."]),
               _profile("크레아틴", "나루", cautions=["다솜 200mg 유의 문구."]))
    sections = _sections(_composed(TIMING, *records).answer)
    assert all("다솜 제품에 표시된 양 유의 문구." in sections[record["name"]] for record in records)


@pytest.mark.parametrize("order", [None, ("ING_ZINC", "ING_MAGNESIUM", "ING_CREATINE"), ("ING_CREATINE", "ING_ZINC")],
                         ids=["documents-only", "zinc-first", "magnesium-left-out"])
def test_a_warning_of_two_out_of_three_is_not_given_to_the_third(order, outside, monkeypatch, tmp_path):  # noqa: F811
    records = (_profile("마그네슘", "가람", spacing=[SPACING], cautions=["가람 유의 문구.", CONSULT]), _profile("크레아틴", "나루"),
               _profile("아연", "바다", spacing=[SPACING], cautions=[CONSULT, "바다 유의 문구."]))
    result = _ask(monkeypatch, tmp_path, "마그네슘이랑 크레아틴이랑 아연은 언제 먹나요?", order, *records)
    assert _sections(result["answer"]) == _expected(*records)


@pytest.mark.parametrize("turned", [False, True], ids=["as-asked", "turned"])
def test_a_warning_worded_like_the_rule_of_another_ingredient_is_kept(turned):
    rule = {**RULE, "spacing_guidance": SPACING}  # about magnesium and the medicine
    records = (_profile("마그네슘", "가람"), _profile("크레아틴", "나루", spacing=["나루 분리 문구.", SPACING]))
    composed = _composed("갑상선약 먹는데 마그네슘이랑 크레아틴 먹어도 되나요?", *(records[::-1] if turned else records), rule)
    assert _sections(composed.answer) == _expected(*records, timing=False)
    assert composed.answer.index(rule["recommendation"]) < composed.answer.index(SPACING) < composed.answer.index("가람")


# ---------- what stays as it was ----------

@pytest.mark.parametrize("order", ORDERS, ids=ORDER_IDS)
def test_the_general_sentence_about_medicines_is_still_shown_once(order, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, TIMING, order, *_pair(cautions=[SPACING, GENERAL]))
    assert result["answer"].count(GENERAL) <= 1 and GENERAL in _text(result)
    assert all(SPACING in lines for lines in _sections(result["answer"]).values())


def test_a_single_ingredient_is_not_labelled_again():
    record = _profile("마그네슘", "가람", general="바다 제품에도 마그네슘 문구.", cautions=[SPACING, CONSULT])
    composed = _composed("마그네슘은 언제 먹나요?", record)
    assert "마그네슘: " not in composed.answer and CONSULT not in composed.answer and composed.caution


# ---------- the tracked documents ----------

@pytest.mark.parametrize("question, names, owner, field, position", [
    pytest.param("당뇨약 먹는데 마그네슘이랑 비오틴 먹어도 되나요?", ("마그네슘", "비오틴"), "ING_BIOTIN", "cautions", 2, id="biotin"),
    pytest.param("당뇨약 먹는데 마그네슘이랑 루테인 먹어도 되나요?", ("마그네슘", "루테인"), "ING_LUTEIN", "cautions", 1, id="lutein"),
    pytest.param("크레아틴이랑 유산균은 언제 먹나요?", ("크레아틴", "유산균"), "ING_PROBIOTIC", "cautions", 1, id="probiotic"),
])
@pytest.mark.parametrize("model", [False, True], ids=["documents-only", "owner-last"])
def test_a_tracked_warning_follows_its_own_ingredient(question, names, owner, field, position, model, outside, monkeypatch):  # noqa: F811
    record = bound._record(owner)
    other = next(IDS[name] for name in names if name in IDS)
    _reply(monkeypatch, (other, owner) if model else None)
    result = _curated().answer_question(question)
    assert {source["id"] for source in result["sources"]} == {owner, other}
    # the ingredient that the text before the warning was last about: a label, or a sentence that starts with the name
    before, found, _ = result["answer"].partition(record[field][position])
    assert found
    subjects = re.findall(rf"(?:^|(?<=[.!?] ))({'|'.join(names)})(?=: |은 |는 )", before)
    assert subjects[-1] == record["name"]


@pytest.mark.parametrize("records", CASES)
def test_nothing_but_the_documents_and_their_names_is_added(records):
    answer = _composed(TIMING, *records).answer.removeprefix(bound.LEAD)
    allowed = {sentence for lines in _expected(*records).values() for sentence in lines}
    assert {re.sub(rf"^(?:{'|'.join(IDS)}): ", "", sentence) for sentence in bound._sentences(answer)} <= allowed
