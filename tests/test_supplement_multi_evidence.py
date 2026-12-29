"""Several requests in one question: each one is answered from the documents, or what they lack is said for that one.

What an ingredient is for, why it needs care and how much is too much each stand in another field or document. The
synthetic records hold neutral markers, so a sentence can only come from the field that holds it; the tracked records are
only compared with themselves. Every case goes through answer_question, and nothing leaves the process.
"""
from __future__ import annotations

import itertools
import json
import re

import pytest

from engines.supplement.response_composer import _URGENT_NOTICE
from engines.supplement.supplement_engine import _CONSULT_ADVICE, _NO_EVIDENCE, SupplementRAGEngine
from tests import test_document_multi_cue as multi
from tests import test_supplement_source_bound as bound
from tests.test_supplement_evidence_gate import _curated
from tests.test_supplement_llm_first_policy import Doc, _engine_with_llm
from tests.test_supplement_local_documents import FLAG, documents_only, outside  # noqa: F401  (fixtures)
from tests.test_supplement_screening import _curated_docs
from tests.test_supplement_topicality import _text
from tests.test_verified_warning_coverage import _reply


FILES = {"ingredient_profile": "supplement_ingredient_profiles.json",
         "interaction_rule": "supplement_interaction_rules.json",
         "safety_rule": "supplement_safety_rules.json"}


def _profile(record_id: str, name: str, mark: str, **fields) -> dict:
    return {**multi._profile(record_id, name, mark), "common_uses": [f"{mark} 쓰임 하나", f"{mark} 쓰임 둘"], **fields}


MAGNESIUM = _profile("ING_MAGNESIUM", "마그네슘", "가람")
CREATINE = _profile("ING_CREATINE", "크레아틴", "나루")
PROBIOTIC = _profile("ING_PROBIOTIC", "유산균", "바다")
KIDNEY = {"id": "SAFE_SYNTHETIC", "type": "safety_rule", "affected_entities": ["magnesium"],
          "trigger_conditions": ["신장질환", "kidney disease"], "risk": "다솜 기전 문구.", "recommendation": "다솜 권고 문구."}


def _uses(record: dict) -> str:
    return f"문서상 용도는 {', '.join(record['common_uses'])}입니다."


def _ask(monkeypatch, tmp_path, question: str, *records: dict, order=None) -> dict:
    (tmp_path / "documents").mkdir(exist_ok=True)
    for source, filename in FILES.items():
        (tmp_path / "documents" / filename).write_text(
            json.dumps([record for record in records if record["type"] == source], ensure_ascii=False), encoding="utf-8")
    _reply(monkeypatch, order)
    result = SupplementRAGEngine(str(tmp_path / "chroma_db")).answer_question(question)
    assert result["mode"] == "full" and _CONSULT_ADVICE.search(_text(result))
    return result


def _ids(result: dict) -> set[str]:
    return {source["id"] for source in result["sources"]}


def _gaps(result: dict) -> list[str]:
    return [s for s in bound._sentences(result["answer"]) if s.startswith(("확보된 근거 문서에", "근거 문서에"))
            or s.endswith("확보된 근거 문서에는 없습니다.")]


def _subject(answer: str, sentence: str) -> str:
    """The ingredient a reader takes the sentence to be about: the last one that opened a line."""
    before = answer[:answer.index(sentence)] + "@"
    return re.findall(r"(?:^|(?<=[.!?] ))(마그네슘|크레아틴|유산균|아연|철분)(?=: |은 |는 )", before)[-1]


@pytest.fixture
def ask(documents_only):  # noqa: F811
    """The tracked records, without a model."""
    engine = _curated()
    yield engine.answer_question
    assert documents_only == []


# ---------- what it is for ----------

@pytest.mark.parametrize("question", [
    "마그네슘은 왜 먹나요?", "마그네슘 왜먹어요", "마그네슘을 먹는 이유가 궁금해요", "마그네슘 복용 목적이 뭔가요?",
    "마그네슘은 어떤 용도로 먹고, 주의할 점은 뭐예요?", "마그네슘 효능이랑 부작용 알려줘", "마그네슘은 무슨 역할을 하나요?",
    "마그네슘은 어디에 좋은가요? 조심할 점도요", "마그네슘은 언제 먹고 뭐에 쓰는 건가요?", "마그네슘 먹으면 뭐가 좋아요?",
    "주의할 점이랑 효능 알려주세요. 마그네슘이요", "마그네슘 먹고 있는데 효과가 뭐예요?", "마그네슘은 왜 필요한가요?",
    "what is magnesium used for?",
    # the risks asked in the same breath do not turn it into "why is it a problem"
    "마그네슘 왜 먹는지랑 주의할 점 알려줘", "마그네슘이 왜 좋은지와 위험한 점 알려줘", "마그네슘은 왜 먹고 계속 먹으면 안 좋은가요?",
    "마그네슘은 뭐가 좋아요?", "마그네슘은 뭐 때문에 먹어요? 부작용도요",
])
def test_the_documented_use_is_shown_with_every_warning(question, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, MAGNESIUM)
    assert _uses(MAGNESIUM) in result["answer"]
    for warning in [*MAGNESIUM["spacing"], *MAGNESIUM["cautions"]]:
        assert warning in _text(result)
    assert not any("용도에 대한 자료" in gap for gap in _gaps(result))


@pytest.mark.parametrize("question", [
    "마그네슘은 언제 먹나요?", "마그네슘 먹어도 되나요?",
    # why it is a problem, not why it is taken
    "마그네슘은 왜 조심해야 하나요?", "마그네슘 왜 먹으면 안 되나요?", "마그네슘을 왜 먹지 말라고 하나요?",
    "마그네슘 복용하면 안 되는 이유가 뭐예요?", "마그네슘은 왜 먹는 게 안 좋은가요?", "마그네슘이 안 좋은 이유는요?",
    "마그네슘은 왜 먹고 나서 속이 안 좋을까요?", "마그네슘은 어디에 안 좋은가요?",
    # the user's own purpose
    "치료 목적으로 마그네슘 먹어도 되나요?", "수면 용도로 마그네슘 먹어도 되나요?",
    # 기능 of an organ
    "신장 기능이 떨어졌는데 마그네슘 먹어도 되나요?",
])
def test_a_use_is_not_volunteered(question, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, MAGNESIUM)
    assert "쓰임" not in _text(result) and "용도" not in _text(result)


@pytest.mark.parametrize("question, asked", [
    ("크레아틴 주의사항이랑 유산균은 어디에 좋은지 알려주세요", {"유산균"}),
    ("유산균 먹는 목적하고 크레아틴 먹을 때 주의할 점 알려줘", {"유산균"}),
    ("유산균은 왜 먹고 크레아틴은 언제 먹나요?", {"유산균"}),
    ("크레아틴은 언제 먹고 어떤 용도로 유산균을 먹나요?", {"유산균"}),
    ("크레아틴 부작용 있나요? 유산균 효능은요?", {"유산균"}),
    ("크레아틴은 왜 먹는 거고 부작용은 뭐예요? 유산균은 언제 먹나요?", {"크레아틴"}),
    ("크레아틴이랑 유산균은 각각 왜 먹나요?", {"크레아틴", "유산균"}),
    ("크레아틴, 유산균 같이 먹어도 되는지, 각각 왜 먹는지 알려줘", {"크레아틴", "유산균"}),
    # the second one is asked the same without repeating the question
    ("크레아틴은 왜 먹어요? 유산균은요?", {"크레아틴", "유산균"}),
    ("크레아틴 효능 알려주세요. 유산균도요", {"크레아틴", "유산균"}),
    # a later sentence without a name is about all of them
    ("크레아틴이랑 유산균 먹고 있어요. 효능이 뭔가요?", {"크레아틴", "유산균"}),
])
@pytest.mark.parametrize("order", [None, ("ING_CREATINE", "ING_PROBIOTIC"), ("ING_PROBIOTIC", "ING_CREATINE"), ("ING_PROBIOTIC",)],
                         ids=["documents-only", "creatine-first", "probiotic-first", "probiotic-named-alone"])
def test_the_use_is_shown_for_the_ingredient_it_is_asked_of(question, asked, order, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, CREATINE, PROBIOTIC, order=order)
    for record in (CREATINE, PROBIOTIC):
        assert (_uses(record) in result["answer"]) is (record["name"] in asked)
        if record["name"] in asked:
            assert _subject(result["answer"], _uses(record)) == record["name"]
        for warning in [*record["spacing"], *record["cautions"]]:  # whatever is asked of it
            assert warning in result["answer"]


def test_a_use_next_to_a_medicine_follows_the_rule(outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, "갑상선약 먹는데 마그네슘은 왜 먹고 같이 먹어도 되나요?", MAGNESIUM, multi.RULE)
    before, found, _ = result["answer"].partition(_uses(MAGNESIUM))
    assert found and all(multi.RULE[key] in before for key in ("mechanism", "recommendation", "spacing_guidance"))


@pytest.mark.parametrize("question", [
    "유산균은 항생제 먹을 때 왜 먹나요?", "항생제 먹을 때 유산균은 왜 먹나요?", "유산균은 항생제 먹는데 왜 먹는 거예요?",
    "유산균은 커피랑 먹어도 되는지, 왜 먹는지 궁금해요",
])
def test_a_medicine_or_a_drink_next_to_it_is_not_what_is_asked_about(question, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, PROBIOTIC)
    assert _uses(PROBIOTIC) in result["answer"] and not any("용도" in gap for gap in _gaps(result))


def test_a_use_is_no_answer_to_an_emergency(outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, "마그네슘 효능 보고 먹었는데 숨쉬기 힘들어요", MAGNESIUM)
    assert result["answer"].startswith(_URGENT_NOTICE) and "쓰임" not in result["answer"]


def test_a_use_alone_is_evidence(outside, monkeypatch, tmp_path):  # noqa: F811
    record = {key: MAGNESIUM[key] for key in ("id", "type", "name", "common_uses")}
    assert _uses(MAGNESIUM) in _ask(monkeypatch, tmp_path, "마그네슘은 왜 먹나요?", record)["answer"]


# ---------- what the documents lack ----------

def test_a_use_that_is_not_documented_is_said_to_be_missing(outside, monkeypatch, tmp_path):  # noqa: F811
    creatine = {**CREATINE, "common_uses": []}
    result = _ask(monkeypatch, tmp_path, "크레아틴이랑 유산균은 왜 먹나요?", creatine, PROBIOTIC)
    assert _gaps(result) == ["확보된 근거 문서에는 크레아틴의 용도에 대한 자료가 없습니다."]
    assert _uses(PROBIOTIC) in result["answer"]
    # not when it was not asked
    result = _ask(monkeypatch, tmp_path, "크레아틴은 언제 먹고 유산균은 왜 먹나요?", creatine, PROBIOTIC)
    assert _gaps(result) == []


@pytest.mark.parametrize("question, missing, answered", [
    ("비타민E는 왜 먹고 마그네슘은 언제 먹나요?", "비타민E", "ING_MAGNESIUM"),
    ("마그네슘은 언제 먹고 비타민A는 왜 먹나요?", "비타민A", "ING_MAGNESIUM"),
    ("비타민E는 왜 먹고 철분은 언제 먹나요?", "비타민E", "ING_IRON"),
    ("비타민E 부작용이랑 비타민A 효능, 아연 먹는 시간 알려줘", "비타민A, 비타민E", "ING_ZINC"),
    # a name the parser does not know, asked about on its own
    ("홍삼은 왜 먹고 마그네슘 부작용은 뭐예요?", "홍삼", "ING_MAGNESIUM"),
    ("마그네슘은 언제 먹나요? 글루코사민은 부작용 있나요?", "글루코사민", "ING_MAGNESIUM"),
])
def test_an_ingredient_without_a_document_is_named(question, missing, answered, ask):
    result = ask(question)
    record = bound._record(answered)
    assert _ids(result) == {answered}
    # and what is documented for the other one is not passed off as general information
    assert f"확보된 근거 문서에는 {missing}에 대한 자료가 없습니다." in _gaps(result)
    assert "일반적인 참고 정보" not in result["answer"]
    assert record["timing"]["general"] in result["answer"] and "문서상 용도" not in result["answer"]


@pytest.mark.parametrize("question", [
    "홍삼 먹고 있는데 마그네슘은 언제 먹나요?", "홍삼 말고 마그네슘 먹어도 되나요?", "홍삼은 끊고 마그네슘만 먹어도 되나요?",
    "마카롱 먹었는데 마그네슘 먹어도 되나요?",
])
def test_a_name_in_the_background_is_not_reported(question, ask):
    assert _gaps(ask(question)) == []


def test_the_use_of_an_ingredient_that_only_has_rules_is_missing(ask):
    result = ask("카페인은 왜 먹고 마그네슘은 왜 먹나요?")
    assert _gaps(result) == ["확보된 근거 문서에는 카페인의 용도에 대한 자료가 없습니다."]
    assert _uses(bound._record("ING_MAGNESIUM")) in result["answer"]


@pytest.mark.parametrize("question, gap", [
    ("콜라겐 고용량으로 먹으면 어떤가요?", "콜라겐의 고용량 복용"),
    ("비타민C 고용량 부작용이랑 콜라겐 장기 복용 문제 알려줘", "콜라겐의 장기 복용"),
    ("크레아틴은 오래 먹어도 되나요?", "크레아틴의 장기 복용"),
])
def test_a_way_of_taking_it_that_is_not_documented_is_said(question, gap, ask):
    assert _gaps(ask(question)) == [f"확보된 근거 문서에는 {gap}에 대한 자료가 없습니다."]


@pytest.mark.parametrize("question", [
    "비타민C 고용량은 어떤가요? 콜라겐은 언제 먹나요?", "콜라겐이랑 고용량 비타민C 부작용 알려줘", "아연 고용량으로 오래 먹어도 되나요?",
    "생리 과다인데 콜라겐 먹어도 되나요?", "요즘 너무 많이 피곤한데 콜라겐 먹어도 되나요?", "고기를 많이 먹는데 콜라겐은 언제 먹나요?",
])
def test_a_documented_dose_is_not_reported_nor_that_of_the_other(question, ask):
    assert not any("고용량" in gap or "장기" in gap for gap in _gaps(ask(question)))


def test_every_gap_is_said_not_only_the_first(ask):
    answer = ask("임신 중이고 신장질환도 있는데 비타민C는 왜 먹고 비타민E는 언제 먹나요?")["answer"]
    for gap in ("비타민E에 대한 자료가 없습니다", "비타민C의 임신 중 안전성", "비타민C의 신장질환 관련 안전성"):
        assert gap in answer
    assert _uses(bound._record("ING_VITAMIN_C")) in answer


def test_a_context_is_checked_for_the_documented_ingredient(ask):
    # the first name parsed has no document: that used to end the check
    answer = ask("임신 중인데 비타민E랑 아연 먹어도 되나요?")["answer"]
    assert "비타민E에 대한 자료가 없습니다" in answer and "아연" in answer


# ---------- effects ----------

@pytest.mark.parametrize("question", ["크레아틴 부작용이랑 유산균 효과 알려줘", "유산균 효과랑 크레아틴 부작용 알려줘",
                                      "크레아틴은 언제부터인지, 부작용은 뭔지, 유산균은 무슨 효과인지 궁금해요"])
def test_an_effect_is_said_to_be_unconfirmed_for_the_ingredient_it_is_asked_of(question, ask):
    result = ask(question)
    assert not any("크레아틴" in gap for gap in _gaps(result))
    assert _uses(bound._record("ING_PROBIOTIC")) in result["answer"]
    assert _uses(bound._record("ING_CREATINE")) not in result["answer"]


def test_a_claimed_effect_is_checked_for_its_own_ingredient(ask):
    result = ask("크레아틴 부작용 있나요? 유산균 먹으면 피부 좋아지나요?")
    assert _gaps(result) == ["확보된 근거 문서에서는 유산균의 그런 효과를 확인할 수 없습니다."]


def test_an_effect_and_another_gap_are_both_said(ask):
    gaps = " ".join(_gaps(ask("임신 중인데 마그네슘 먹으면 잠 자는 데 도움 되나요?")))
    assert "마그네슘의 임신 중 안전성" in gaps and "마그네슘의 그런 효과를 확인할 수 없습니다" in gaps


@pytest.mark.parametrize("question", ["신장질환이 있으면 마그네슘이 안 좋다고 하던데 왜 그런가요?",
                                      "신장질환이 있는데 마그네슘 먹으면 더 안 좋아지나요?"])
def test_a_harm_is_not_an_effect_to_be_confirmed(question, ask):
    result = ask(question)
    assert "효과를 확인할 수 없습니다" not in result["answer"]
    assert bound._record("SAFE_KIDNEY_MAGNESIUM")["risk"] in result["answer"]


# ---------- the rule that explains why ----------

@pytest.mark.parametrize("question", [
    "신장질환이 있으면 마그네슘이 왜 위험한가요? 비타민C 고용량은요?",  # as listed
    "신장 기능이 나쁜 사람은 마그네슘이 왜 위험해요? 비타민C 많이 먹으면요?",
    "신장이 안좋은 사람은 마그네슘을 왜 조심하고, 비타민C 고용량은 뭐가 문제예요?",
    "마그네슘은 신장에 왜 무리가 가나요? 비타민C를 많이 먹으면 어떻게 되나요?",
    "콩팥이 약한데 마그네슘이랑 비타민C 고용량 괜찮나요?",
])
def test_the_mechanism_and_the_other_ingredients_dose_are_both_shown(question, ask):
    result = ask(question)
    rule, profile = bound._record("SAFE_KIDNEY_MAGNESIUM"), bound._record("ING_VITAMIN_C")
    assert {rule["id"], profile["id"], "ING_MAGNESIUM"} <= _ids(result)
    for text in (rule["risk"], rule["recommendation"], *profile["cautions"]):
        assert text in result["answer"]


@pytest.mark.parametrize("question", [
    "신장질환 있는데 비타민C 먹어도 되나요?", "신장질환 있는데 마그네슘이랑 비타민C 고용량 먹어도 되나요?",
    "신장 기능이 나쁜데 마그네슘이랑 비타민C 고용량 먹어도 되나요?",
])
def test_a_kidney_stone_is_no_evidence_about_kidney_disease(question, ask):
    answer = ask(question)["answer"]
    assert "비타민C의 신장질환 관련 안전성 자료" in answer and "마그네슘의 신장" not in answer
    assert bound._record("ING_VITAMIN_C")["cautions"][1] in answer  # what is documented about stones stays


def test_a_documented_kidney_warning_still_counts_as_covered(ask):
    # this profile names both stones and disease
    assert not any("신장" in gap for gap in _gaps(ask("신장질환 있는데 칼슘 먹어도 되나요?")))


@pytest.mark.parametrize("question", [
    "신장 180cm인데 마그네슘 먹어도 되나요?", "신장이 175인데 마그네슘 먹어도 되나요?", "신장과 체중을 재고 마그네슘 먹어도 되나요?",
    "신장결석이 있었는데 마그네슘 먹어도 되나요?",
])
def test_height_or_a_stone_is_not_a_kidney_disease(question, outside, monkeypatch, tmp_path):  # noqa: F811
    assert _ids(_ask(monkeypatch, tmp_path, question, MAGNESIUM, KIDNEY)) == {"ING_MAGNESIUM"}


@pytest.mark.parametrize("question, shown", [
    ("마그네슘은 왜 조심해야 하나요?", True),
    ("마그네슘을 피해야 하는 이유가 있나요? 유산균은 언제 먹나요?", True),
    ("유산균은 왜 조심해야 하고 마그네슘은 언제 먹나요?", False),
    ("마그네슘은 언제 먹나요?", False),
    ("마그네슘 부작용 알려줘", False),
    ("고혈압인데 마그네슘은 왜 조심해야 하나요?", False),  # the user's own condition is another one
])
def test_the_reason_for_care_is_looked_up_when_it_is_asked(question, shown, outside, monkeypatch, tmp_path):  # noqa: F811
    result = _ask(monkeypatch, tmp_path, question, MAGNESIUM, PROBIOTIC, KIDNEY)
    assert ("SAFE_SYNTHETIC" in _ids(result)) is shown
    assert (KIDNEY["risk"] in result["answer"]) is shown


@pytest.mark.parametrize("question", ["신장질환이 있는데 오메가3는 왜 조심해야 하나요?", "신장이 나쁜데 오메가3는 왜 조심해야 하나요?"])
def test_the_reason_is_not_looked_up_for_another_situation_than_the_users(question, ask):
    result = ask(question)
    assert _ids(result) == {"ING_OMEGA3"} and "오메가3의 신장 관련 안전성 자료가 없습니다" in result["answer"]


def test_a_dose_worded_otherwise_finds_the_rule_of_its_own_ingredient(ask):
    assert "SAFE_HIGH_DOSE_ZINC" in _ids(ask("아연 너무 많이 먹으면 어떻게 되나요? 유산균은 왜 먹나요?"))
    assert "SAFE_HIGH_DOSE_ZINC" not in _ids(ask("비타민C 많이 먹으면 어떻게 되나요? 아연은 언제 먹나요?"))


def test_a_mineral_read_as_a_food_does_not_bring_in_a_rule_about_another_one(ask):
    result = ask("비타민D랑 칼슘은 각각 왜 먹나요?")
    assert _ids(result) == {"ING_VITAMIN_D", "ING_CALCIUM"}
    for record_id in ("ING_VITAMIN_D", "ING_CALCIUM"):
        assert _uses(bound._record(record_id)) in result["answer"]


# ---------- no named ingredient is cut off ----------

NINE = {"마그네슘": "ING_MAGNESIUM", "크레아틴": "ING_CREATINE", "비타민D": "ING_VITAMIN_D", "오메가3": "ING_OMEGA3",
        "철분": "ING_IRON", "유산균": "ING_PROBIOTIC", "아연": "ING_ZINC", "비타민C": "ING_VITAMIN_C", "칼슘": "ING_CALCIUM"}


@pytest.mark.parametrize("model", [False, True], ids=["documents-only", "model"])
def test_nine_named_ingredients_are_all_answered(model, outside, monkeypatch):  # noqa: F811
    _reply(monkeypatch, ("ING_CALCIUM", "ING_ZINC") if model else None)
    result = _curated().answer_question(f"{', '.join(NINE)} 이렇게 각각 왜 먹나요?")
    assert set(NINE.values()) <= _ids(result)
    # and no warning made way for them
    assert {"INT_ZINC_IRON_CALCIUM", "INT_IRON_CALCIUM", "INT_CALCIUM_IRON"} <= _ids(result)
    for record_id in NINE.values():
        record = bound._record(record_id)
        assert _uses(record) in result["answer"]
        for warning in [*record["spacing"], *record["cautions"]]:
            assert bound._key(warning) in bound._key(_text(result))


def test_an_open_request_still_shows_eight_documents_at_most(outside, monkeypatch):  # noqa: F811
    _reply(monkeypatch, None)
    assert len(_curated().answer_question("와파린, 항생제, 갑상선약, 혈압약 먹는데 영양제 먹어도 되나요?")["sources"]) == 8


def test_an_index_does_not_push_a_named_ingredient_out():
    # the vector index returns other notes only, and the rules that fill the first eight places are about other situations
    notes = [Doc(f"NOTE_{n}", "reference", f"바람 문구 {n}.") for n in range(20)]
    question = f"{', '.join(NINE)} 각각 왜 먹나요?"
    engine = _engine_with_llm(TimeoutError("no reply"), [*notes, *_curated_docs()])
    engine.np = None
    result = engine.answer_question(question)
    assert set(NINE.values()) <= _ids(result) and not any("NOTE_" in doc_id for doc_id in _ids(result))


# ---------- the contracts around it ----------

MIXED = [
    "크레아틴 주의사항이랑 유산균은 어디에 좋은지 알려주세요",
    "신장 기능이 나쁜 사람은 마그네슘이 왜 위험해요? 비타민C 많이 먹으면요?",
    "와파린 먹는데 오메가3 먹어도 되나요? 유산균은 무슨 효과가 있어요?",
    "카페인은 왜 먹고 비타민E는 왜 먹고 아연은 고용량으로 먹어도 되나요?",
    "임신 중인데 엽산은 왜 먹고 콜라겐은 오래 먹어도 되나요?",
]


@pytest.mark.parametrize("question", MIXED)
def test_no_order_of_a_model_changes_what_is_shown(question, outside, monkeypatch):  # noqa: F811
    _reply(monkeypatch, None)
    expected = _curated().answer_question(question)
    for order in itertools.islice(itertools.permutations(_ids(expected)), 12):
        _reply(monkeypatch, order)
        result = _curated().answer_question(question)
        assert sorted(bound._sentences(result["answer"])) == sorted(bound._sentences(expected["answer"]))
        assert result["sources"] == expected["sources"] and result.get("caution") == expected.get("caution")


@pytest.mark.parametrize("question", MIXED)
def test_every_sentence_is_documented_or_says_what_is_missing(question, ask):
    result = ask(question)
    records = [bound._record(record_id) for record_id in _ids(result)]
    allowed = set().union(*(bound._document_sentences(record) for record in records))
    labels = re.compile("|".join(rf"^{re.escape(record['name'])}: " for record in records if "name" in record))
    foreign = [sentence for sentence in bound._sentences(_text(result))
               if bound._key(labels.sub("", sentence)) not in allowed and not bound.FIXED.fullmatch(sentence)
               and not sentence.endswith("안전성 자료도 확보된 근거 문서에는 없습니다.")]
    assert foreign == [] and set(result) <= {"answer", "caution", "sources", "mode"}


@pytest.mark.parametrize("question", [
    "비타민E는 왜 먹나요?", "홍삼 효능이 뭐예요?", "비타민A랑 비타민E는 각각 왜 먹나요?", "와파린은 왜 먹나요?",
])
def test_a_gap_alone_is_not_an_answer(question, ask):
    assert ask(question) == {"answer": _NO_EVIDENCE, "sources": [], "mode": "degraded", "degraded_reason": "no_documents"}
