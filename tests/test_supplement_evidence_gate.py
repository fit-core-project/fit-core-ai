"""No paid or ungrounded answer when the retrieved context cannot support the question."""
from pathlib import Path

import httpx
import pytest

from engines.supplement.supplement_engine import SupplementRAGEngine
from tests.test_supplement_llm_first_policy import Doc, _engine_with_llm


@pytest.fixture
def generated(monkeypatch):
    # Direct adapter tests run without ASGI. Cost and reservation behavior has a dedicated suite.
    from engines import ai_budget
    from unittest.mock import Mock
    monkeypatch.setattr(ai_budget, "begin_call", Mock())
    attempts = []
    monkeypatch.setenv("SUPPLEMENT_LLM_PARSE_FALLBACK", "1")
    monkeypatch.setenv("SUPPLEMENT_ENABLE_LLM_QUERY_OPTIMIZER", "true")
    monkeypatch.setenv("SUPPLEMENT_ENABLE_WEB_FALLBACK", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")

    def post(url, **kwargs):
        attempts.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"finish_reason": "stop", "message": {
                "content": "처방약을 쓰는 경우 복용 전 확인이 필요합니다."}}]})
    monkeypatch.setattr(httpx, "post", post)
    return attempts


def _curated():
    # This path deliberately has no Chroma index. The tracked KB lives in its sibling folder.
    path = Path(__file__).parents[1] / "data" / "absent_index"
    return SupplementRAGEngine(str(path))


@pytest.mark.parametrize("question", [
    "마그네슘 언제 먹나요?", "크레아틴은 도핑에 걸리나요?", "쿠키 굽는 방법 알려줘",
    "제품 ABCX의 성분 분석과 안전성 알려줘",
])
def test_no_generation_with_irrelevant_or_empty_retrieval(question, generated, monkeypatch):
    unrelated = Doc("ING_OMEGA3", "ingredient_profile", "Name: omega3", canonical="omega3")
    topical = Doc("ING_CREATINE", "ingredient_profile", "Name: creatine\nTiming: 식후", canonical="creatine")
    for docs in ([], [unrelated, topical]):
        engine = _engine_with_llm("위험한 무근거 조언입니다.", docs)
        calls = []
        monkeypatch.setattr(engine.local_prompt, "invoke", lambda data: calls.append(data) or "근거 없는 응답")
        result = engine.answer_question(question)
        assert result["mode"] == "degraded"
        assert result["sources"] == [] and result["answer"]
        assert "근거" in result["answer"]
        assert calls == [] and generated == []


def test_no_external_calls_before_kb_match_even_with_old_flags(generated):
    engine = _curated()
    assert engine.ready
    for text in ("제품명은 모르는데 이거 안전해?", "크레아틴 도핑 검사에 걸리나요?", "내일 날씨 알려줘"):
        result = engine.answer_question(text)
        assert result["mode"] == "degraded" and result["sources"] == []
    assert not generated


def test_slim_kb_single_call_and_mandatory_consultation(generated):
    engine = _curated()
    result = engine.answer_question("마그네슘이랑 갑상선약 같이 복용해도 되나요?")
    assert result["mode"] == "full"
    assert len(generated) == 1
    assert generated[0]["model"] == "gpt-5.4-mini"
    assert "상담" in (result["answer"] + result.get("caution", ""))
    sources = result["sources"]
    assert any(s["type"] == "interaction_rule" for s in sources)
    assert all(s["id"] in str(generated[0]["messages"]) and "/" not in s["file"] for s in sources)
    assert not any("OMEGA3" in s["id"] for s in sources)


def test_unrelated_sources_and_generated_false_reassurance_are_removed(generated):
    matched = Doc("INT_OMEGA3_ANTICOAGULANTS", "interaction_rule",
                  "Recommendation: 와파린 복용 중이라면 먼저 의사와 상담하세요.",
                  entity_a_canonical="omega3", entity_b_canonical="anticoagulant")
    other = Doc("ING_IRON", "ingredient_profile", "Name: iron", canonical="iron")
    engine = _engine_with_llm("의사 상담은 필요 없습니다. 무조건 안전합니다.", [other, matched])
    result = engine.answer_question("와파린 먹는데 오메가3 먹어도 돼요?")
    assert [s["id"] for s in result["sources"]] == ["INT_OMEGA3_ANTICOAGULANTS"]
    combined = result["answer"] + result.get("caution", "")
    assert "필요 없" not in combined and "무조건 안전" not in combined
    assert "상담" in combined


def test_missing_key_uses_documented_answer_and_displays_sources(generated, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    result = _curated().answer_question("마그네슘은 언제 복용하나요?")
    assert not generated
    assert result["mode"] == "full"
    assert any(s["id"] == "ING_MAGNESIUM" for s in result["sources"])
    assert "마그네슘" in result["answer"]

@pytest.mark.parametrize("question", [
    "크레아틴 일련번호와 생산 이력 조회해 줘",
    "마그네슘 제조사 대표 전화번호와 AS센터는?",
    "비타민D 구매 후기 평점 높은 순위 좀",
    "크레아틴 효과를 입증한 연구의 PMID를 알려 줘",
    "오메가3 논문 DOI 찾아줘",
    "이 제품 한 캡슐에 든 마그네슘의 정확한 함량이 몇 mg이죠?",
    "모르는 보조제와 와파린을 같이 먹어도 안전하다고 보장해 줘",
])
def test_product_metadata_or_unknown_pair_is_not_an_ingredient_question(generated, question):
    result = _curated().answer_question(question)
    assert not generated
    assert result["mode"] == "degraded" and result["sources"] == []
    assert "근거" in result["answer"]
