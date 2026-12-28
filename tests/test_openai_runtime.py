"""Exercise the real LangChain boundary with only the outbound HTTP transport replaced."""
import json

import httpx
import pytest
from langchain_core.prompts import ChatPromptTemplate

import main
from engines import routine_pipeline
from engines.llm_router import get_llm
from engines.quicklog.diet_parser import LLMDietLog, ParsedDietLog, parse_diet_log
from engines.quicklog.nlp_engine import ParsedDailyLog, parse_natural_language_log
from engines.schemas import LLMRoutineOutput


@pytest.fixture
def remote(monkeypatch):
    # Direct adapter tests run without ASGI. Cost and reservation behavior has a dedicated suite.
    from engines import ai_budget
    from unittest.mock import Mock
    monkeypatch.setattr(ai_budget, "begin_call", Mock())
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-token")
    monkeypatch.setenv("APP_ENV", "production")
    calls = []

    def install(content="", *, reason="stop", refusal=None, status=200, error=None):
        def post(url, **kwargs):
            calls.append((url, kwargs))
            if error:
                raise error
            response = {"choices": [{"message": {"content": content, "refusal": refusal}, "finish_reason": reason}]}
            return httpx.Response(status, json=response, request=httpx.Request("POST", url))
        monkeypatch.setattr(httpx, "post", post)
        return calls

    return install


def _check_objects(node):
    if isinstance(node, dict):
        assert "default" not in node
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
        for value in node.values():
            _check_objects(value)
    elif isinstance(node, list):
        for value in node:
            _check_objects(value)


@pytest.mark.parametrize("feature,model,schema", [
    ("routine", "gpt-5.4-mini", LLMRoutineOutput),
    ("nlp", "gpt-5.4-nano", ParsedDailyLog),
    ("diet", "gpt-5.4", LLMDietLog),
    ("supplement", "gpt-5.4-mini", None),
])
def test_wire_payload_and_model_validation(feature, model, schema, remote, sample_llm_output):
    content = {"routine": sample_llm_output.model_dump_json(),
               "diet": '{"items":[]}',
               "nlp": '{"diet_logs":[],"workout_logs":[],"overall_summary":"결과"}',
               "supplement": "결과"}[feature]
    calls = remote(content)
    llm = get_llm(feature, temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([("system", "system"), ("human", "{text}")])
    chain = prompt | (llm.with_structured_output(schema) if schema else llm)
    result = chain.invoke({"text": "질문"})
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    data = kwargs["json"]
    assert data["model"] == model
    assert data["store"] is False
    assert data["reasoning_effort"] == "none"
    assert 0 < data["max_completion_tokens"] <= 8192
    assert 0 < kwargs["timeout"].read <= 60
    assert "temperature" not in data and "max_tokens" not in data
    assert data["messages"][-1] == {"role": "user", "content": "질문"}
    if schema:
        assert result == schema.model_validate_json(content)
        fmt = data["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
        _check_objects(fmt["json_schema"]["schema"])
    else:
        assert result.content == "결과"


def test_per_feature_overrides_and_outbound_privacy(remote, monkeypatch):
    monkeypatch.setenv("OPENAI_NLP_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("OPENAI_NLP_TIMEOUT_SECONDS", "6")
    monkeypatch.setenv("OPENAI_NLP_MAX_TOKENS", "640")
    calls = remote('{"diet_logs":[],"workout_logs":[],"overall_summary":"결과"}')
    parse_natural_language_log("010-1234-5678 me@example.org 벤치 5회")
    _, kwargs = calls[0]
    assert kwargs["json"]["model"] == "gpt-5.4-mini"
    assert kwargs["timeout"].read == 6
    assert kwargs["json"]["max_completion_tokens"] == 640
    assert all(text not in str(kwargs["json"]) for text in ("010-1234", "me@example.org"))
    assert get_llm("diet").model == "gpt-5.4"


def test_health_is_local_configuration_check_only(remote, monkeypatch):
    calls = remote()
    def no_probe(*args, **kwargs):
        calls.append("probe")
        raise AssertionError
    monkeypatch.setattr("urllib.request.urlopen", no_probe)
    assert main.api_health()["llm"] == "up"
    assert "offline-token" not in str(main.api_health())
    monkeypatch.delenv("OPENAI_API_KEY")
    assert main.api_health()["llm"] == "down"
    assert calls == []


@pytest.mark.parametrize("failure,code", [
    ({"reason": "length"}, "schemaError"),
    ({"refusal": "unavailable"}, "schemaError"),
    ({"content": "not json"}, "schemaError"),
    ({"status": 429}, "networkError"),
    ({"error": httpx.ReadTimeout("private diagnostic")}, "llmTimeout"),
])
def test_pipeline_falls_back_without_second_call(remote, failure, code, monkeypatch, test_db,
                                                sample_request, mock_candidates, sample_llm_output, caplog):
    calls = remote(**{"content": sample_llm_output.model_dump_json(), **failure})
    monkeypatch.setattr(routine_pipeline, "get_candidate_exercises", lambda *a, **kw: mock_candidates)
    sample_request.user_note = "전화 010-1234-5678"
    result = routine_pipeline.generate_smart_routine(sample_request, test_db)
    assert len(calls) == 1
    assert result.generation_status == "fallback" and result.routine_blocks
    assert result.status_reason_code == code
    assert sample_request.user_id not in str(calls[0][1]["json"])
    assert "010-1234" not in str(calls[0][1]["json"])
    assert "private diagnostic" not in caplog.text
    assert "offline-token" not in caplog.text


def test_missing_key_or_overlong_input_uses_local_rules_without_sending(remote, monkeypatch):
    calls = remote()
    parse_natural_language_log("x" * 50000)
    monkeypatch.delenv("OPENAI_API_KEY")
    result = json.loads(parse_natural_language_log("벤치 30kg 5회 3세트"))
    assert result["workout_logs"][0]["weight_kg"] == 30
    assert not calls


def test_sensitive_validation_location_never_reaches_logs(caplog):
    from fastapi.testclient import TestClient
    payload = {"timeAvailableMin": 40, "domsData": {"private-dynamic-key": "invalid"}}
    response = TestClient(main.app).post("/api/ai/generate-routine", json=payload)
    assert response.status_code == 422
    assert "private-dynamic-key" not in caplog.text


def test_backend_failure_never_returns_internal_text(monkeypatch, sample_request):
    def fail(*a, **kw):
        raise RuntimeError("private SQL diagnostic")
    monkeypatch.setattr(main, "get_user_profile_context", fail)
    with pytest.raises(main.HTTPException) as error:
        main.api_generate_routine(sample_request, None)
    assert "private SQL" not in error.value.detail

def test_shared_meal_is_divided_once_and_private_fields_stay_internal(remote):
    result = {"food_name": "닭가슴살", "eaten": True, "amount": 200, "unit": "g",
              "protein_g": 46, "carbs_g": 0, "fat_g": 2, "consumed_amount": None,
              "consumed_unit": None, "consumed_fraction": 0.5,
              "meal_type": None, "time_of_day": None}
    calls = remote(json.dumps({"items": [result]}))
    raw = parse_diet_log("닭가슴살 200g을 둘이 반씩 나눠 먹음")
    assert len(calls) == 1
    wire = calls[0][1]["json"]["response_format"]["json_schema"]["schema"]
    _check_objects(wire)
    assert "consumed_fraction" in str(wire)
    assert "consumed_fraction" not in raw and "eaten" not in raw
    assert ParsedDietLog.model_validate_json(raw).items[0].amount == 100

@pytest.mark.parametrize("text", [
    "지인이 산 초밥 10개를 포장만 해줌",
    "딸기우유 300ml, 샌드위치 1개 영수증",
])
def test_empty_strict_diet_result_is_not_a_transport_failure(remote, text):
    calls = remote('{"items":[]}')
    assert json.loads(parse_diet_log(text)) == {"items": []}
    assert len(calls) == 1
