import pytest

from engines.paid_readiness import _calls_canonical_model


@pytest.mark.parametrize("model", ["gpt-5.4-mini", "gpt-5.4"])
def test_comparison_needs_explicit_approval_and_isolation(monkeypatch, model):
    monkeypatch.setenv("OPENAI_NLP_MODEL", model)
    monkeypatch.setenv("OPENAI_NLP_MAX_TOKENS", "1536")
    monkeypatch.delenv("FITCORE_AI_ISOLATED", raising=False)
    monkeypatch.delenv("FITCORE_AI_APPROVED_NLP_MODEL", raising=False)
    assert not _calls_canonical_model("nlp")
    monkeypatch.setenv("FITCORE_AI_APPROVED_NLP_MODEL", model)
    assert not _calls_canonical_model("nlp")
    monkeypatch.setenv("FITCORE_AI_ISOLATED", "true")
    assert _calls_canonical_model("nlp")
    monkeypatch.setenv("OPENAI_NLP_MAX_TOKENS", "8192")
    assert not _calls_canonical_model("nlp")
    monkeypatch.setenv("OPENAI_NLP_MAX_TOKENS", "1536")
    monkeypatch.setenv("FITCORE_AI_APPROVED_NLP_MODEL", "other")
    assert not _calls_canonical_model("nlp")
