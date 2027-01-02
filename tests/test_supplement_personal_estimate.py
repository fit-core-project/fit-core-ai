import pytest

from engines import ai_budget
from engines.supplement.personal_estimate import estimate
from tests.test_document_dispatch_contract import _hold, wire  # noqa: F401


def prepaid(name):
    reservation = _hold()
    token = ai_budget._current.set(reservation)
    try:
        return estimate(name)
    finally:
        ai_budget._current.reset(token)


def test_only_opt_in_uses_a_single_reserved_call_and_returns_labels(wire):
    wire.reply = '{"group":"비타민","form":"정제"}'
    out = prepaid("합성 비타민 정")
    assert wire.events == ["claimed", "sent"]
    assert wire.bodies[0]["store"] is False
    assert out["source"] == "GPT_ESTIMATE" and not out["confirmed"] and out["sources"] == []
    assert out["answer"] == "비타민 · 정제"


@pytest.mark.parametrize("reply", [
    '{"group":"비타민","form":"정제","advice":"약 복용을 중단하세요"}',
    '{"group":"약 대신 복용","form":"정제"}',
    '{"group":"분류 불명","form":"제형 불명"}',
    '복용해도 안전합니다.',
])
def test_no_generated_advice_or_unknown_is_saved_as_a_result(wire, reply):
    wire.reply = reply
    out = prepaid("합성 건강 분말")
    assert out["mode"] == "fallback" and "source" not in out and reply not in str(out)
    assert len(wire.bodies) == 1


@pytest.mark.parametrize("name", ["처방약을 대체해도 되나요?", "name@example.org", "010-1234-5678", "가" * 101])
def test_unsafe_or_personal_inputs_do_not_dispatch(wire, name):
    assert prepaid(name)["mode"] == "fallback"
    assert not wire.events


def test_no_reservation_or_documents_only_never_dispatches(wire, monkeypatch):
    assert estimate("합성 정제")["mode"] == "fallback"
    monkeypatch.setenv("SUPPLEMENT_DOCUMENTS_ONLY", "true")
    assert prepaid("합성 정제")["mode"] == "fallback"
    assert not wire.events
