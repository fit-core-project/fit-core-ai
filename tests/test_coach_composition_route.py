"""Authenticated synthetic v4 through the actual middleware. No external network."""
import json

import pytest

from engines import coach_composition as compose
from tests.test_coach_plan import KEY, call, peer, readiness, usage, world  # noqa: F401
from tests.test_coach_plan_v3 import answers

PAIR = {"version": 4, "style": "COMPARE", "slots": [
    {"topic": "ATTENDANCE", "period": "LAST_MONTH"}, {"topic": "ATTENDANCE", "period": "THIS_MONTH"}], "guides": []}
DOC = {"version": 4, "style": "STEPS", "slots": [{"topic": "GUIDE", "period": "TODAY"}],
       "guides": [next(iter(compose.GUIDES))]}


@pytest.mark.parametrize("source", [PAIR, DOC])
def test_composition_uses_a_separate_authenticated_receipt(world, source):
    request = compose.build_request("unused", compose.parse_request(source), 128)
    values = {key: spec["enum"][0] for key, spec in request["tools"][0]["parameters"]["properties"].items()}
    answers(world, call("compose", json.dumps(values)))
    response = world.post(source)
    assert response.json() == {"version": 4, **compose.read_plan("compose", values)}
    assert len(response.json()["blocks"]) == len(source["slots"])
    assert usage(response) == ["SETTLED"] and len(world.provider.requests) == 1


@pytest.mark.parametrize("unsafe", [{**PAIR, "text": "extra"}, {**DOC, "guides": ["bogus"]},
                                   {**PAIR, "slots": [{**item, "value": 1} for item in PAIR["slots"]]}])
def test_unverified_composition_is_never_sent(world, unsafe):
    assert world.post(unsafe).status_code in (400, 422)
    assert not world.provider.requests


def test_readiness_downgrades_without_guide_grounding(world, readiness, monkeypatch):
    monkeypatch.setattr(compose, "GUIDES", {})
    reply = world.client.get("/internal/ai/paid-readiness", headers={"X-Fitcore-Internal-Token": KEY})
    assert reply.headers["X-Fitcore-Coach-Plan-V2"] == "1"
    assert "X-Fitcore-Coach-Plan-V3" not in reply.headers

