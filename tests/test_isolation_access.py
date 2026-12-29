"""Who gets past the access guard in isolated mode. Raw ASGI scopes, no DB and no network.

Apart from test_isolation.py, because the stub fixture imported here replaces the claim functions in the whole module.
"""
import json

import pytest

from engines.isolation import ENV
from tests.test_feedback_boundary import (  # noqa: F401  (fixtures)
    AUTH, FEEDBACK, GUARDED, SPELLINGS, STT, call, production, public, spending)

every_value = pytest.mark.parametrize("value", ["true", "", "false", "0"], ids=ascii)


@every_value
@pytest.mark.parametrize("path,root_path", SPELLINGS)
def test_feedback_is_closed_in_every_spelling_after_the_token(value, path, root_path, production, spending, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ENV, value)
    assert public(call(path, root_path=root_path)) == public(call(STT))  # Without the token: the generic 403.
    closed = call(path, AUTH, root_path=root_path)
    assert (closed.status, json.loads(closed.body)) == (404, {"detail": "Not found"})
    assert (closed.reads, closed.handled, closed.forwarded) == (0, [], []) and spending == []


def test_speech_input_and_neighbouring_paths_are_untouched(production, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ENV, "true")
    for path, headers in ((STT, AUTH), (FEEDBACK + "-export", []), (FEEDBACK + "/7", AUTH)):
        assert public(call(path, headers)) == public(call(path, guarded=False))


@every_value
@pytest.mark.parametrize("route", GUARDED)
def test_the_keyless_development_bypass_is_closed(route, value, spending, monkeypatch):  # noqa: F811
    assert call(route).status in (200, 201)
    monkeypatch.setenv(ENV, value)
    refused = call(route)
    assert (refused.status, refused.reads, refused.forwarded) == (403, 0, []) and spending == []
