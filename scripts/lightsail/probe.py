"""What the AI container sees of itself. deploy.py pipes this file into the container's own Python.

It runs inside, so the internal token stays in the container and never appears in an argument or on the server.
    check              settings, addresses and routes. No reservation, no claim and no model call.
    hold <id>          one coach request on a reservation that the backend issued. With paid calls off it can only
                       end as UNUSED, and only if the claim service signed that. With paid calls on it calls the model.
Prints one JSON object without any secret or address.
"""
import http.client
import json
import os
import re
import socket
import sys
import time
from urllib.parse import urlsplit

TOKEN = "X-Fitcore-Internal-Token"
# Each would open SQL, redirect or trace the model traffic, start more processes or change what a call may cost.
FORBIDDEN = re.compile(r"DATABASE_URL|\w*_PROXY|WEB_CONCURRENCY|LANG(SMITH|CHAIN)_\w+|SUPPLEMENT_DOCUMENTS_ONLY|"
                       r"OPENAI_(?!API_KEY$)\w+", re.I)
QUESTION = {"version": 1, "concepts": ["PT"], "candidates": ["PT_BALANCE"]}


def ask(method, path, headers=None, body=None, address=("127.0.0.1", 8000)):
    connection = http.client.HTTPConnection(*address, timeout=20)
    try:
        connection.request(method, path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return response.status, response.headers, json.loads(response.read())
    finally:
        connection.close()


def wait_until_up(seconds=90, **target):
    deadline = time.monotonic() + seconds
    while True:
        try:
            return ask("GET", "/api/ai/health", **target)[2]
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def reach(url):
    """The address that the claim service sees as its peer, and whether its port answers. No claim is sent."""
    claim = urlsplit(url)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:  # Selects a route, sends nothing.
        route.connect((claim.hostname, claim.port))
        source = route.getsockname()[0]
    try:
        socket.create_connection((claim.hostname, claim.port), timeout=3).close()
        return source, "open"
    except OSError as exc:
        return source, type(exc).__name__


def check(**target):
    from engines.exercise_catalog import configured_catalog

    health = wait_until_up(**target)
    auth = {TOKEN: os.environ["FITCORE_AI_INTERNAL_TOKEN"]}
    status, headers, ready = ask("GET", "/internal/ai/paid-readiness", auth, **target)
    source, port = reach(os.environ["FITCORE_AI_CLAIM_URL"])
    return {
        "health": {key: health.get(key) for key in ("ai", "llm", "appEnv", "llmProviderEffective", "supplementRag")},
        "readiness": [status, ready],
        "coachVersions": [name for name in ("X-Fitcore-Coach-Plan", "X-Fitcore-Coach-Plan-V2", "X-Fitcore-Coach-Plan-V3")
                          if headers.get_all(name) == ["1"]],
        "withoutToken": [ask("GET", "/internal/ai/paid-readiness", **target)[0],
                         ask("POST", "/api/ai/parse-log", body={}, **target)[0]],
        # An empty body is never stored: an open route would answer 422.
        "feedback": ask("POST", "/api/ai/routine-feedback", auth, {}, **target)[0],
        "exercises": len(configured_catalog() or ()),
        "isolated": os.environ.get("FITCORE_AI_ISOLATED"),
        "forbiddenSettings": sorted(name for name in os.environ if FORBIDDEN.fullmatch(name)),
        "root": hasattr(os, "getuid") and os.getuid() == 0,
        "claimPort": port, "sourceAddress": source,
    }


def hold(reservation, **target):
    status, headers, _ = ask("POST", "/api/ai/coach-plan", {
        TOKEN: os.environ["FITCORE_AI_INTERNAL_TOKEN"], "X-Fitcore-Reservation-Id": reservation,
        "X-Fitcore-Model": "gpt-5.4-nano", "X-Fitcore-Max-Input": "32768", "X-Fitcore-Max-Output": "1536",
    }, QUESTION, **target)
    return {"status": status, "usage": headers.get_all("X-Fitcore-Usage"),
            "sameReservation": headers.get_all("X-Fitcore-Reservation-Id") == [reservation]}


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    print(json.dumps(check() if sys.argv[1] == "check" else hold(sys.argv[2])))
