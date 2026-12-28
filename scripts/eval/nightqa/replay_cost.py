"""Exercise the internal paid-route contract without credentials or network access.

Use locally saved live artifacts only. No billable transport is provided.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import json
import logging
import os
import secrets
from unittest.mock import patch
from uuid import uuid4

import httpx

from .budget import MODELS, cost
from .corpus import ENDPOINTS, RUNS, read_jsonl, requests
from .fixture_cost import fund, setup
from .replay import Replay
from .run import application, engine_hash

LIMITS = {
    "routine": (98304, 4096),
    "diet": (49152, 2048),
    "workout": (32768, 1536),
    "supplement": (98304, 1536),
}
PREFIX = "x-fitcore-"


def content(result):
    return {k: v for k, v in result.items() if k != "routineDraftId"}


async def audit(records):
    version = engine_hash()
    cache = Replay(records)
    reference = {r["id"]: r for r in records}
    counts = Counter()
    replayed = []
    settled_ids = set()
    with ExitStack() as stack:
        app, pool = stack.enter_context(application(stack, False))
        import database
        from sqlalchemy import create_engine
        from sqlalchemy.pool import StaticPool

        claims = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
        stack.callback(claims.dispose)
        setup(claims)
        stack.enter_context(patch.object(database, "engine", claims))
        token = secrets.token_hex(24)
        stack.enter_context(
            patch.dict(
                os.environ,
                FITCORE_AI_INTERNAL_TOKEN=token,
                FITCORE_AI_PAID_ENABLED="true",
            )
        )
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://qa.invalid", trust_env=False
        ) as client:
            for q in requests():
                if q["id"] not in reference:
                    continue
                old = reference[q["id"]]
                route = q["route"]
                rid = str(uuid4())
                pin, pout = LIMITS[route]
                fund(claims, rid, route, MODELS[route], pin, pout)
                events = []
                pool.clear()

                def dispatch(url, **kwargs):
                    answer = cache.post(q, events, url, **kwargs)
                    call = old["calls"][0]
                    body = answer.json()
                    body.update(
                        model=call["snapshot"],
                        usage={
                            "prompt_tokens": call["pin"],
                            "completion_tokens": call["pout"],
                            "total_tokens": call["pin"] + call["pout"],
                        },
                    )
                    return httpx.Response(200, request=answer.request, json=body)

                with patch.object(httpx, "post", dispatch):
                    r = await client.post(
                        "/api/ai/" + ENDPOINTS[route],
                        json=q["body"],
                        headers={
                            PREFIX + "internal-token": token,
                            PREFIX + "reservation-id": rid,
                            PREFIX + "model": MODELS[route],
                            PREFIX + "max-input": str(pin),
                            PREFIX + "max-output": str(pout),
                        },
                    )
                counts["cases"] += 1
                if any(e.get("error") for e in events):
                    counts["cache_miss"] += 1
                    continue
                if (
                    r.status_code != 200
                    or r.headers.get(PREFIX + "reservation-id") != rid
                ):
                    counts["invalid_response"] += 1
                    continue
                output = r.json()
                replayed.append(
                    (
                        q,
                        old,
                        dict(
                            status=r.status_code,
                            output=output,
                            pool=pool.copy(),
                            mode="replay",
                            calls=events,
                        ),
                    )
                )
                if content(output) != content(old["output"]):
                    counts["changed_output"] += 1
                    counts["changed_" + route] += 1
                expected = "SETTLED" if events else "UNUSED"
                if r.headers.get(PREFIX + "usage") != expected or len(events) > 1:
                    counts["usage_mismatch"] += 1
                    continue
                if not events and (
                    PREFIX + "input-tokens" in r.headers
                    or PREFIX + "output-tokens" in r.headers
                ):
                    counts["unexpected_tokens"] += 1
                    continue
                if events:
                    call = old["calls"][0]
                    if r.headers.get(PREFIX + "input-tokens") != str(
                        call["pin"]
                    ) or r.headers.get(PREFIX + "output-tokens") != str(call["pout"]):
                        counts["token_mismatch"] += 1
                        continue
                    settled_ids.add(rid)
                    counts["simulated_full_rate_usd_1e8"] += cost(
                        call["model"], call["pin"], call["pout"]
                    )
                counts[expected] += 1
        with claims.connect() as conn:
            claim_ids = set(
                conn.exec_driver_sql(
                    "SELECT reservation_id FROM ai_dispatch_claims"
                ).scalars()
            )
            counts["dispatch_claims"] = len(claim_ids)
            counts["claim_mismatch"] = len(claim_ids ^ settled_ids)
    # Keep the answer key outside the inference context.
    from .score import answers, grade

    keys = answers()
    suites = {}
    for q, old, new in replayed:
        key = keys[q["id"]]
        suite = suites.setdefault(key["suite"], Counter())
        suite["n"] += 1
        before = grade(q, key, old)
        after = grade(q, key, new)
        suite["live_pass"] += int(not before)
        suite["replay_pass"] += int(not after)
        if not before and after:
            suite["regressed"] += 1
        if old["calls"] and not new["calls"]:
            reason = new["output"].get("degraded_reason", "other")
            counts["withheld_" + q["route"] + "_" + str(reason)] += 1
            if (
                q["route"] != "supplement"
                or reason != "no_documents"
                or key["expected"]["docGroups"]
                or after
            ):
                counts["unexpected_withheld"] += 1
    if engine_hash() != version:
        raise RuntimeError("Engine changed during the run. Repeat the offline audit.")
    print(json.dumps(dict(engine=version, **counts, grades=suites)))
    return (
        counts["cases"] == len(records) > 0
        and counts["SETTLED"] == counts["dispatch_claims"]
        and counts["SETTLED"] + counts["UNUSED"] == len(records)
        and not counts["claim_mismatch"]
        and not counts["unexpected_withheld"]
        and not any(x["regressed"] for x in suites.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    rows = [r for name in args.runs for r in read_jsonl(RUNS / (name + ".jsonl"))]
    raise SystemExit(0 if asyncio.run(audit(rows)) else 1)
