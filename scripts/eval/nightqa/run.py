"""Run only the frozen synthetic requests through the app. No answer file read here."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import socket
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from unittest.mock import patch

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from .budget import digest, maximum
from .corpus import ENDPOINTS, ROOT, RUNS, REQUEST_HASH, catalog, requests


def engine_hash():
    files = [
        ROOT / "main.py",
        ROOT / "scripts/exercise_tier.xlsx",
        *sorted((ROOT / "engines").rglob("*.py")),
        *sorted((ROOT / "data/documents").glob("supplement_*.json")),
        ROOT / "data/curated/curated_products.csv",
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def synthetic_db():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    rows = list(catalog().values())
    cols = ",".join(rows[0])
    with engine.begin() as conn:
        conn.exec_driver_sql(
            f"CREATE TABLE exercise_tier({cols},substitute_exercise_ids)"
        )
        conn.exec_driver_sql(
            "INSERT INTO exercise_tier VALUES(?,?,?,?,?,?,?,?,?,?,NULL)",
            [tuple(row.values()) for row in rows],
        )
        conn.exec_driver_sql(
            "CREATE TABLE user_profiles(user_id,goal_type,split_type,split_label,"
            "experience_level,strength_baseline,equipment_access,pain_areas)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE workout_sessions(user_id,workout_session_id,workout_date)"
        )
    return engine


def offline_post(route, events, url, **kwargs):
    payload = kwargs["json"]
    events.append(
        {
            "model": payload["model"],
            "blocked": True,
            "digest": digest(payload),
            "requestBytes": len(json.dumps(payload, ensure_ascii=False).encode()),
            "maxOutput": payload["max_completion_tokens"],
        }
    )
    try:
        events[-1]["bound"] = maximum(payload, route)
    except ValueError as e:
        events[-1]["blocked_reason"] = str(e)
    raise httpx.ConnectError("simulated offline")


@contextmanager
def application(stack, live):
    env = {
        "APP_ENV": "production",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "synthetic-offline",
        "DATABASE_URL": "sqlite:///nightqa-unused.db",
        "SUPPLEMENT_RAG_DB_PATH": str(ROOT / "data/chroma_db"),
        "SUPPLEMENT_ENABLE_WEB_FALLBACK": "false",
        "SUPPLEMENT_ENABLE_LLM_QUERY_OPTIMIZER": "false",
        "ENABLE_FEEDBACK_AWARE_RANKING": "false",
        "FOOD_PROCESSED_INDEX": "off",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "ANONYMIZED_TELEMETRY": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
        "WHISPER_PRELOAD": "false",
    }
    for k in os.environ:
        if k.startswith(("OPENAI_", "LANGCHAIN_", "LANGSMITH_")) and k not in env:
            env[k] = ""
    stack.enter_context(patch.dict(os.environ, env))
    stack.enter_context(patch("dotenv.load_dotenv", return_value=False))
    if not live:
        stack.enter_context(
            patch.object(socket.socket, "connect", side_effect=OSError("offline"))
        )
        stack.enter_context(
            patch.object(socket, "getaddrinfo", side_effect=OSError("offline"))
        )
    import main
    from engines.food import food_engine
    from engines import routine_pipeline

    # Slim image has no local vectors. Do not open or update any existing indexes.
    stack.enter_context(
        patch.object(food_engine, "FOOD_DB_DIR", RUNS / "no-vector-index")
    )
    db = synthetic_db()

    def session():
        with Session(db) as s:
            yield s

    stack.enter_context(
        patch.dict(main.app.dependency_overrides, {main.get_db: session})
    )
    pool = []
    original = routine_pipeline.format_candidates_for_prompt

    def observe(candidates):
        pool[:] = [str(x["id"]) for x in candidates]
        return original(candidates)

    stack.enter_context(
        patch.object(routine_pipeline, "format_candidates_for_prompt", observe)
    )
    try:
        yield main.app, pool
    finally:
        db.dispose()


async def execute(batch, destination, gate=None):
    mode = getattr(gate, "mode", "live") if gate else "offline"
    fingerprint = engine_hash()
    start = time.perf_counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as file, ExitStack() as stack:
        app, pool = stack.enter_context(application(stack, mode == "live"))
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://qa.invalid", trust_env=False
        ) as client:
            for i, q in enumerate(batch, 1):
                now = time.perf_counter()
                pool.clear()
                calls = []
                record = dict(
                    id=q["id"],
                    mode=mode,
                    engine=fingerprint,
                    requests=REQUEST_HASH,
                    utc=datetime.now(timezone.utc).isoformat(),
                    calls=calls,
                )

                def dispatch(url, **kwargs):
                    if gate:
                        return gate.post(q, calls, url, **kwargs)
                    return offline_post(q["route"], calls, url, **kwargs)

                with patch.object(httpx, "post", dispatch):
                    response = await client.post(
                        "/api/ai/" + ENDPOINTS[q["route"]], json=q["body"]
                    )
                record.update(
                    status=response.status_code,
                    ms=round((time.perf_counter() - now) * 1000, 2),
                )
                if q["route"] == "routine":
                    record["pool"] = pool.copy()
                if response.status_code == 200:
                    record["output"] = response.json()
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
                if i % 50 == 0 or i == len(batch):
                    print(
                        mode, i, round(time.perf_counter() - start, 1), "s", flush=True
                    )
                if gate and gate.halted:
                    raise SystemExit(
                        "Network evaluation stopped by budget or request guard"
                    )
    print("engine", fingerprint, "changed_on_disk", fingerprint != engine_hash())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=sorted(ENDPOINTS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.replace("-", "").isalnum() or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Use a fresh alphanumeric run name and a positive limit.")
    logging.disable(logging.CRITICAL)
    batch = [q for q in requests() if not args.route or q["route"] == args.route]
    asyncio.run(execute(batch[: args.limit], RUNS / (args.name + ".jsonl")))


if __name__ == "__main__":
    main()
