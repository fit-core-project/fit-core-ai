"""Frozen synthetic requests. The inference process never imports the scorer."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "tests/evaluation"
DATA = EVAL / "blind_20261228"
RUNS = EVAL / ".artifacts/nightqa"
REQUEST_HASH = "7b03d0cacf252b1364975d80e05c8878df7b2e7a513c1a67b921b356f5140afd"
ENDPOINTS = {
    "routine": "generate-routine",
    "diet": "parse-diet",
    "workout": "parse-log",
    "supplement": "supplement-chat",
}


def normalize(s):
    return re.sub(r"[^가-힣a-z0-9]+", "", unicodedata.normalize("NFKC", s).lower())


def read_jsonl(path, digest=None):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {path.name}")
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def requests():
    return read_jsonl(DATA / "requests.jsonl", REQUEST_HASH)


def signature(body):
    if "question" in body:
        history = [t["content"] for t in body.get("history", []) if t["role"] == "user"]
        return normalize(" ".join(history + [body["question"]]))
    if "text" in body:
        return normalize(body["text"])
    # Ignore user IDs, free-text notes, list order and cosmetic metadata.
    split = body.get("targetSplitLabel")
    return (
        tuple(sorted(body.get("targetMuscles") or []))
        or ("legs" if split == "lower" else split,),
        tuple(sorted(body.get("equipment") or [])),
        tuple(
            sorted(
                p.get("bodyPart", p.get("area", ""))
                for p in body.get("painAreas") or []
            )
        ),
        tuple(sorted((body.get("domsData") or {}).items())),
        body.get("timeAvailableMin"),
        body.get("goal") or "hypertrophy",
        body.get("readinessLevel") or "normal",
    )


@lru_cache(maxsize=1)
def catalog():
    from openpyxl import load_workbook

    book = load_workbook(ROOT / "scripts/exercise_tier.xlsx", read_only=True)
    try:
        rows = iter(book.active.values)
        names = next(rows)
        return {str(row[0]): dict(zip(names, row)) for row in rows if row[0]}
    finally:
        book.close()
