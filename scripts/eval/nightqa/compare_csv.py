"""Offline 2x2 check of the food table against the frozen independent QA cohort.

Run from fit-core-ai with python -m scripts.eval.nightqa.compare_csv.
Compares the packaged release too. Never accesses a provider. Requires the original local replay files.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .corpus import ROOT, RUNS

PACKAGED = "45e6c05"
CATALOG = Path("data/curated/food_standard.csv")
PREVIOUS = "3bd0764"
CANDIDATE = "86f4f00"
CSV = Path("data/food_db/food_db_clean.csv")
FILES = [
    "main.py",
    "database.py",
    "dev_logs.py",
    "models",
    "engines",
    "scripts/exercise_tier.xlsx",
    "scripts/eval/nightqa",
    "tests/evaluation/blind_20261228",
    "data/curated",
    "data/documents",
]
RUN_NAMES = [
    f"live-{kind}{i}.jsonl"
    for kind, n in (("r", 4), ("s", 3), ("w", 2), ("d", 6))
    for i in range(n)
]

# Isolated children use only code from their own archive, including the frozen
# grading function. Grading starts after the last ASGI request. Raw answers and
# prompts are never written to a new report or printed by the parent.
CHILD = """
import asyncio, json, logging, sys, os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, os.getcwd())
logging.disable(logging.CRITICAL)
from scripts.eval.nightqa import score, replay_cost
from scripts.eval.nightqa.corpus import read_jsonl
if Path("data/curated/food_standard.csv").is_file():
    from engines.food.catalog import verify_catalog
    if verify_catalog()!=19893:
        raise ValueError("Unexpected packaged table size")
runs=Path(sys.argv[1])
records=[r for f in sys.argv[2:] for r in read_jsonl(runs/f)]
grade=score.grade
rows={}
def observe(q,key,record):
    result=grade(q,key,record)
    if record["mode"]=="replay":
        rows[q["id"]]=dict(suite=key["suite"],route=q["route"],tag=key["category"],
                           errors=result,output=record["output"])
    return result
with patch.object(score,"grade",observe):
    asyncio.run(replay_cost.audit(records))
if len(rows)!=900:
    raise ValueError("Expected 900 exactly replayable or locally resolved cases")
print(json.dumps(rows,ensure_ascii=False))
"""


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(args):
    revision, supplied = args
    with TemporaryDirectory(dir=RUNS) as tmp:
        target = Path(tmp)
        archive = target / "snapshot.zip"
        subprocess.run(
            [
                "git",
                "archive",
                "--format=zip",
                "--output=" + str(archive),
                revision,
                "--",
                *FILES,
            ],
            cwd=ROOT,
            check=True,
        )
        with ZipFile(archive) as zipfile:
            zipfile.extractall(target)
        if (target / CSV).exists():
            raise ValueError(
                "comparison requires an empty baseline without the standard CSV"
            )
        if (target / CATALOG).is_file() != (revision == PACKAGED):
            raise ValueError("Unexpected packaged CSV presence")
        if supplied:
            (target / CSV).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / CSV, target / CSV)
        label = revision + ("+csv" if supplied else "-csv")
        if revision == PACKAGED:
            label = revision + "+packaged"
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-X",
                "utf8",
                "-c",
                CHILD,
                str(RUNS),
                *RUN_NAMES,
            ],
            cwd=target,
            capture_output=True,
            encoding="utf-8",
            timeout=240,
        )
        if child.returncode:
            raise RuntimeError(
                f"{label} offline replay failed with status {child.returncode}"
            )
        lines = child.stdout.splitlines()
        summary, rows = map(json.loads, lines[-2:])
        if not (
            summary["cases"]
            == 900
            == summary.get("SETTLED", 0) + summary.get("UNUSED", 0)
            and not summary.get("claim_mismatch")
            and not summary.get("unexpected_withheld")
        ):
            raise ValueError(f"{label} replay integrity failure")
        summary["csv"] = fingerprint(target / CSV) if supplied else None
        if (target / CATALOG).is_file():
            summary["packaged"] = fingerprint(target / CATALOG)
        return label, summary, rows


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("cohort changed")
    result = Counter()
    for id_, r in after.items():
        base = before[id_]
        if bool(r["errors"]) != bool(base["errors"]):
            direction = "lost" if r["errors"] else "gained"
            result[r["suite"] + "_" + direction] += 1
            if direction == "lost":
                result[
                    "regression/"
                    + r["route"]
                    + "/"
                    + r["tag"]
                    + "/"
                    + ",".join(r["errors"])
                ] += 1
    return dict(result)


def details(rows):
    bad = [x for x in rows.values() if x["suite"] == "diet" and x["errors"]]
    by_error = Counter(k for x in bad for k in x["errors"])
    by_tag = Counter(x["tag"] for x in bad)
    by_group = Counter()
    for x in bad:
        errors = set(x["errors"])
        groups = []
        for label, fields in [
            ("foods", {"extra_food", "missing_food", "identity"}),
            ("portion", {"portion"}),
            ("meal", {"meal"}),
            ("energy", {"total_kcal", "item_kcal"}),
            ("macros", {"fat_g", "carbs_g", "protein_g"}),
        ]:
            if fields & errors:
                groups.append(label)
        by_group["+".join(groups) or "other"] += 1
    from .score import answers, matches, diet

    keys = answers()
    wrong_source = Counter()
    portion = Counter()
    categories = Counter()
    for code, r in rows.items():
        if r["suite"] != "diet" or not r["errors"]:
            continue
        if "portion" in r["errors"]:
            categories[r["tag"]] += 1
        key = keys[code]["expected"]
        remaining = list(r["output"]["items"])
        for ref in key["items"]:
            found = next(
                (
                    item
                    for item in remaining
                    if matches(item["food_name"], ref["names"])
                ),
                None,
            )
            if found is None:
                continue
            remaining.remove(found)
            flags = diet(dict(items=[found]), dict(items=[ref], meal=key["meal"]))
            label = (
                "label"
                if ref["basis"].startswith("label:")
                else "zero"
                if ref["basis"] == "zero"
                else "standard"
            )
            src = str(found.get("source"))
            # A single food has its own meal total threshold only in the original one-item case.
            if set(flags) - {"total_kcal"}:
                wrong_source[label + "/" + src] += 1
            if "portion" in flags:
                unit = (found.get("unit") or "").lower()
                if unit in (
                    "g",
                    "kg",
                    "ml",
                    "l",
                    "cc",
                    "그람",
                    "그램",
                    "밀리리터",
                    "리터",
                    "킬로그램",
                ):
                    base = (found.get("amount") or 0) * (
                        1000 if unit in ("kg", "킬로그램", "리터", "l") else 1
                    )
                    ratio = base / ref["grams"] if ref["grams"] else 0
                    kind = (
                        "under"
                        if ratio < 0.99
                        else "over"
                        if ratio > 1.01
                        else "dimension"
                    )
                else:
                    kind = "count_or_missing"
                portion[label + "/" + kind] += 1
    return dict(
        failed=len(bad),
        errors=by_error,
        tags=by_tag,
        exclusive=by_group,
        wrong_items=wrong_source,
        portion_items=portion,
        portion_tags=categories,
    )


def main():
    jobs = [
        (revision, supplied)
        for revision in [PREVIOUS, CANDIDATE]
        for supplied in [False, True]
    ]
    jobs.append((PACKAGED, False))
    rows = {}
    with ThreadPoolExecutor(2) as pool:
        for label, summary, cohort in pool.map(run_one, jobs):
            rows[label] = cohort
            summary["pass"] = {
                name: item["replay_pass"]
                for name, item in summary.pop("grades").items()
            }
            print(label, json.dumps(summary), flush=True)
    for rev in [PREVIOUS, CANDIDATE]:
        print(
            rev,
            "csv effect",
            json.dumps(compare(rows[rev + "-csv"], rows[rev + "+csv"])),
        )
    for mode in ["-csv", "+csv"]:
        print(
            mode,
            "revision effect",
            json.dumps(compare(rows[PREVIOUS + mode], rows[CANDIDATE + mode])),
        )
    print(json.dumps(details(rows[CANDIDATE + "+csv"]), ensure_ascii=False))
    original = rows[CANDIDATE + "+csv"]
    release = rows[PACKAGED + "+packaged"]
    delta = compare(original, release)
    changed = Counter()
    for k, row in release.items():
        if row["route"] == "diet" and row["output"] != original[k]["output"]:
            changed[row["suite"]] += 1
    print("Packaging differences", json.dumps(dict(grades=delta, diet_output=changed)))
    if changed or delta:
        raise ValueError("Packaging affected cohort results")
    return rows


if __name__ == "__main__":
    main()
