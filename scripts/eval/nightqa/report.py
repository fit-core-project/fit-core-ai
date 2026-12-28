"""Join outputs to hidden keys in a separate process. Never merge repeated observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .budget import UNIT
from .corpus import REQUEST_HASH, RUNS, read_jsonl, requests
from .score import KEY_HASH, grade, answers


def percentile(xs, pct):
    return sorted(xs)[math.ceil(len(xs) * pct) - 1] if xs else None


def summarize(records, queries, keys):
    rows = []
    engines = set()
    modes = set()
    seen = set()
    for rec in records:
        code = rec["id"]
        if code in seen or rec["requests"] != REQUEST_HASH:
            raise ValueError("repeated case or unknown dataset")
        seen.add(code)
        engines.add(rec["engine"])
        modes.add(rec["mode"])
        key = keys[code]
        issues = grade(queries[code], key, rec)
        calls = rec["calls"]
        rows.append(
            dict(
                id=code,
                suite=key["suite"],
                route=queries[code]["route"],
                tag=key["category"],
                passed=not issues,
                issues=issues,
                ms=rec["ms"],
                status=rec["status"],
                calls=[
                    {k: v for k, v in c.items() if k not in ("completion", "digest")}
                    for c in calls
                ],
            )
        )
    if len(modes) != 1:
        raise ValueError("separate live, replay and forced offline runs")
    mode = next(iter(modes))
    coverage = Counter(key["suite"] for key in keys.values())

    def stats(xs):
        calls = [c for x in xs for c in x["calls"]]
        paid = [c for c in calls if "reserved" in c]
        errors = Counter(e for x in xs for e in x["issues"])
        n, ok = len(xs), sum(x["passed"] for x in xs)
        return dict(
            n=n,
            passed=ok,
            pct=round(ok * 100 / n, 2) if n else None,
            status=dict(Counter(x["status"] for x in xs)),
            firstFailure=dict(Counter(x["issues"][0] for x in xs if x["issues"])),
            failures=dict(errors),
            p50ms=percentile([x["ms"] for x in xs], 0.5),
            p95ms=percentile([x["ms"] for x in xs], 0.95),
            attempts=len(paid),
            receipts=sum("actual" in c for c in paid),
            blockedOffline=sum(bool(c.get("blocked")) for c in calls),
            noCall=sum(not x["calls"] for x in xs),
            tokens={
                k: sum(c.get(k, 0) for c in paid) for k in ("pin", "pout", "cached")
            },
            apiSeconds=round(sum(c.get("ms", 0) for c in paid) / 1000, 3),
            measuredUSD=sum(c.get("actual", 0) for c in paid) / UNIT,
            unsettledUSD=sum(c["reserved"] for c in paid if "actual" not in c) / UNIT,
        )

    suites = {}
    for name, size in sorted(coverage.items()):
        xs = [x for x in rows if x["suite"] == name]
        d = stats(xs)
        d["planned"] = size
        d["targetMet"] = (
            mode == "live" and d["n"] == size and 100 * d["passed"] >= 95 * size
        )
        if name == "diet":
            d["totalKcalCorrect"] = sum(
                x["status"] == 200
                and not {"total_kcal", "contract"}.intersection(x["issues"])
                for x in xs
            )
        suites[name] = d
    by_tag = {}
    for x in rows:
        group = by_tag.setdefault(x["suite"] + "/" + x["tag"], [0, 0])
        group[0] += int(x["passed"])
        group[1] += 1
    return dict(
        mode=mode,
        requests=REQUEST_HASH,
        keys=KEY_HASH,
        engines=sorted(engines),
        scorer=hashlib.sha256(
            Path(__file__).with_name("score.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        total=stats(rows),
        suites=suites,
        groups=by_tag,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    data = [r for name in args.runs for r in read_jsonl(RUNS / (name + ".jsonl"))]
    result = summarize(data, {q["id"]: q for q in requests()}, answers())
    with (RUNS / (args.report + ".json")).open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(result["mode"], result["total"])
    for name, s in result["suites"].items():
        print(
            name,
            s["passed"],
            "/",
            s["n"],
            s["pct"],
            s["p50ms"],
            s["p95ms"],
            s["measuredUSD"],
            s["failures"],
        )


if __name__ == "__main__":
    main()
