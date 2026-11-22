"""Derive per-piece grams of fried / snack dishes from MFDS multi-count dish rows.

Input : data/food_db/raw/식품의약품안전처_통합식품영양성분정보(음식)_*.csv (data.go.kr, MFDS 음식 DB)
Output: printed Python dict literal for engines/food/food_units.py MFDS_PIECE_GRAMS

Rows named "(N개입)", "N개", "(N개)" … with a real 식품중량 (the 100 g placeholder excluded) give
식품중량 / N grams per piece; the median per 대표식품명 is kept. Bakery multi-packs are mini breads
(단팥빵 6개입 -> 22 g, not a bakery 단팥빵), so names ending with 빵 / 바게트 are skipped, as are
rows naming a different cut than their 대표식품명 (닭다리튀김_봉 = wing drumettes), and
pieces under 15 g (crumbs / bite-size garnish) and slash-joined rep names ("파이/만주").

  python scripts/build_piece_weights.py
"""
from __future__ import annotations

import csv
import glob
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_GLOB = str(ROOT / "data" / "food_db" / "raw" / "식품의약품안전처_통합식품영양성분정보(음식)_*.csv")
_COUNT_RE = re.compile(r"(\d+)\s*(?:개입|개|피스|pcs|조각|알)\b|\((\d+)\s*(?:개입|개|피스|조각|알)\)")
_WEIGHT_RE = re.compile(r"([\d.]+)\s*g")
_PLACEHOLDER_G = 100.0
_MIN_PIECE_G = 15.0
# A row naming a different cut than its 대표식품명 is not a piece of that dish
# (닭다리튀김_봉 (5조각) is a wing drumette, 닭튀김_텐더 치킨(6조각) a tender, not a chicken piece).
_CUT_RE = re.compile(r"윙|봉|텐더|휠레|필레|너겟|날개|안심|순살")


def derive(path: str) -> dict[str, tuple[float, int]]:
    per: dict[str, list[float]] = {}
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        for row in csv.DictReader(handle):
            name = row.get("식품명") or ""
            m = _COUNT_RE.search(name)
            w = _WEIGHT_RE.match(row.get("식품중량") or "")
            if not m or not w:
                continue
            n = int(m.group(1) or m.group(2))
            g = float(w.group(1))
            # n = 1 only from an explicit single-piece row ("치킨다리 (1조각)")
            if n < 1 or n > 60 or g == _PLACEHOLDER_G:
                continue
            rep = row.get("대표식품명") or name.split("_")[0]
            specific = name.split("_", 1)[1] if "_" in name else ""
            cut = _CUT_RE.search(specific)
            if cut and cut.group(0) not in rep:
                continue
            per.setdefault(rep, []).append(g / n)
    out: dict[str, tuple[float, int]] = {}
    for rep, values in per.items():
        key = "".join(re.sub(r"\(.*?\)", "", rep).split())
        piece = round(statistics.median(values), 1)
        if "/" in key or len(key) < 2 or key.endswith(("빵", "바게트")) or piece < _MIN_PIECE_G:
            continue
        out[key] = (piece, len(values))
    return out


def main() -> int:
    files = sorted(glob.glob(RAW_GLOB))
    if not files:
        print(f"no input matching {RAW_GLOB}", file=sys.stderr)
        return 1
    table = derive(files[-1])
    print(f"# source: {Path(files[-1]).name}")
    print("MFDS_PIECE_GRAMS: dict[str, float] = {")
    for key in sorted(table):
        g, n = table[key]
        print(f'    "{key}": {g},  # n={n}')
    print("}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
