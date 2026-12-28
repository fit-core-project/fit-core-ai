"""Aggregate diagnostics after an isolated offline replay of a packaged revision.

Never passes scoring keys, food IDs or targets to inference. Compares individual
items, not case pass counts. Reference scaling is explanatory only, not an input
to the normal grader and never a proposed runtime substitution.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import re
import subprocess
from unittest.mock import patch

from . import compare_csv
from .corpus import ROOT, RUNS, normalize, read_jsonl


def inspect_items(rows, table, originals):
    from .score import amount_ok, answers, diet, matches

    keys = answers()
    amounts = Counter()
    nutrients = Counter()
    basis_units = Counter()
    reference = Counter()
    conflicts = Counter()
    for code, row in rows.items():
        if row["suite"] != "diet" or not row["errors"]:
            continue
        expected = keys[code]["expected"]
        outputs = list(row["output"]["items"])
        calls = originals[code]["calls"]
        extracted = json.loads(calls[0]["completion"])["items"] if calls else []
        for ref in expected["items"]:

            def matching(items):
                return [p for p in items if matches(p["food_name"], ref["names"])]

            candidates = matching(outputs)
            if len(candidates) != 1:
                conflicts["missing_or_duplicate_final"] += 1
                continue
            item = candidates[0]
            outputs.remove(item)
            if not amount_ok(item, ref):
                raw = matching(extracted)
                if len(raw) != 1:
                    amounts["missing_or_duplicate_extraction"] += 1
                elif amount_ok(raw[0], ref):
                    amounts["initial_amount_and_unit_pass"] += 1
                    if any(
                        raw[0].get(k) is not None
                        for k in (
                            "consumed_amount",
                            "consumed_unit",
                            "consumed_fraction",
                        )
                    ):
                        amounts["of_these_with_consumption_fields"] += 1
                else:
                    amounts["initial_amount_or_unit_fail"] += 1
                continue

            def item_errors(value):
                return set(
                    diet({"items": [value]}, dict(items=[ref], meal=expected["meal"]))
                ) - {"total_kcal", "meal"}

            if not item_errors(item):
                continue
            source = table.get(ref["basis"])
            if source is None:
                conflicts["not_a_standard_table_food"] += 1
                continue
            name = (
                "same"
                if normalize(source["name"]) == normalize(item["food_name"])
                else "different"
            )
            nutrients[f"{item.get('source') or 'unset'}/{name}"] += 1
            basis_units[source["basis_unit"] + "/" + str(item.get("unit"))] += 1
            # Offline attribution only: are errors explained by the choice of nutrient row?
            scaled = dict(item, source="db")
            try:
                factor = ref["grams"] / float(source["basis_value"])
                for field in ("kcal", "carbs_g", "protein_g", "fat_g"):
                    column = "carb_g" if field == "carbs_g" else field
                    scaled[field] = round(float(source[column]) * factor, 1)
            except (TypeError, ValueError, ZeroDivisionError):
                reference["no_basis"] += 1
                continue
            reference["unexplained" if item_errors(scaled) else "consistent"] += 1
    return dict(
        portion_errors=amounts,
        nutrient_errors_on_correct_portions=nutrients,
        table_vs_reported_unit=basis_units,
        reference_sanity=reference,
        other=conflicts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="9bba8e9")
    commit = parser.parse_args().commit
    if not re.fullmatch("[a-f0-9]{7,40}", commit):
        parser.error("Expected a local commit hash")
    with patch.object(compare_csv, "PACKAGED", commit):
        label, summary, rows = compare_csv.run_one((commit, False))
    csv_bytes = subprocess.check_output(
        ["git", "show", f"{commit}:{compare_csv.CATALOG.as_posix()}"], cwd=ROOT
    )
    with io.TextIOWrapper(
        io.BytesIO(csv_bytes), encoding="utf-8-sig", newline=""
    ) as data:
        table = {record["food_id"]: record for record in csv.DictReader(data)}
    originals = {
        r["id"]: r
        for f in compare_csv.RUN_NAMES
        if f.startswith("live-d")
        for r in read_jsonl(RUNS / f)
    }
    print(label, json.dumps(summary))
    print(json.dumps(compare_csv.details(rows), ensure_ascii=False))
    print(json.dumps(inspect_items(rows, table, originals), ensure_ascii=False))


if __name__ == "__main__":
    main()
