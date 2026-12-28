"""Export only the standard nutrition lookup fields from the approved local data source."""

import csv
import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE_SHA256 = "56c821d3f17794702ed7a0a24f106c8ff321d2d318d9b7712b8bce610b31e596"
FIELDS = (
    "food_id", "name", "rep_name", "embed_text", "data_type", "major_category", "basis_value",
    "basis_unit", "kcal", "protein_g", "carb_g", "fat_g", "sugar_g", "fiber_g", "sodium_mg",
    "satfat_g", "source", "ref_date",
)


def export():
    source = DATA / "food_db" / "food_db_clean.csv"
    dest = DATA / "curated" / "food_standard.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected source. Review fields, provenance and nutrition data before updating.")
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key: row[key] for key in FIELDS} for row in csv.DictReader(handle)]
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} foods, SHA256 {hashlib.sha256(dest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    export()
