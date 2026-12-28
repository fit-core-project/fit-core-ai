"""The read-only standard food table included in the AI image."""

import hashlib
from pathlib import Path


CATALOG = Path(__file__).resolve().parents[2] / "data" / "curated" / "food_standard.csv"
CATALOG_SHA256 = "80d5f0b54f69792d418b424ac26bb6b70e61971b10542ed17f26159855d4b48f"


def verify_catalog(path: Path = CATALOG) -> int:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA256:
        raise ValueError("Food catalog checksum mismatch")
    return raw.count(b"\n") - 1


if __name__ == "__main__":
    print(f"Verified {verify_catalog()} standard foods")
