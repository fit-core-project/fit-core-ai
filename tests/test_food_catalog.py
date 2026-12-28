"""The deployed catalog must work in a tracked-only checkout, without a vector store."""

import csv
from pathlib import Path

import pytest

from engines.food import catalog, curated_products, food_engine, food_reranker


def test_all_consumers_read_the_reviewed_table():
    assert food_engine.FOOD_CSV_PATH == curated_products.GENERIC_FOOD_CSV == food_reranker._FOOD_DB_CSV_PATH
    assert catalog.verify_catalog() == 19_893
    with catalog.CATALOG.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len({row["food_id"] for row in rows}) == len(rows)
    assert {row["basis_unit"] for row in rows} == {"g", "ml"}
    assert "name_raw" not in rows[0] and "source" in rows[0]


def test_catalog_works_without_local_food_db(monkeypatch, tmp_path):
    monkeypatch.setattr(food_engine, "FOOD_DB_DIR", tmp_path / "no-vectors")
    monkeypatch.setattr(food_engine, "FOOD_CSV_PATH", catalog.CATALOG)
    engine = food_engine.FoodSearchEngine()
    assert engine.available
    soup = engine.search("소고기미역국", 150, "ml")
    assert (soup["source"], soup["basis_unit"], soup["kcal"]) == ("db", "ml", 30.0)
    # This catalog includes different recipes for the same name (61 kcal/100g and 19 kcal/100ml).
    assert engine.search("김치찌개", 100, "g") is None


def test_check_rejects_missing_or_changed_catalog(tmp_path):
    file = tmp_path / "catalog.csv"
    with pytest.raises(FileNotFoundError):
        catalog.verify_catalog(file)
    file.write_bytes(catalog.CATALOG.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        catalog.verify_catalog(file)


def test_build_checks_the_same_catalog():
    root = Path(__file__).resolve().parents[1]
    assert "python -m engines.food.catalog" in (root / "Dockerfile").read_text(encoding="utf-8")
    assert "data/food_db/" in (root / ".dockerignore").read_text(encoding="utf-8")
