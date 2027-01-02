"""Published values for a weighed dish of which nothing else is known.

`FoodSearchEngine` answers only when its evidence tells which recipe was eaten. This module answers another question: what
do 식품의약품안전처 or 농촌진흥청 publish for a dish of exactly this name, on exactly the basis the user measured in? That is
an estimate for an unknown recipe. It is a type of its own, with its publisher, date, basis and known spread, and its
source is "db_estimate", never the "db" of the engine.

Only the catalog of the pinned checksum is read (`StandardTable.load`): a publisher's name in any other CSV proves nothing.
"""
from __future__ import annotations

import csv
import functools
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from engines.food.catalog import CATALOG, verify_catalog
from engines.food.food_canonical_index import FoodCanonicalIndex
from engines.food.food_engine import (
    _MACRO_KEYS,
    _PAREN_RE,
    _CsvNameLookup,
    _energy_profile,
    _is_complete_and_possible,
    _name_key,
    _same_macros,
    _values_differ,
)
from engines.food.food_query_normalization import build_food_search_queries
from engines.food.food_reranker import _CATEGORY_REP_NAMES
from engines.food.food_units import is_measure_unit, portion_confidence, preferred_basis_unit, resolve_portion_grams
from engines.log_redaction import sanitize_exception_for_log

logger = logging.getLogger(__name__)

SOURCE = "db_estimate"
PUBLISHERS = frozenset({"식품의약품안전처", "농촌진흥청(국가표준식품성분표)"})
_DISH = "음식"
# Loose packing and a little more water explain up to about twice the energy between 100 g and 100 ml, or between the
# listed variants of one dish. Beyond that the name covers several recipes, or a row is wrong, and nothing says which.
_MAX_RATIO = 2.0
# Cooked rice, porridge and noodles are mostly water: up to about 47 g of carbs per 100. Dry grain has 70 and more, so a
# row in between was not measured as eaten.
_GRAIN_DISHES = frozenset({"밥류", "죽 및 스프류", "면 및 만두류"})
_MAX_COOKED_GRAIN_CARBS = 50.0


@dataclass(frozen=True)
class StandardEstimate:
    """Published values of a dish scaled to the measured amount. `amount` is in `basis_unit`; g and ml are never mixed."""
    food_name: str
    amount: float
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    # where the values come from
    publisher: str
    published: str
    food_id: str
    basis_unit: str
    # how far they can be trusted; per 100 of the basis, so a share of the portion changes nothing here
    kcal_range: tuple[float, float]  # the dish and its listed variants, same unit
    variant_rows: int
    other_basis_differs: bool  # the table has the dish per 100 of the other unit too, with other values
    source: str = SOURCE


def _literal(name: str | None) -> str:
    return "".join((name or "").split()).casefold()


def _far_apart(energies: Iterable[float]) -> bool:
    energies = list(energies)
    return max(energies) > min(energies) * _MAX_RATIO


class StandardTable:
    """The published dish rows by their literal name."""

    def __init__(self, rows: Iterable[dict]):
        self._verified = False
        rows = list(rows)
        self._published = {row.get("food_id"): row for row in rows}
        self._names = _CsvNameLookup(FoodCanonicalIndex.from_rows(rows))
        self._family: dict[tuple[str, str], list[float]] = {}
        self._noted: set[str] = set()  # other names in the notes of a row, also those with a row of their own
        for records in self._names.named.values():
            for meta in (record.metadata for record in records):
                self._noted.update(_literal(other) for note in _PAREN_RE.findall(meta.get("name") or "")
                                   for other in re.split(r"[/,·]+", note))
                if meta.get("data_type") == _DISH and _is_complete_and_possible(meta):
                    self._family.setdefault((_literal(meta.get("rep_name")), meta["basis_unit"]), []).append(
                        _energy_profile(meta)[0])

    @classmethod
    def load(cls, path: Path = CATALOG) -> "StandardTable":
        """Raises for any file but the reviewed export of the public tables."""
        verify_catalog(path)
        table = cls(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"), newline="")))
        table._verified = True
        return table


    def measured_ingredient(self, name: str, grams: float) -> dict | None:
        """Use a single literal ingredient in the verified catalog, never a variant or a dish."""
        if not self._verified or not grams or grams <= 0:
            return None
        rows = self._names.named.get(_name_key(name), ())
        if len(rows) != 1:
            return None
        meta = rows[0].metadata
        if (meta.get("data_type") != "원재료성 식품" or _literal(meta["name"]) != _literal(name)
                or meta.get("basis_unit") != "g" or not _is_complete_and_possible(meta)):
            return None
        factor = grams / meta["basis_value"]
        return {key: round(meta[field] * factor, 1) for key, field in (
            ("protein_g", "protein_g"), ("carbs_g", "carb_g"), ("fat_g", "fat_g"), ("kcal", "kcal"))}

    def estimate(self, food_name: str | None, amount, unit: str | None, *, model_estimate: dict | None = None) -> Optional[StandardEstimate]:
        """The published values for a weight or volume of a dish called exactly `food_name`. None when the measure is
        not one, or no single checked row describes the named dish in the stated unit.
        use_reference is only for an explicitly measured mass with a checksum-verified catalog.
        It is a published estimate for that basis, not a claim about a particular recipe."""
        size = resolve_portion_grams(None, amount, unit)
        if not size or not is_measure_unit(unit) or portion_confidence(None, amount, unit) != "explicit":
            return None
        basis = preferred_basis_unit(unit)
        use_reference = model_estimate is not None
        if use_reference:
            if not self._verified or basis != "g":
                return None
            name = _literal(food_name)
            rows = [r.metadata for r in self._names.named.get(_name_key(food_name), ())]
            if not rows or any(_literal(r["name"]) != name or r["data_type"] != _DISH for r in rows):
                return None
            # Cooked cereal hydration is not established by a mass measurement.
            if any(r["major_category"] in {"김치류", "장아찌 및 절임류"} or
                   r["major_category"] == "밥류" and (r.get("fat_g") or 0) < 1 for r in rows):
                return None  # the measured mass can include brine or absorbed water
            # Two publications can describe different preparations. If the measured serving's
            # independent estimate already agrees with another recipe on every macro, preserve
            # that estimate. A volume row is NEVER used to supply grams or any nutrient.
            if _values_differ(rows) and any(
                r.get("basis_unit") != basis and not _values_differ([model_estimate, r])
                for r in rows
            ):
                return None
        else:
            rows = self._rows_of(food_name)
        own = [meta for meta in rows if meta["basis_unit"] == basis]
        others = [meta for meta in rows if meta["basis_unit"] != basis]
        if len(own) != 1 or not all(map(_is_complete_and_possible, rows)):
            return None  # a row that cannot be read cannot be ruled out either
        (meta,), published = own, self._published.get(own[0].get("food_id"), {})
        if published.get("source") not in PUBLISHERS or not published.get("ref_date"):
            return None
        profile = _energy_profile(meta)
        if _values_differ([{"kcal": profile[0]}, {"kcal": sum(profile[1:])}]) or self._is_too_dry(meta):
            return None
        other_profiles = [_energy_profile(other) for other in others]
        if not use_reference and any(_far_apart((profile[0], other[0])) or not _same_macros(profile, other) for other in other_profiles):
            return None  # another recipe of this name
        variants = self._family[_literal(meta["rep_name"]), basis]
        if not use_reference and _far_apart(variants):
            return None  # a name for a whole range of recipes (샐러드)
        factor = size / meta["basis_value"]  # first, as the engine does: one row never gives two roundings
        kcal, protein, carbs, fat = (round(meta[key] * factor, 1) for key in ("kcal", *_MACRO_KEYS))
        return StandardEstimate(
            food_name=meta["name"], amount=round(size, 3), kcal=kcal, protein_g=protein, carbs_g=carbs, fat_g=fat,
            publisher=published["source"], published=published["ref_date"], food_id=meta["food_id"], basis_unit=basis,
            kcal_range=(round(min(variants), 1), round(max(variants), 1)), variant_rows=len(variants),
            other_basis_differs=any(_values_differ([meta, other]) for other in others))

    @staticmethod
    def _is_too_dry(meta: dict) -> bool:
        return (meta.get("major_category") in _GRAIN_DISHES
                and meta["carb_g"] * 100.0 / meta["basis_value"] > _MAX_COOKED_GRAIN_CARBS)

    def _rows_of(self, food_name: str | None) -> list[dict]:
        """Every row of the one generic dish of this literal name; [] when the name is an alias, a drink category, one
        product or variant of a dish, or is used for another food as well."""
        key, spoken = _name_key(food_name), " ".join((food_name or "").split())
        if not key or build_food_search_queries(food_name) != [spoken]:
            return []  # an alias rule or a second spelling: the name is not the table's own
        if self._names.variant.get(key) or _literal(spoken) in self._noted:
            return []  # also a dish listed under a category, or another name of a different dish
        rows = [record.metadata for record in self._names.named.get(key, ())]
        generic = all(
            meta.get("data_type") == _DISH and _literal(meta["name"]) == _literal(meta.get("rep_name")) == _literal(spoken)
            and meta["rep_name"] not in _CATEGORY_REP_NAMES for meta in rows)
        return rows if generic and len({meta.get("major_category") for meta in rows}) == 1 else []


@functools.lru_cache(maxsize=1)
def standard_table() -> Optional[StandardTable]:
    """The table of the shipped catalog, or None when that is missing or not the reviewed file."""
    try:
        return StandardTable.load()
    except (OSError, ValueError) as exc:
        logger.warning("[standard_estimate] catalog not usable: %s", sanitize_exception_for_log(exc))
        return None
