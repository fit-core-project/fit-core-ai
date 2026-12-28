"""Integrity of the curated supplement KB before it is rendered.

Two halves: malformed records must be refused by the schema, and the three shipped documents must hold
together as a set (kinds, ids, cross references, rendering).
"""
import copy
import json
import re
import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from engines.supplement.kb_documents import CURATED_KB_FILES, load_curated_kb_records
from engines.supplement.kb_schema import IngredientProfile, InteractionRule, SafetyRule

DOCUMENTS = Path(__file__).parents[1] / "data" / "documents"

MODELS = {
    "ingredient_profile": IngredientProfile,
    "interaction_rule": InteractionRule,
    "safety_rule": SafetyRule,
}
ID_PREFIXES = {"ingredient_profile": "ING", "interaction_rule": "INT", "safety_rule": "SAFE"}

# Only what each schema requires, plus the kind.
MINIMAL = {
    "ingredient_profile": {
        "type": "ingredient_profile",
        "id": "ING_SAMPLE",
        "name": "샘플",
        "aliases": ["sample", "샘플 별칭"],
        "category": "mineral",
    },
    "interaction_rule": {
        "type": "interaction_rule",
        "id": "INT_SAMPLE",
        "entity_a": {"type": "supplement_ingredient", "canonical": "sample a", "label": "샘플 A"},
        "entity_b": {"type": "drug_or_drug_class", "canonical": "sample b", "label": "샘플 B"},
        "interaction_type": "absorption_interference",
        "caution_level": "moderate",
    },
    "safety_rule": {
        "type": "safety_rule",
        "id": "SAFE_SAMPLE",
        "trigger_conditions": ["condition", "조건"],
        "affected_entities": ["sample", "샘플"],
        "risk": "샘플 위험 문구",
        "recommendation": "샘플 권고 문구",
        "caution_level": "high",
    },
}

REQUIRED_TEXT = [
    ("ingredient_profile", ("id",)),
    ("ingredient_profile", ("name",)),
    ("ingredient_profile", ("category",)),
    ("ingredient_profile", ("aliases", 1)),
    ("interaction_rule", ("id",)),
    ("interaction_rule", ("entity_a", "canonical")),
    ("interaction_rule", ("entity_a", "label")),
    ("interaction_rule", ("entity_b", "canonical")),
    ("interaction_rule", ("entity_b", "label")),
    ("safety_rule", ("id",)),
    ("safety_rule", ("trigger_conditions", 1)),
    ("safety_rule", ("affected_entities", 1)),
    ("safety_rule", ("risk",)),
    ("safety_rule", ("recommendation",)),
]

REQUIRED_KEYS = {
    "ingredient_profile": {"id", "name", "aliases", "category"},
    "interaction_rule": {"id", "entity_a", "entity_b", "interaction_type", "caution_level"},
    "safety_rule": {"id", "trigger_conditions", "affected_entities", "risk", "recommendation", "caution_level"},
}

WHITESPACE = ["", " ", "\t\r\n", "\u00a0", "\u3000"]
# str.strip() keeps all of these, yet a reader sees nothing.
INVISIBLE = [
    "\x00",
    "\u00ad",  # soft hyphen
    "\u200b",  # zero width space
    "\u200d",  # zero width joiner
    "\u2060",  # word joiner
    "\ufeff",  # byte order mark
    "\u115f",  # Hangul choseong filler
    "\u1160",  # Hangul jungseong filler
    "\u3164",  # Hangul filler
    "\uffa0",  # halfwidth Hangul filler
    "\u2800",  # blank braille pattern
    " \u200b\u3164\n",
]


def _with(kind, path, value):
    record = copy.deepcopy(MINIMAL[kind])
    target = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return record


def _without(kind, path):
    record = copy.deepcopy(MINIMAL[kind])
    target = record
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return record


def _errors(kind, record):
    with pytest.raises(ValidationError) as caught:
        MODELS[kind].model_validate(record)
    return caught.value.errors()


def _assert_only_error_at(kind, record, path):
    """Refused for the field under test and nothing else (list fields report the list itself)."""
    errors = _errors(kind, record)
    assert len(errors) == 1, errors
    loc = errors[0]["loc"]
    assert loc and loc == path[: len(loc)], errors


# ---------- malformed records ----------

@pytest.mark.parametrize("kind", MODELS)
def test_minimal_records_are_valid(kind):
    """Every rejection below starts from one of these, so the changed field is what gets refused."""
    record = MODELS[kind].model_validate(MINIMAL[kind])
    assert record.model_dump(mode="json", exclude_unset=True) == MINIMAL[kind]


@pytest.mark.parametrize("blank", WHITESPACE, ids=ascii)
@pytest.mark.parametrize("kind, path", REQUIRED_TEXT)
def test_whitespace_only_required_text_is_refused(kind, path, blank):
    _assert_only_error_at(kind, _with(kind, path, blank), path)


@pytest.mark.parametrize("blank", INVISIBLE, ids=ascii)
@pytest.mark.parametrize("kind, path", REQUIRED_TEXT)
def test_invisible_required_text_is_refused(kind, path, blank):
    _assert_only_error_at(kind, _with(kind, path, blank), path)


@pytest.mark.parametrize("kind", MODELS)
def test_invisible_id_in_a_json_document_is_refused(kind):
    """Same through the JSON parser, where the character arrives as an escape nobody notices in review."""
    payload = json.dumps(_with(kind, ("id",), "\u200b"))
    with pytest.raises(ValidationError):
        MODELS[kind].model_validate_json(payload)


@pytest.mark.parametrize(
    "kind, path",
    [(kind, (key,)) for kind, keys in REQUIRED_KEYS.items() for key in sorted(keys)]
    + [("interaction_rule", (side, key)) for side in ("entity_a", "entity_b") for key in ("type", "canonical", "label")],
)
def test_missing_required_field_is_refused(kind, path):
    record = _without(kind, path)
    _assert_only_error_at(kind, record, path)
    assert _errors(kind, record)[0]["type"] == "missing"


@pytest.mark.parametrize("value", [None, 7, ["ING_SAMPLE"], {"value": "ING_SAMPLE"}], ids=ascii)
@pytest.mark.parametrize("kind, path", REQUIRED_TEXT)
def test_required_text_of_another_shape_is_refused(kind, path, value):
    _assert_only_error_at(kind, _with(kind, path, value), path)


@pytest.mark.parametrize(
    "kind, path, value",
    [
        ("ingredient_profile", ("aliases",), []),
        ("ingredient_profile", ("aliases",), "sample"),
        ("ingredient_profile", ("timing",), "식후"),
        ("ingredient_profile", ("timing",), {"morning": "아침"}),
        ("ingredient_profile", ("cautions",), "주의"),
        ("ingredient_profile", ("caution",), ["오타로 만든 필드"]),
        ("interaction_rule", ("entity_a",), "sample a"),
        ("interaction_rule", ("entity_a",), [{"type": "supplement_ingredient", "canonical": "a", "label": "a"}]),
        ("interaction_rule", ("entity_b", "type"), "supplement"),
        ("interaction_rule", ("entity_b", "name"), "샘플"),
        ("interaction_rule", ("entity_c",), {"type": "condition", "canonical": "c", "label": "c"}),
        ("interaction_rule", ("interaction_type",), ""),
        ("interaction_rule", ("interaction_type",), "synergy"),
        ("interaction_rule", ("caution_level",), "Moderate"),
        ("safety_rule", ("trigger_conditions",), []),
        ("safety_rule", ("affected_entities",), "sample"),
        ("safety_rule", ("affected_entities",), {"sample": True}),
        ("safety_rule", ("caution_level",), None),
        ("safety_rule", ("source_refs",), "supplement_ingredient_profiles.json#ING_SAMPLE"),
    ],
)
def test_inconsistent_shape_is_refused(kind, path, value):
    errors = _errors(kind, _with(kind, path, value))
    assert {error["loc"][0] for error in errors} == {path[0]}


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("record", [None, [], "ING_SAMPLE", 1], ids=ascii)
def test_a_record_must_be_an_object(kind, record):
    _errors(kind, record)


@pytest.mark.parametrize(
    "type_", ["", " ", "\u200b", "drug_rule", "Ingredient_Profile", "safety_rule ", None, ["safety_rule"]], ids=ascii
)
@pytest.mark.parametrize("kind", MODELS)
def test_unknown_record_kind_is_refused(kind, type_):
    _assert_only_error_at(kind, _with(kind, ("type",), type_), ("type",))


# ---------- what must stay valid ----------

@pytest.mark.parametrize("kind", MODELS)
def test_public_schema_keeps_its_required_fields(kind):
    schema = MODELS[kind].model_json_schema()
    assert set(schema["required"]) == REQUIRED_KEYS[kind]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("blank", ["", " "], ids=ascii)
@pytest.mark.parametrize(
    "kind, optional_text, optional_lists",
    [
        ("ingredient_profile", (), ("common_uses", "spacing", "cautions", "high_risk_groups", "related_interactions")),
        ("interaction_rule", ("mechanism", "recommendation", "spacing_guidance"), ("consultation_required_when",)),
        ("safety_rule", ("when_to_consult", "evidence_summary"), ("source_refs",)),
    ],
)
def test_optional_blanks_stay_valid(kind, optional_text, optional_lists, blank):
    record = {**MINIMAL[kind], **{key: blank for key in optional_text}, **{key: [] for key in optional_lists}}
    if kind == "ingredient_profile":
        record["timing"] = {key: blank for key in ("general", "with_food", "before_bed", "exercise_related")}
    assert MODELS[kind].model_validate(record).model_dump(mode="json") == record


@pytest.mark.parametrize("text", ["C", "α", "B12", "+", "비타민 C", "비타민\u200bC", "\ufeff철분", "ㅋ", "\u1100\u1161"], ids=ascii)
@pytest.mark.parametrize("kind, path", REQUIRED_TEXT)
def test_visible_text_stays_valid_and_unchanged(kind, path, text):
    """Only text with nothing to see is refused; anything else is accepted exactly as written."""
    record = _with(kind, path, text)
    assert MODELS[kind].model_validate(record).model_dump(mode="json", exclude_unset=True) == record


# ---------- the shipped documents ----------

def _object_without_repeated_keys(pairs):
    keys = [key for key, _value in pairs]
    repeated = {key for key in keys if keys.count(key) > 1}
    assert not repeated, f"repeated keys {sorted(repeated)} in {dict(pairs).get('id')}"
    return dict(pairs)


def _shipped(kind):
    # json.loads silently keeps the last of two "type" or "id" keys, so refuse them while parsing
    text = (DOCUMENTS / CURATED_KB_FILES[kind]).read_text(encoding="utf-8")
    return json.loads(text, object_pairs_hook=_object_without_repeated_keys)


def _strings(value, path=()):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, (*path, index))


def _visible(text):
    # written apart from the schema's own check: a letter, number, sign or mark that is not a named blank
    return any(
        unicodedata.category(ch)[0] in "LNPS" and not re.search(r"FILLER|BLANK", unicodedata.name(ch, ""))
        for ch in text
    )


def test_every_curated_kind_has_a_schema():
    assert set(MODELS) == set(CURATED_KB_FILES)
    assert len(set(CURATED_KB_FILES.values())) == len(CURATED_KB_FILES)
    assert {kind: model.model_fields["type"].default for kind, model in MODELS.items()} == {kind: kind for kind in MODELS}


@pytest.mark.parametrize("kind", MODELS)
def test_shipped_records_conform_and_survive_validation_unchanged(kind):
    records = _shipped(kind)
    assert isinstance(records, list) and records
    for record in records:
        # the schema fills in a missing kind; the documents have to state it
        assert record.get("type") == kind, record.get("id")
        assert MODELS[kind].model_validate(record).model_dump(mode="json", exclude_unset=True) == record


@pytest.mark.parametrize("kind", MODELS)
def test_shipped_records_fit_no_other_kind(kind):
    for other in set(MODELS) - {kind}:
        for record in _shipped(kind):
            _errors(other, record)
            _errors(other, {**record, "type": other})


def test_shipped_ids_are_unique_and_name_their_kind():
    ids = [(kind, record["id"]) for kind in MODELS for record in _shipped(kind)]
    assert len({id_ for _kind, id_ in ids}) == len(ids)
    # the loader derives a profile's canonical name from its id by dropping "ING_"
    malformed = [id_ for kind, id_ in ids if not re.fullmatch(rf"{ID_PREFIXES[kind]}(_[A-Z0-9]+)+", id_)]
    assert malformed == []


@pytest.mark.parametrize("kind", MODELS)
def test_shipped_text_is_visible_and_clean(kind):
    for record in _shipped(kind):
        for path, text in _strings(record):
            where = (record["id"], path)
            if path[0] == "timing" and text == "":
                continue  # "nothing to say about this time of day"
            assert _visible(text), where
            assert text == text.strip(), where
            assert not [hex(ord(ch)) for ch in text if unicodedata.category(ch) in {"Cc", "Cf"}], where
            # retrieval compares substrings, so decomposed Hangul would never match a question
            assert unicodedata.is_normalized("NFC", text), where


def test_shipped_evidence_text_is_present_where_the_schema_allows_blanks():
    for record in _shipped("ingredient_profile"):
        assert record["timing"]["general"] and record["cautions"] and record["high_risk_groups"], record["id"]
    for record in _shipped("interaction_rule"):
        assert record["mechanism"] and record["recommendation"] and record["spacing_guidance"], record["id"]
        assert record["consultation_required_when"], record["id"]
    for record in _shipped("safety_rule"):
        assert record["when_to_consult"] and record["evidence_summary"], record["id"]


def test_shipped_cross_references_resolve():
    ids = {kind: {record["id"] for record in _shipped(kind)} for kind in MODELS}
    rules = ids["interaction_rule"] | ids["safety_rule"]
    dangling = [
        (record["id"], ref)
        for record in _shipped("ingredient_profile")
        for ref in record["related_interactions"]
        if ref not in rules
    ]
    targets = {f"{CURATED_KB_FILES[kind]}#{id_}" for kind in MODELS for id_ in ids[kind]}
    dangling += [
        (record["id"], ref) for record in _shipped("safety_rule") for ref in record["source_refs"] if ref not in targets
    ]
    assert dangling == []


def test_shipped_names_point_at_one_profile():
    owners = {}
    for record in _shipped("ingredient_profile"):
        for term in (record["name"], *record["aliases"]):
            owners.setdefault(term.casefold(), set()).add(record["id"])
    assert {term: ids for term, ids in owners.items() if len(ids) > 1} == {}


def test_shipped_rule_entities_are_usable():
    for record in _shipped("interaction_rule"):
        assert record["entity_a"]["canonical"] != record["entity_b"]["canonical"], record["id"]
    for record in _shipped("safety_rule"):
        # the loader joins these with commas and retrieval splits them again
        assert not [entity for entity in record["affected_entities"] if "," in entity], record["id"]


def test_every_shipped_record_is_rendered_with_its_required_text():
    """The loader skips records without an id and never validates, so compare against the raw files."""
    expected = [(kind, record) for kind in CURATED_KB_FILES for record in _shipped(kind)]
    loaded = load_curated_kb_records(DOCUMENTS)
    assert [(source, meta["id"]) for _text, meta, source in loaded] == [(kind, record["id"]) for kind, record in expected]

    for (text, meta, _source), (kind, record) in zip(loaded, expected):
        assert meta["type"] == kind
        assert f"ID: {record['id']}" in text.splitlines()
        for path, value in _strings(record):
            if path[0] != "type" and value:
                assert " ".join(value.split()) in text, (record["id"], path)
