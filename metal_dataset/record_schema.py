"""Canonical material-record shape and deterministic record-quality rules.

The language models are asked to emit this shape, but the normalizer is also
applied after every model stage so a malformed or abbreviated model response
cannot make the JSONL schema variable.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from copy import deepcopy
from typing import Any


# Version 3 removes the legacy top-level H..Bi columns.  Element chemistry is
# represented only by the structured elemental_composition object.
RECORD_SCHEMA_VERSION = 3


_SCALAR_FIELDS = (
    "doi",
    "material_name",
    "tensile_strength",
    "tensile_unit",
    "yield_strength",
    "yield_unit",
    "elongation",
    "elongation_unit",
    "classification",
    "process_description",
)

_NULLABLE_OBJECT_FIELDS = (
    "test_conditions",
)

_LIST_FIELDS = (
    "process_structured_summary",
    "mechanical_properties",
    "research_principles",
    "structural_phase_images",
    "source_evidence",
)

# Legacy flat element columns are accepted only when reading older results.
# Canonical output stores composition exclusively in elemental_composition.
_LEGACY_ELEMENT_FIELDS = (
    "H", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ca", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "As", "Y", "Zr", "Nb", "Mo", "Sn", "Sb", "La", "Ce", "Ta", "W",
    "Pb", "Bi",
)

# JSON objects are semantically unordered, but stable insertion order is
# useful for inspection, diffs, and downstream loaders.  This is the single
# canonical order used for material records written by the workflow.
RECORD_FIELD_ORDER = (
    "doi",
    "material_name",
    "tensile_strength",
    "tensile_unit",
    "yield_strength",
    "yield_unit",
    "elongation",
    "elongation_unit",
    "mechanical_properties",
    "elemental_composition",
    "classification",
    "process_description",
    "process_structured_summary",
    "test_conditions",
    "research_principles",
    "structural_phase_images",
    "source_evidence",
)

FINAL_METADATA_ORDER = (
    "schema_version",
    "article_id",
    "record_id",
    "record_order",
    "record_status",
    "source_verification",
    "manual_review_required",
    "manual_review_reasons",
    "rule_check",
    "filter_reasons",
    "errors",
    "repair_round",
    "repair_history",
    "pending_repair_stage",
)

_COMPOSITION_FIELD_ORDER = (
    "as_reported",
    "representation",
    "basis",
    "unit",
    "components",
)

_COMPOSITION_COMPONENT_ORDER = (
    "component",
    "value_type",
    "value",
    "unit",
)

_MECHANICAL_PROPERTY_ORDER = (
    "name",
    "value",
    "unit",
    "test_type",
    "condition",
    "source_text",
)


def _ordered_mapping(
    value: Mapping[str, Any],
    preferred_order: tuple[str, ...],
    *,
    keep_unknown: bool = True,
) -> dict[str, Any]:
    """Return a copy with preferred keys first and optionally retain extras."""
    ordered: dict[str, Any] = {}
    for key in preferred_order:
        if key in value:
            ordered[key] = value[key]
    if keep_unknown:
        for key, item in value.items():
            if key not in ordered:
                ordered[key] = item
    return ordered


def _composition_from_elements_alias(value: Any) -> dict[str, Any] | None:
    """Convert the common model alias ``elements`` to the stable composition shape."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        # Some older prompts returned the complete composition object under
        # ``elements``; preserve it when it already has composition keys.
        if any(key in value for key in ("as_reported", "representation", "basis", "unit", "components")):
            return normalize_composition(value)
        components = [
            {
                "component": str(key),
                "value_type": "numeric_value" if isinstance(item, (int, float)) else "text",
                "value": item,
                "unit": None,
            }
            for key, item in value.items()
        ]
        return normalize_composition({
            "as_reported": None,
            "representation": "numeric_composition" if components else None,
            "basis": "as_reported",
            "unit": None,
            "components": components,
        })
    if isinstance(value, list):
        components: list[dict[str, Any]] = []
        for raw in value:
            if not isinstance(raw, Mapping):
                components.append(raw)
                continue
            item = deepcopy(dict(raw))
            if "component" not in item:
                item["component"] = item.get("element") or item.get("symbol") or item.get("name")
            if "value_type" not in item:
                item["value_type"] = item.get("composition_basis") or item.get("basis")
            components.append(item)
        return normalize_composition({
            "as_reported": None,
            "representation": "numeric_composition",
            "basis": "as_reported",
            "unit": None,
            "components": components,
        })
    return normalize_composition(value)


def _meaningful(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in {
            "",
            "null",
            "none",
            "n/a",
            "na",
            "not reported",
            "not specified",
            "unknown",
        }
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def normalize_composition(value: Any) -> dict[str, Any] | None:
    """Return the stable composition object, preserving source notation."""
    if value is None:
        return None
    if isinstance(value, str):
        value = {
            "as_reported": value,
            "representation": "qualitative_text",
            "basis": "as_reported",
            "unit": None,
            "components": [],
        }
    if not isinstance(value, Mapping):
        return None
    composition = deepcopy(dict(value))
    composition.setdefault("as_reported", None)
    composition.setdefault("representation", None)
    composition.setdefault("basis", None)
    composition.setdefault("unit", None)
    components = composition.get("components")
    if not isinstance(components, list):
        components = []
    normalized_components: list[dict[str, Any]] = []
    for component in components:
        if isinstance(component, Mapping):
            item = deepcopy(dict(component))
        else:
            item = {"component": str(component), "value_type": "text", "value": component}
        item.setdefault("component", None)
        item.setdefault("value_type", None)
        item.setdefault("value", None)
        item.setdefault("unit", None)
        normalized_components.append(
            _ordered_mapping(item, _COMPOSITION_COMPONENT_ORDER, keep_unknown=False)
        )
    composition["components"] = normalized_components
    return _ordered_mapping(composition, _COMPOSITION_FIELD_ORDER, keep_unknown=False)


def normalize_mechanical_properties(value: Any) -> list[dict[str, Any]]:
    """Normalize list or legacy mapping forms to one deterministic array."""
    if value is None:
        return []
    raw_items: list[tuple[str | None, Any]] = []
    if isinstance(value, Mapping):
        # Accept both {name: {value, unit}} and a single item object.
        if "value" in value or "name" in value or "property" in value:
            raw_items.append((None, value))
        else:
            raw_items.extend((str(key), item) for key, item in value.items())
    elif isinstance(value, list):
        raw_items = [(None, item) for item in value]
    else:
        raw_items = [(None, value)]

    normalized: list[dict[str, Any]] = []
    for key, raw in raw_items:
        if isinstance(raw, Mapping):
            item = deepcopy(dict(raw))
        else:
            item = {"value": raw}
        name = item.get("name") or item.get("property") or item.get("label") or key
        item["name"] = name if _meaningful(name) else None
        item.setdefault("value", None)
        item.setdefault("unit", None)
        item.setdefault("test_type", None)
        item.setdefault("condition", None)
        item.setdefault("source_text", None)
        normalized.append(
            _ordered_mapping(item, _MECHANICAL_PROPERTY_ORDER, keep_unknown=False)
        )
    return normalized


def normalize_record_shape(record: Any) -> dict[str, Any]:
    """Fill all dataset fields without discarding model-specific extra fields."""
    result = deepcopy(dict(record)) if isinstance(record, Mapping) else {}
    # ``elements`` appeared in an earlier extraction contract.  Accept it as
    # input, but never expose it in the canonical output contract.
    if (
        ("elemental_composition" not in result or result.get("elemental_composition") is None)
        and "elements" in result
    ):
        result["elemental_composition"] = _composition_from_elements_alias(result.get("elements"))
    result.pop("elements", None)
    for field in _SCALAR_FIELDS:
        result.setdefault(field, None)
    for field in _NULLABLE_OBJECT_FIELDS:
        result.setdefault(field, None)
    if "elemental_composition" in result:
        result["elemental_composition"] = normalize_composition(result["elemental_composition"])
    else:
        result["elemental_composition"] = None
    # Keep compatibility with the original flat element fields when reading
    # older checkpoints, but normalize them into the composition object.
    if result["elemental_composition"] is None:
        legacy_components = [
            {
                "component": element,
                "value_type": "numeric_value",
                "value": result.get(element),
                "unit": None,
            }
            for element in _LEGACY_ELEMENT_FIELDS
            if _meaningful(result.get(element))
        ]
        if legacy_components:
            result["elemental_composition"] = {
                "as_reported": None,
                "representation": "legacy_element_fields",
                "basis": "as_reported",
                "unit": None,
                "components": legacy_components,
            }

    for field in _LEGACY_ELEMENT_FIELDS:
        result.pop(field, None)

    if not isinstance(result.get("process_structured_summary"), list):
        result["process_structured_summary"] = []
    result["mechanical_properties"] = normalize_mechanical_properties(
        result.get("mechanical_properties")
    )
    for field in ("research_principles", "structural_phase_images", "source_evidence"):
        if not isinstance(result.get(field), list):
            result[field] = []
    if result.get("test_conditions") is not None and not isinstance(
        result.get("test_conditions"), Mapping
    ):
        result["test_conditions"] = {"as_reported": result["test_conditions"]}
    return _ordered_mapping(result, RECORD_FIELD_ORDER)


def normalize_final_record(record: Any) -> dict[str, Any]:
    """Normalize data fields and all pipeline-owned output metadata fields."""
    result = normalize_record_shape(record)
    result["schema_version"] = RECORD_SCHEMA_VERSION
    result.setdefault("article_id", None)
    result.setdefault("record_id", None)
    result.setdefault("record_order", None)
    result.setdefault("record_status", None)
    verification = result.get("source_verification")
    if not isinstance(verification, Mapping):
        verification = {}
    result["source_verification"] = {
        "status": verification.get("status"),
        "summary": verification.get("summary"),
        "issues": verification.get("issues")
        if isinstance(verification.get("issues"), list)
        else [],
    }
    result["manual_review_required"] = bool(result.get("manual_review_required", False))
    if not isinstance(result.get("manual_review_reasons"), list):
        result["manual_review_reasons"] = []
    rule_check = result.get("rule_check")
    if not isinstance(rule_check, Mapping):
        rule_check = {}
    result["rule_check"] = {
        "completed": bool(rule_check.get("completed", False)),
        "passed": bool(rule_check.get("passed", False)),
        "warnings": rule_check.get("warnings")
        if isinstance(rule_check.get("warnings"), list)
        else [],
    }
    if not isinstance(result.get("filter_reasons"), list):
        result["filter_reasons"] = []
    if not isinstance(result.get("errors"), list):
        result["errors"] = []
    result["repair_round"] = int(result.get("repair_round", 0) or 0)
    if not isinstance(result.get("repair_history"), list):
        result["repair_history"] = []
    pending_stage = result.get("pending_repair_stage")
    result["pending_repair_stage"] = pending_stage if pending_stage in {
        "base_extraction", "principle_analysis", "image_analysis"
    } else None
    return _ordered_mapping(
        result,
        RECORD_FIELD_ORDER + FINAL_METADATA_ORDER,
        keep_unknown=False,
    )


def has_mechanical_properties(record: Mapping[str, Any]) -> bool:
    """A record qualifies when any primary or additional mechanical value exists."""
    for field in ("tensile_strength", "yield_strength", "elongation"):
        if _meaningful(record.get(field)):
            return True
    for item in normalize_mechanical_properties(record.get("mechanical_properties")):
        if _meaningful(item.get("value")):
            return True
    return False


def has_elemental_composition(record: Mapping[str, Any]) -> bool:
    composition = normalize_composition(record.get("elemental_composition"))
    if not composition:
        return False
    if _meaningful(composition.get("as_reported")):
        return True
    return any(
        _meaningful(item.get("component")) or _meaningful(item.get("value"))
        for item in composition.get("components", [])
        if isinstance(item, Mapping)
    )


def missing_record_requirements(record: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if not has_mechanical_properties(record):
        reasons.append("mechanical_properties_not_extracted")
    if not has_elemental_composition(record):
        reasons.append("elemental_composition_not_extracted")
    return reasons


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, str):
        text = unicodedata.normalize("NFKC", value)
        text = text.replace("–", "-").replace("—", "-").replace("−", "-")
        return re.sub(r"\s+", " ", text).strip().casefold()
    return value


def deduplication_key(record: Mapping[str, Any]) -> str:
    """Build a conservative same-article duplicate key.

    Research explanations, source evidence, and figure associations are not
    part of identity and are merged when two records are otherwise identical.
    """
    normalized = normalize_record_shape(record)
    identity = {
        "doi": normalized.get("doi"),
        "material_name": normalized.get("material_name"),
        "classification": normalized.get("classification"),
        "elemental_composition": _composition_identity(normalized.get("elemental_composition")),
        "process_description": normalized.get("process_description"),
        "process_structured_summary": normalized.get("process_structured_summary"),
        "test_conditions": normalized.get("test_conditions"),
        "tensile_strength": normalized.get("tensile_strength"),
        "tensile_unit": normalized.get("tensile_unit"),
        "yield_strength": normalized.get("yield_strength"),
        "yield_unit": normalized.get("yield_unit"),
        "elongation": normalized.get("elongation"),
        "elongation_unit": normalized.get("elongation_unit"),
        "mechanical_properties": sorted(
            normalized.get("mechanical_properties", []),
            key=lambda item: json.dumps(_canonical(item), ensure_ascii=False, sort_keys=True),
        ),
    }
    return json.dumps(_canonical(identity), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _composition_identity(composition: Any) -> Any:
    if not isinstance(composition, Mapping):
        return composition
    value = deepcopy(dict(composition))
    components = value.get("components")
    if isinstance(components, list):
        value["components"] = sorted(
            components,
            key=lambda item: json.dumps(_canonical(item), ensure_ascii=False, sort_keys=True),
        )
    return value


def _completeness_score(record: Mapping[str, Any]) -> int:
    normalized = normalize_record_shape(record)
    score = sum(1 for field in _SCALAR_FIELDS if _meaningful(normalized.get(field)))
    score += sum(1 for field in ("elemental_composition", "test_conditions") if normalized.get(field))
    score += len(normalized.get("process_structured_summary", []))
    score += len(normalized.get("mechanical_properties", [])) * 2
    score += len(normalized.get("research_principles", []))
    score += len(normalized.get("structural_phase_images", []))
    score += len(normalized.get("source_evidence", []))
    return score


def merge_duplicate_records(winner: dict[str, Any], duplicate: Mapping[str, Any]) -> dict[str, Any]:
    """Merge non-identity evidence arrays into the selected winner."""
    merged = normalize_record_shape(winner)
    other = normalize_record_shape(duplicate)
    for field in ("research_principles", "structural_phase_images", "source_evidence"):
        existing = merged.setdefault(field, [])
        seen = {
            json.dumps(_canonical(item), ensure_ascii=False, sort_keys=True)
            for item in existing
        }
        for item in other.get(field, []):
            marker = json.dumps(_canonical(item), ensure_ascii=False, sort_keys=True)
            if marker not in seen:
                existing.append(deepcopy(item))
                seen.add(marker)
    return merged


def choose_duplicate_groups(
    rows: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Return merged rows and loser->winner IDs for exact same-state duplicates."""
    groups: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    for record_id, row in rows.items():
        groups.setdefault(deduplication_key(row), []).append((record_id, row))

    updated = {record_id: normalize_record_shape(row) for record_id, row in rows.items()}
    duplicate_of: dict[str, str] = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        def winner_rank(item: tuple[str, Mapping[str, Any]]) -> tuple[int, int, int, int]:
            record_id, row = item
            verification = row.get("source_verification")
            verification_status = (
                str(verification.get("status", "")).casefold()
                if isinstance(verification, Mapping)
                else ""
            )
            review_rank = {
                "verified": 4,
                "supported": 4,
                "passed": 4,
                "completed": 4,
                "insufficient_source": 2,
                "needs_review": 1,
            }.get(verification_status, 0)
            row_status = str(row.get("record_status", "")).casefold()
            record_rank = {"completed": 3, "manual_review": 2, "partial": 1}.get(row_status, 0)
            return (
                review_rank,
                record_rank,
                _completeness_score(row),
                -int(row.get("record_order", 0) or 0),
            )

        winner_id, winner_row = max(
            group,
            key=winner_rank,
        )
        winner = updated[winner_id]
        for record_id, row in group:
            if record_id == winner_id:
                continue
            winner = merge_duplicate_records(winner, row)
            duplicate_of[record_id] = winner_id
        updated[winner_id] = winner
    return updated, duplicate_of

