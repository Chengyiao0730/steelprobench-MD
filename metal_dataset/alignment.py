"""Deterministic, article-local alignment for outputs from parallel agents."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


ENTITY_TYPES = {
    "materials": ("material_id", "material_registry", ("canonical_name", "material_name", "name", "material")),
    "samples": ("sample_id", "sample_registry", ("canonical_name", "sample_name", "name", "sample")),
    "measurements": (
        "measurement_id",
        "measurement_registry",
        ("canonical_name", "measurement_name", "name", "measurement"),
    ),
}


def align_article_outputs(
    article_plan: dict[str, Any],
    structured_extraction: dict[str, Any],
    research_principles: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Align materials, samples, and measurements without guessing ambiguities.

    The main agent may provide material/sample/measurement registries. Missing
    IDs are resolved only by a unique normalized match against canonical names
    or aliases. Unknown or ambiguous entities and broken cross-references are
    retained in output and listed in the alignment report.
    """
    extraction = deepcopy(structured_extraction)
    principles = deepcopy(research_principles)
    registries = {
        registry_key: _build_registry(article_plan.get(registry_key, []), id_key, name_keys)
        for _, (id_key, registry_key, name_keys) in ENTITY_TYPES.items()
    }
    registry_records = {
        registry_key: _records_by_id(article_plan.get(registry_key, []), id_key)
        for _, (id_key, registry_key, _) in ENTITY_TYPES.items()
    }

    unmatched: dict[str, list[dict[str, Any]]] = {
        "materials": [],
        "samples": [],
        "measurements": [],
        "principles": [],
        "broken_references": [],
    }
    entities_by_type: dict[str, dict[str, dict[str, Any]]] = {}

    for entity_name, (id_key, registry_key, name_keys) in ENTITY_TYPES.items():
        entities = extraction.get(entity_name, [])
        if not isinstance(entities, list):
            unmatched[entity_name].append({"reason": "expected_list"})
            entities = []
            extraction[entity_name] = entities
        entity_by_id: dict[str, dict[str, Any]] = {}
        for entity in entities:
            if not isinstance(entity, dict):
                unmatched[entity_name].append({"reason": "entity_not_object"})
                continue
            if entity_name == "materials":
                entity.setdefault("research_principles", [])
            entity_id = _string(entity.get(id_key))
            name = _first_string(entity, name_keys)
            if not entity_id and name:
                entity_id = _unique_id(name, registries[registry_key]) or ""
                if entity_id:
                    entity[id_key] = entity_id
            if entity_id:
                entity_by_id[entity_id] = entity
            elif name:
                entity["alignment_status"] = "unmatched_or_ambiguous"
                unmatched[entity_name].append(
                    {id_key: None, "name": name, "reason": "no_unique_registry_match"}
                )
        entities_by_type[entity_name] = entity_by_id

    material_ids = set(entities_by_type["materials"])
    sample_ids = set(entities_by_type["samples"])
    measurement_ids = set(entities_by_type["measurements"])
    for material in entities_by_type["materials"].values():
        material.setdefault("research_principles", [])

    for entity_name in ("samples", "measurements"):
        _, registry_key, _ = ENTITY_TYPES[entity_name]
        for entity_id, entity in entities_by_type[entity_name].items():
            registry_entity = registry_records[registry_key].get(entity_id, {})
            for ref_key in ("material_id", "sample_id"):
                if not _string(entity.get(ref_key)):
                    registry_ref = _string(registry_entity.get(ref_key))
                    if registry_ref:
                        entity[ref_key] = registry_ref
            if entity_name == "measurements":
                sample = entities_by_type["samples"].get(_string(entity.get("sample_id")), {})
                if not _string(entity.get("material_id")) and _string(sample.get("material_id")):
                    entity["material_id"] = sample["material_id"]

    for entity_name in ("samples", "measurements"):
        for entity_id, entity in entities_by_type[entity_name].items():
            for ref_key, valid_ids in (("material_id", material_ids), ("sample_id", sample_ids)):
                ref_value = _string(entity.get(ref_key))
                if ref_value and ref_value not in valid_ids:
                    unmatched["broken_references"].append(
                        {
                            "entity_type": entity_name,
                            "entity_id": entity_id,
                            "reference": ref_key,
                            "value": ref_value,
                        }
                    )

    findings = principles.get("research_principles", [])
    if not isinstance(findings, list):
        unmatched["principles"].append({"reason": "expected_list"})
        findings = []
        principles["research_principles"] = findings
    attached = 0
    for finding in findings:
        if not isinstance(finding, dict):
            unmatched["principles"].append({"reason": "finding_not_object"})
            continue
        material_id = _string(finding.get("material_id"))
        material_name = _first_string(finding, ("material_name", "material"))
        if not material_id and material_name:
            material_id = _unique_id(material_name, registries["material_registry"]) or ""
            if material_id:
                finding["material_id"] = material_id

        sample_id = _string(finding.get("sample_id"))
        sample_name = _first_string(finding, ("sample_name", "sample"))
        if not sample_id and sample_name:
            sample_id = _unique_id(sample_name, registries["sample_registry"]) or ""
            if sample_id:
                finding["sample_id"] = sample_id
        if not material_id and sample_id:
            sample_registry_record = registry_records["sample_registry"].get(sample_id, {})
            material_id = _string(sample_registry_record.get("material_id"))
            if not material_id:
                sample = entities_by_type["samples"].get(sample_id, {})
                material_id = _string(sample.get("material_id"))
            if material_id:
                finding["material_id"] = material_id

        referenced_measurements = finding.get("measurement_ids", [])
        if not referenced_measurements and finding.get("measurement_id"):
            referenced_measurements = [finding["measurement_id"]]
        if not isinstance(referenced_measurements, list):
            unmatched["broken_references"].append(
                {"finding_id": finding.get("finding_id"), "reference": "measurement_ids", "reason": "expected_list"}
            )
            referenced_measurements = []
        referenced_records = [
            registry_records["measurement_registry"].get(_string(reference), {})
            or entities_by_type["measurements"].get(_string(reference), {})
            for reference in referenced_measurements
        ]
        if not sample_id:
            sample_id = next(
                (_string(record.get("sample_id")) for record in referenced_records if _string(record.get("sample_id"))),
                "",
            )
            if sample_id:
                finding["sample_id"] = sample_id
        if not material_id:
            material_id = next(
                (_string(record.get("material_id")) for record in referenced_records if _string(record.get("material_id"))),
                "",
            )
            if not material_id and sample_id:
                sample_record = registry_records["sample_registry"].get(sample_id, {})
                sample = entities_by_type["samples"].get(sample_id, {})
                material_id = _string(sample_record.get("material_id")) or _string(sample.get("material_id"))
            if material_id:
                finding["material_id"] = material_id

        if material_id and material_id not in material_ids:
            unmatched["broken_references"].append(
                {"finding_id": finding.get("finding_id"), "reference": "material_id", "value": material_id}
            )
        if sample_id and sample_id not in sample_ids:
            unmatched["broken_references"].append(
                {"finding_id": finding.get("finding_id"), "reference": "sample_id", "value": sample_id}
            )
        for reference in referenced_measurements:
            if _string(reference) not in measurement_ids:
                unmatched["broken_references"].append(
                    {
                        "finding_id": finding.get("finding_id"),
                        "reference": "measurement_ids",
                        "value": reference,
                    }
                )

        if material_id in entities_by_type["materials"]:
            entities_by_type["materials"][material_id]["research_principles"].append(finding)
            attached += 1
        elif not material_id and str(finding.get("scope", "")).lower() in {"article", "paper"}:
            finding["alignment_status"] = "article_level"
        else:
            finding["alignment_status"] = "unmatched_material"
            unmatched["principles"].append(
                {
                    "finding_id": finding.get("finding_id"),
                    "material_id": material_id or None,
                    "material_name": material_name or None,
                    "reason": "no_unique_material_match",
                }
            )

    return (
        {"structured_extraction": extraction, "research_principles": principles},
        {
            "material_count": len(entities_by_type["materials"]),
            "sample_count": len(entities_by_type["samples"]),
            "measurement_count": len(entities_by_type["measurements"]),
            "attached_principle_count": attached,
            "unmatched_materials": unmatched["materials"],
            "unmatched_samples": unmatched["samples"],
            "unmatched_measurements": unmatched["measurements"],
            "unmatched_principles": unmatched["principles"],
            "broken_references": unmatched["broken_references"],
        },
    )


def _build_registry(items: Any, id_key: str, name_keys: tuple[str, ...]) -> dict[str, set[str]]:
    aliases: dict[str, set[str]] = {}
    if not isinstance(items, list):
        return aliases
    for item in items:
        if not isinstance(item, dict):
            continue
        entity_id = _string(item.get(id_key))
        if not entity_id:
            continue
        names = [_first_string(item, name_keys)]
        item_aliases = item.get("aliases", [])
        if isinstance(item_aliases, list):
            names.extend(_string(alias) for alias in item_aliases)
        for name in names:
            normalized = _normalize_name(name)
            if normalized:
                aliases.setdefault(normalized, set()).add(entity_id)
    return aliases


def _records_by_id(items: Any, id_key: str) -> dict[str, dict[str, Any]]:
    if not isinstance(items, list):
        return {}
    return {
        entity_id: item
        for item in items
        if isinstance(item, dict) and (entity_id := _string(item.get(id_key)))
    }


def _normalize_name(value: str) -> str:
    return "".join(character.casefold() for character in value if character.isalnum())


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _first_string(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    return next((value for key in keys if (value := _string(item.get(key)))), "")


def _unique_id(name: str, aliases: dict[str, set[str]]) -> str | None:
    matches = aliases.get(_normalize_name(name), set())
    return next(iter(matches)) if len(matches) == 1 else None
