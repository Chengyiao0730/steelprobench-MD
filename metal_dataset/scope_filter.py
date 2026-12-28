"""Deterministic paper and record scope filters for the steel dataset.

This module deliberately does not call an LLM. It provides the article-level
screening vocabulary and the closed classification vocabulary used by the
base extractor and its post-processing gate.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Iterable


# No catch-all category is included. A record must map to one of these exact
# values to enter the downstream agents and final JSONL files.
ALLOWED_CLASSIFICATIONS: tuple[str, ...] = (
    "Carbon & Low-alloy Steels/IF",
    "Carbon & Low-alloy Steels/Ultra-low-carbon",
    "Carbon & Low-alloy Steels/Low-carbon/Mild",
    "Carbon & Low-alloy Steels/Medium-carbon",
    "Carbon & Low-alloy Steels/High-carbon",
    "Carbon & Low-alloy Steels/HSLA/Microalloyed",
    "Carbon & Low-alloy Steels/Weathering",
    "Carbon & Low-alloy Steels/Cr-Mo Alloy Steel",
    "Carbon & Low-alloy Steels/Ni-alloy Steel",
    "Carbon & Low-alloy Steels/Mn-alloy Steel",
    "Carbon & Low-alloy Steels/Boron Steel",
    "Advanced High-strength Steels/DP",
    "Advanced High-strength Steels/TRIP",
    "Advanced High-strength Steels/CP",
    "Advanced High-strength Steels/Martensitic",
    "Advanced High-strength Steels/Q&P",
    "Advanced High-strength Steels/TWIP",
    "Advanced High-strength Steels/Medium-Mn",
    "Advanced High-strength Steels/Press-hardening",
    "Advanced High-strength Steels/Bainitic AHSS",
    "Stainless Steels/Austenitic",
    "Stainless Steels/Ferritic",
    "Stainless Steels/Martensitic",
    "Stainless Steels/Duplex",
    "Stainless Steels/Precipitation-hardening",
    "Tool Steels/Carbon Tool",
    "Tool Steels/Cold-work",
    "Tool Steels/Hot-work",
    "Tool Steels/High-speed",
    "Tool Steels/Mold",
    "Bearing Steels/High-carbon Chromium",
    "Bearing Steels/Carburizing",
    "Bearing Steels/Stainless Bearing",
    "Spring Steels/Carbon Spring",
    "Spring Steels/Alloy Spring",
    "Spring Steels/Stainless Spring",
    "Heat-resistant & Creep-resistant Steels/Ferritic/Martensitic 9–12Cr",
    "Heat-resistant & Creep-resistant Steels/Austenitic",
    "Heat-resistant & Creep-resistant Steels/Boiler/Turbine",
    "Electrical Steels/Grain-oriented Silicon Steel",
    "Electrical Steels/Non-oriented Silicon Steel",
    "Structural & Service Steels/Structural/Construction",
    "Structural & Service Steels/Rebar",
    "Structural & Service Steels/Pipeline",
    "Structural & Service Steels/Pressure-vessel/Boiler",
    "Structural & Service Steels/Rail",
    "Structural & Service Steels/Shipbuilding/Bridge",
    "Structural & Service Steels/Wear-resistant/Hadfield",
    "Structural & Service Steels/Armor",
    "Specialty Steels/Maraging Steel",
    "Specialty Steels/Ultra-high-strength Steel",
)


# Aliases are only used to canonicalize a model's minor wording variation;
# the stored value is always one of ALLOWED_CLASSIFICATIONS.
_CLASS_ALIASES: dict[str, str] = {}


def _key(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.replace("–", "-").replace("—", "-").replace("−", "-")
    value = re.sub(r"\s+", " ", value).strip()
    return value


for _classification in ALLOWED_CLASSIFICATIONS:
    _CLASS_ALIASES[_key(_classification)] = _classification


def _add_alias(target: str, *aliases: str) -> None:
    for alias in aliases:
        _CLASS_ALIASES[_key(alias)] = target


_add_alias("Carbon & Low-alloy Steels/IF", "IF steel", "interstitial-free steel")
_add_alias("Carbon & Low-alloy Steels/Low-carbon/Mild", "mild steel", "low carbon steel")
_add_alias("Carbon & Low-alloy Steels/HSLA/Microalloyed", "hsla steel", "microalloyed steel")
_add_alias("Advanced High-strength Steels/DP", "dual phase steel", "dp steel", "dual-phase steel")
_add_alias("Advanced High-strength Steels/TRIP", "trip steel", "transformation-induced plasticity steel")
_add_alias("Advanced High-strength Steels/CP", "complex phase steel", "cp steel")
_add_alias("Advanced High-strength Steels/Q&P", "q&p steel", "qp steel", "quenching and partitioning steel")
_add_alias("Advanced High-strength Steels/TWIP", "twip steel")
_add_alias("Stainless Steels/Austenitic", "austenitic stainless steel")
_add_alias("Stainless Steels/Ferritic", "ferritic stainless steel")
_add_alias("Stainless Steels/Martensitic", "martensitic stainless steel")
_add_alias("Stainless Steels/Duplex", "duplex stainless steel")
_add_alias("Tool Steels/High-speed", "high speed steel", "hss")
_add_alias("Specialty Steels/Maraging Steel", "maraging steel")
_add_alias(
    "Heat-resistant & Creep-resistant Steels/Ferritic/Martensitic 9–12Cr",
    "9-12cr steel",
    "9-12 cr steel",
    "9-12% cr steel",
    "creep-resistant 9-12cr steel",
)
_add_alias(
    "Heat-resistant & Creep-resistant Steels/Austenitic",
    "heat-resistant austenitic steel",
    "creep-resistant austenitic steel",
)


def canonicalize_classification(value: Any) -> str | None:
    """Return a closed-vocabulary classification or ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    return _CLASS_ALIASES.get(_key(value))


# Broad metal vocabulary. The article screen uses title/abstract/body text,
# but ignores reference-list fields where possible.
STRONG_METAL_TERMS: tuple[str, ...] = (
    "steel",
    "steels",
    "iron",
    "ferrous",
    "alloy",
    "alloys",
    "metallic",
    "metallurgy",
    "metallurgical",
    "stainless",
)
METAL_CONTEXT_TERMS: tuple[str, ...] = (
    "rolling",
    "forging",
    "extrusion",
    "annealing",
    "quenching",
    "tempering",
    "austenit",
    "martensit",
    "ferrit",
    "bainit",
    "pearlit",
    "recrystallization",
    "welding",
    "carburizing",
    "nitriding",
    "tensile strength",
    "yield strength",
    "elongation",
    "hardness",
    "microstructure",
    "phase transformation",
    "phase diagram",
    "metallography",
    "ebsd",
    "sem",
    "tem",
    "xrd",
)
STEEL_TERMS: tuple[str, ...] = (
    "steel",
    "steels",
    "stainless steel",
    "carbon steel",
    "alloy steel",
    "if steel",
    "hsla",
    "ahss",
    "dual phase steel",
    "dp steel",
    "trip steel",
    "complex phase steel",
    "cp steel",
    "q&p steel",
    "qp steel",
    "twip steel",
    "medium-mn steel",
    "tool steel",
    "bearing steel",
    "spring steel",
    "rail steel",
    "pipeline steel",
    "electrical steel",
    "maraging steel",
    "press-hardening steel",
    "press hardening steel",
    "9cr steel",
    "12cr steel",
)
EXCLUDED_NON_STEEL_TERMS: tuple[str, ...] = (
    "cast iron",
    "gray iron",
    "grey iron",
    "ductile iron",
    "nodular iron",
    "white iron",
    "malleable iron",
    "adi",
    "high-entropy alloy",
    "high entropy alloy",
    "hea",
    "metallic glass",
    "amorphous alloy",
    "fe-based amorphous",
    "fe based amorphous",
    "fe-based superalloy",
    "fe based superalloy",
    "ni-based superalloy",
    "ni based superalloy",
)
_EXCLUDED_RECORD_TERMS: tuple[str, ...] = (
    "cast iron",
    "gray iron",
    "grey iron",
    "ductile iron",
    "nodular iron",
    "white iron",
    "malleable iron",
    "high-entropy alloy",
    "high entropy alloy",
    "metallic glass",
    "amorphous alloy",
    "fe-based amorphous",
    "fe based amorphous",
    "fe-based superalloy",
    "fe based superalloy",
    "superalloy",
    "super-alloy",
)


def _iter_text(value: Any, location: str = "", *, skip_references: bool = True):
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            key_norm = _key(key_text).replace("-", "_")
            if skip_references and key_norm in {
                "references",
                "reference",
                "bibliography",
                "ref_list",
                "reference_list",
            }:
                continue
            child_location = f"{location}.{key_text}" if location else key_text
            if isinstance(child, str) and child.strip():
                yield child_location, child
            else:
                yield from _iter_text(child, child_location, skip_references=skip_references)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _iter_text(child, f"{location}[{index}]", skip_references=skip_references)
    elif isinstance(value, str) and value.strip():
        yield location, value


def _article_text(article: dict[str, Any]) -> str:
    source = dict(article)
    if isinstance(source.get("sections_tree"), list):
        source.pop("predata", None)
    parts: list[str] = []
    for _, text in _iter_text(source):
        parts.append(html.unescape(text))
    return "\n".join(parts)


def _primary_article_text(article: dict[str, Any]) -> str:
    """Return title/abstract-like text used to resolve mixed-material papers."""
    parts: list[str] = []
    for key, value in article.items():
        key_norm = _key(key)
        if key_norm in {
            "title",
            "article_title",
            "abstract",
            "summary",
            "highlights",
        }:
            parts.extend(text for _, text in _iter_text(value, key))
    for node in article.get("sections_tree", []) if isinstance(article.get("sections_tree"), list) else []:
        if not isinstance(node, dict):
            continue
        title = _key(str(node.get("title", "")))
        if any(term in title for term in ("abstract", "highlights")):
            parts.extend(text for _, text in _iter_text(node, "section"))
    return "\n".join(html.unescape(part) for part in parts)


def _find_terms(text: str, terms: Iterable[str]) -> list[str]:
    normalized = _key(text)
    hits: list[str] = []
    for term in terms:
        pattern = re.escape(_key(term)).replace(r"\ ", r"\s+")
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", normalized):
            hits.append(term)
    return hits


def screen_article(
    article: dict[str, Any],
    *,
    enabled: bool = True,
    strict_steel_scope: bool = True,
) -> dict[str, Any]:
    """Screen one article without an LLM.

    In strict mode, a metal article without a positive steel signal is skipped.
    In relaxed mode, any metal article proceeds to agent 1, while the closed
    record classification filter still prevents non-steel rows from output.
    """
    if not enabled:
        return {
            "enabled": False,
            "strict_steel_scope": strict_steel_scope,
            "eligible": True,
            "status": "screening_disabled",
            "reason": "screening_disabled",
            "metal_hits": [],
            "steel_hits": [],
            "excluded_hits": [],
        }
    text = _article_text(article)
    primary_text = _primary_article_text(article)
    strong_hits = _find_terms(text, STRONG_METAL_TERMS)
    context_hits = _find_terms(text, METAL_CONTEXT_TERMS)
    steel_hits = _find_terms(text, STEEL_TERMS)
    excluded_hits = _find_terms(text, EXCLUDED_NON_STEEL_TERMS)
    metal_score = len(strong_hits) * 3 + len(context_hits)
    metal_signal = bool(strong_hits) or len(context_hits) >= 2
    steel_signal = bool(steel_hits)

    primary_steel_signal = bool(_find_terms(primary_text, STEEL_TERMS))
    ambiguous_exclusion = bool(excluded_hits) and not primary_steel_signal

    if not metal_signal:
        status = "screened_out_non_metal"
        reason = "no_metal_signal"
        eligible = False
    elif strict_steel_scope and (not steel_signal or ambiguous_exclusion):
        status = "screened_out_non_steel"
        reason = "ambiguous_or_excluded_non_steel_material" if ambiguous_exclusion else "no_steel_signal"
        eligible = False
    else:
        status = "eligible"
        reason = "metal_and_steel_signal" if steel_signal else "metal_signal_relaxed_mode"
        eligible = True

    return {
        "enabled": True,
        "strict_steel_scope": bool(strict_steel_scope),
        "eligible": eligible,
        "status": status,
        "reason": reason,
        "metal_score": metal_score,
        "metal_hits": strong_hits + [hit for hit in context_hits if hit not in strong_hits],
        "steel_hits": steel_hits,
        "excluded_hits": excluded_hits,
    }


def filter_steel_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep only records with a valid closed-vocabulary steel class."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        identity_values: list[str] = []
        for key in (
            "material_name",
            "material_type",
            "material_family",
            "material_category",
            "material_description",
        ):
            value = record.get(key)
            if isinstance(value, str):
                identity_values.append(value)
        composition = record.get("elemental_composition")
        if isinstance(composition, dict):
            reported = composition.get("as_reported")
            if isinstance(reported, str):
                identity_values.append(reported)
        identity_text = " ".join(identity_values)
        excluded_hits = _find_terms(identity_text, _EXCLUDED_RECORD_TERMS)
        if re.search(r"(?<![a-z0-9])hea(?![a-z0-9])", _key(identity_text)):
            excluded_hits.append("HEA")
        if excluded_hits:
            rejected.append(
                {
                    "index": index,
                    "classification": record.get("classification"),
                    "reason": "explicitly_excluded_non_steel_material",
                    "excluded_hits": excluded_hits,
                }
            )
            continue
        canonical = canonicalize_classification(record.get("classification"))
        if canonical is None:
            rejected.append(
                {
                    "index": index,
                    "classification": record.get("classification"),
                    "reason": "missing_or_unmapped_steel_classification",
                }
            )
            continue
        copied = dict(record)
        copied["classification"] = canonical
        accepted.append(copied)
    return accepted, rejected

