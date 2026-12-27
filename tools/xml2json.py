#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scientific XML-to-JSON converter supporting Elsevier and JATS/NLM/PMC formats.

Converts full-text scientific article ``.xml`` files into a unified structured
JSON representation containing:
  - ``sections_tree``: hierarchical tree of sections, paragraphs, and subsections
  - ``tables``: normalized CALS and HTML tables (label, caption, header, rows)
  - ``predata``: flattened per-top-level-section text blocks for legacy consumers

This module is invoked automatically by ``v2.xml_ingest`` via ``process_xml_file``
and can also be executed standalone from the command line.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from lxml import etree


# ---------------------------------------------------------------------------
# Low-level XML text and section extraction utilities
# ---------------------------------------------------------------------------
def extract_text(elem) -> str:
    """Flatten all descendant text and tail strings into whitespace-normalized prose."""
    if elem is None:
        return ""
    parts = []
    for node in elem.iter():
        if node.text:
            parts.append(node.text)
        if node.tail:
            parts.append(node.tail)
    return " ".join(" ".join(parts).split())


def extract_section_tree(section_elem) -> dict:
    """Recursively extract an Elsevier <section> hierarchy into a JSON-serializable dict."""
    title_elems = section_elem.xpath("./*[local-name()='section-title']")
    title = extract_text(title_elems[0]) if title_elems else ""

    paras = []
    for child in section_elem:
        if child.xpath("local-name()") == "para":
            paras.append(extract_text(child))
        elif child.xpath("local-name()") == "section":
            break

    subsections = []
    for child in section_elem:
        if child.xpath("local-name()") == "section":
            subsections.append(extract_section_tree(child))

    return {
        "title": title,
        "text": "\n".join(paras).strip(),
        "subsections": subsections,
    }


def get_top_level_sections(root) -> list:
    """Return top-level Elsevier <section> elements (those without a parent <section>)."""
    all_sections = root.xpath("//*[local-name()='section']")
    top_sections = []
    for sec in all_sections:
        parent = sec.getparent()
        if parent is None or parent.xpath("local-name()") != "section":
            top_sections.append(sec)
    return top_sections


def _extract_jats_section_tree(sec_elem) -> dict:
    """Recursively extract a JATS/NLM <sec> element into the unified section schema."""
    title_elems = sec_elem.xpath("./*[local-name()='title']")
    title = extract_text(title_elems[0]) if title_elems else ""

    paras = []
    subsections = []
    for child in sec_elem:
        lname = child.xpath("local-name()")
        if lname in ("p", "para"):
            txt = extract_text(child)
            if txt:
                paras.append(txt)
        elif lname == "list":
            for item in child.xpath(".//*[local-name()='list-item']"):
                txt = extract_text(item)
                if txt:
                    paras.append(txt)
        elif lname == "sec":
            subsections.append(_extract_jats_section_tree(child))

    return {
        "title": title,
        "text": "\n".join(paras).strip(),
        "subsections": subsections,
    }


def _extract_jats_sections_and_meta(root) -> tuple[str, str, list[dict]]:
    """Extract title, abstract, and hierarchical sections_tree from JATS / NLM XML."""
    title_el = root.xpath(".//*[local-name()='article-meta']//*[local-name()='article-title']")
    if not title_el:
        title_el = root.xpath(".//*[local-name()='article-title']")
    article_title = extract_text(title_el[0]) if title_el else ""

    abstract_els = root.xpath(".//*[local-name()='article-meta']/*[local-name()='abstract']")
    if not abstract_els:
        abstract_els = root.xpath(".//*[local-name()='abstract']")
    abstract_parts = [extract_text(a) for a in abstract_els if extract_text(a)]
    abstract_text = "\n".join(abstract_parts).strip()

    sections_tree = []
    intro_header_parts = [p for p in (article_title, abstract_text) if p]
    if intro_header_parts:
        sections_tree.append({
            "title": "Abstract",
            "text": "\n".join(intro_header_parts).strip(),
            "subsections": [],
        })

    bodies = root.xpath(".//*[local-name()='body']")
    body = bodies[0] if bodies else root

    top_secs = body.xpath("./*[local-name()='sec']")
    if top_secs:
        # Capture any loose introductory paragraphs placed directly under <body> before <sec>
        loose_paras = [
            extract_text(child)
            for child in body
            if child.xpath("local-name()") in ("p", "para") and extract_text(child)
        ]
        if loose_paras:
            sections_tree.append({
                "title": "Body",
                "text": "\n".join(loose_paras).strip(),
                "subsections": [],
            })
        for sec in top_secs:
            sections_tree.append(_extract_jats_section_tree(sec))
    else:
        # Fallback: locate nested top-level <sec> elements or flat <p> paragraphs
        all_secs = body.xpath(".//*[local-name()='sec']")
        if all_secs:
            for sec in all_secs:
                parent = sec.getparent()
                if parent is None or parent.xpath("local-name()") != "sec":
                    sections_tree.append(_extract_jats_section_tree(sec))
        else:
            flat_paras = [
                extract_text(p)
                for p in body.xpath(".//*[local-name()='p']")
                if extract_text(p)
            ]
            if flat_paras:
                sections_tree.append({
                    "title": "Body",
                    "text": "\n".join(flat_paras).strip(),
                    "subsections": [],
                })

    return article_title, abstract_text, sections_tree


# ---------------------------------------------------------------------------
# Table extraction (CALS and XHTML table formats)
# ---------------------------------------------------------------------------
def _extract_cals_table(table_elem, label: str = "", caption: str = "") -> dict | None:
    """Parse a CALS-formatted XML table (<tgroup>/<thead|tbody>/<row>/<entry>)."""
    tgroups = table_elem.xpath(".//*[local-name()='tgroup']")
    if not tgroups:
        return None
    tgroup = tgroups[0]
    header = []
    thead = tgroup.xpath("./*[local-name()='thead']")
    if thead:
        rows = thead[0].xpath("./*[local-name()='row']")
        if rows:
            entries = rows[0].xpath("./*[local-name()='entry']")
            header = [extract_text(e) for e in entries]

    rows_data = []
    tbody = tgroup.xpath("./*[local-name()='tbody']")
    if tbody:
        for row in tbody[0].xpath("./*[local-name()='row']"):
            entries = row.xpath("./*[local-name()='entry']")
            cells = [extract_text(e) for e in entries]
            if any(c.strip() for c in cells):
                rows_data.append(cells)

    return {
        "label": label,
        "caption": caption,
        "header": header,
        "rows": rows_data,
    }


def _extract_html_table(table_elem, label: str = "", caption: str = "") -> dict | None:
    """Parse an XHTML-formatted XML table (<thead>/<tbody>/<tr>/<th>/<td>)."""
    header = []
    thead = table_elem.xpath("./*[local-name()='thead']")
    if thead:
        tr_list = thead[0].xpath("./*[local-name()='tr']")
        if tr_list:
            # Keep the first non-empty header row as `header` and preserve sub-header rows in `rows`
            header_rows = []
            for tr in tr_list:
                cells = [extract_text(c) for c in tr.xpath("./*[local-name()='th' or local-name()='td']")]
                if any(c.strip() for c in cells):
                    header_rows.append(cells)
            if header_rows:
                header = header_rows[0]
                extra_header_rows = header_rows[1:]
            else:
                extra_header_rows = []
        else:
            extra_header_rows = []
    else:
        extra_header_rows = []

    rows_data = list(extra_header_rows)
    tbodies = table_elem.xpath("./*[local-name()='tbody']")
    body_trs = []
    if tbodies:
        for tb in tbodies:
            body_trs.extend(tb.xpath("./*[local-name()='tr']"))
    else:
        body_trs = table_elem.xpath("./*[local-name()='tr']")

    for tr in body_trs:
        cells = [extract_text(c) for c in tr.xpath("./*[local-name()='th' or local-name()='td']")]
        if not any(c.strip() for c in cells):
            continue
        if not header and tr.xpath("./*[local-name()='th']") and not tr.xpath("./*[local-name()='td']"):
            header = cells
        else:
            rows_data.append(cells)

    if not header and not rows_data:
        return None
    return {
        "label": label,
        "caption": caption,
        "header": header,
        "rows": rows_data,
    }


def _extract_jats_tables(root) -> list[dict]:
    """Extract all tables inside <table-wrap> containers as well as standalone <table> nodes."""
    tables = []
    seen_tables = set()

    for tw in root.xpath(".//*[local-name()='table-wrap']"):
        label_el = tw.xpath("./*[local-name()='label']")
        label = extract_text(label_el[0]) if label_el else ""
        cap_el = tw.xpath("./*[local-name()='caption']")
        caption = extract_text(cap_el[0]) if cap_el else ""

        cals = _extract_cals_table(tw, label=label, caption=caption)
        if cals is not None:
            tables.append(cals)
            for t in tw.xpath(".//*[local-name()='table']"):
                seen_tables.add(t)
            continue

        inner_tables = tw.xpath(".//*[local-name()='table']")
        for t in inner_tables:
            seen_tables.add(t)
            parsed = _extract_html_table(t, label=label, caption=caption)
            if parsed is not None:
                tables.append(parsed)

    # Also capture standalone <table> elements outside <table-wrap>
    for t in root.xpath(".//*[local-name()='table']"):
        if t in seen_tables:
            continue
        parsed = _extract_cals_table(t) or _extract_html_table(t)
        if parsed is not None:
            tables.append(parsed)

    return tables


def extract_tables(root) -> list[dict]:
    """Extract CALS tables from Elsevier ScienceDirect XML."""
    tables = []
    for table in root.xpath("//*[local-name()='table']"):
        label_elem = table.xpath("./*[local-name()='label']")
        label = extract_text(label_elem[0]) if label_elem else ""

        caption_elem = table.xpath(".//*[local-name()='simple-para']")
        caption = extract_text(caption_elem[0]) if caption_elem else ""

        parsed = _extract_cals_table(table, label=label, caption=caption)
        if parsed is not None:
            tables.append(parsed)
    return tables


def _is_jats_xml(root) -> bool:
    """Detect JATS / NLM / PMC / multi-source article XML vs Elsevier ScienceDirect XML."""
    has_elsevier_sec = bool(
        root.xpath("//*[local-name()='section']/*[local-name()='section-title' or local-name()='para']")
    )
    if has_elsevier_sec:
        return False
    return bool(
        root.xpath(".//*[local-name()='body']/*[local-name()='sec' or local-name()='p']")
        or root.xpath(".//*[local-name()='article-meta']")
        or root.xpath(".//*[local-name()='table-wrap']")
    )


def build_predata(sections_tree: list[dict]) -> list[str]:
    """Flatten each top-level section and its nested subsections into a numbered text block."""
    all_numbered = []

    def traverse(sec: dict, prefix: str) -> None:
        title = sec["title"]
        text = sec["text"]
        content = f"{prefix}. {title}".strip()
        if text:
            content += "\n" + text
        all_numbered.append((prefix, content))
        for i, sub in enumerate(sec["subsections"], start=1):
            traverse(sub, f"{prefix}.{i}")

    for idx, top_sec in enumerate(sections_tree, start=1):
        traverse(top_sec, str(idx))

    groups: dict[str, list[str]] = {}
    for number, content in all_numbered:
        top_level = number.split(".")[0]  # e.g., "1.2.3" -> "1"
        groups.setdefault(top_level, []).append(content)

    predata = []
    for top in sorted(groups.keys(), key=lambda x: int(x) if x.isdigit() else float("inf")):
        predata.append("\n\n".join(groups[top]))
    return predata


# ---------------------------------------------------------------------------
# Single-file converter (public entrypoint invoked by v2.xml_ingest)
# ---------------------------------------------------------------------------
def process_xml_file(xml_path: str | Path, output_dir: str | Path) -> None:
    """Parse one scientific XML file and write its structured JSON into ``output_dir``."""
    try:
        with open(xml_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content or not content.startswith("<"):
            print(f"[xml2json] Skipping invalid XML file: {xml_path}")
            return

        if not (
            content.lstrip().startswith("<article")
            or content.lstrip().startswith("<root")
            or content.lstrip().startswith("<?xml")
        ):
            content = f"<root>{content}</root>"

        # Disable entity resolution and network access for safe XML parsing
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        root = etree.fromstring(content.encode("utf-8"), parser=parser)

        if _is_jats_xml(root):
            _, _, sections_tree = _extract_jats_sections_and_meta(root)
            tables = _extract_jats_tables(root)
        else:
            top_sections = get_top_level_sections(root)
            sections_tree = [extract_section_tree(sec) for sec in top_sections]
            tables = extract_tables(root)

        predata = build_predata(sections_tree)
        result = {
            "sections_tree": sections_tree,
            "tables": tables,
            "predata": predata,
        }

        base_name = os.path.splitext(os.path.basename(xml_path))[0]
        output_path = os.path.join(str(output_dir), base_name + ".json")
        if predata:
            with open(output_path, "w", encoding="utf-8") as out_f:
                json.dump(result, out_f, ensure_ascii=False, indent=2)

            def count_all(sec_list: list[dict]) -> int:
                return sum(1 + count_all(sec["subsections"]) for sec in sec_list)

            total_secs = count_all(sections_tree)
            print(
                f"[xml2json] {os.path.basename(xml_path)} -> "
                f"sections={total_secs}, tables={len(tables)}, predata={len(predata)}"
            )
    except Exception as exc:
        print(f"[xml2json] Failed to convert {xml_path}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-convert scientific XML files to JSON.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/sample_papers"), help="Directory containing .xml files")
    parser.add_argument("--output-dir", type=Path, default=Path("output/converted_json"), help="Directory for output .json files")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.input_dir.is_dir():
        print(f"[xml2json] Input directory does not exist: {args.input_dir}")
        return

    xml_files = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(".xml"))
    if not xml_files:
        print(f"[xml2json] No .xml files found in {args.input_dir}")
        return

    existing_json = set(os.listdir(args.output_dir))
    converted = 0
    for filename in xml_files:
        stem = os.path.splitext(filename)[0]
        if f"{stem}.json" not in existing_json:
            process_xml_file(args.input_dir / filename, args.output_dir)
            converted += 1
    print(f"[xml2json] Completed: converted {converted} new XML file(s) -> {args.output_dir}")


if __name__ == "__main__":
    main()
