"""Article identifiers shared by text conversion and figure extraction."""

from __future__ import annotations

import re


def normalize_doi(value: object) -> str | None:
    """Strip resolver prefixes without changing the spelling of the DOI suffix."""
    if not isinstance(value, str):
        return None
    doi = re.sub(
        r"^(?:doi\s*:\s*)?(?:https?://(?:dx\.)?doi\.org/)?",
        "", value.strip(), flags=re.IGNORECASE,
    ).strip()
    return doi if re.fullmatch(r"10\.\d+(?:\.\d+)*/\S+", doi) else None


def extract_article_doi(root) -> str | None:
    """Read article metadata only. Never use a DOI from a cited reference."""
    # Namespace wildcards work in both lxml and ElementTree. Elsevier's
    # coredata and JATS front matter take precedence over secondary metadata.
    article = root
    if root.tag.rsplit("}", 1)[-1] != "article":
        wrapped = root.find(".//{*}article")
        if wrapped is not None:
            article = wrapped
    for parent, path in (
        (root, ".//{*}coredata/{*}doi"),
        (article, "./{*}front/{*}article-meta/{*}article-id"),
        (article, "./{*}article-meta/{*}article-id"),
        (article, "./{*}article-id"),
        (article, "./{*}item-info/{*}doi"),
        (article, "./{*}head/{*}doi"),
        (article, "./{*}meta/{*}doi"),
        (article, "./{*}doi"),
        (root, "./{*}full-text-retrieval-response/{*}doi"),
        (root, "./{*}doi"),
    ):
        for node in parent.iterfind(path):
            if path.endswith("article-id") and (node.get("pub-id-type") or "").strip().lower() != "doi":
                continue
            doi = normalize_doi("".join(node.itertext()))
            if doi:
                return doi
    return None
