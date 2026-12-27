#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-source scientific XML figure and caption extractor.

Supports both:
  1. Elsevier ScienceDirect XML (``<ce:figure>`` + ``<objects><object>``),
     using optional Elsevier TDM API credentials via environment variables.
  2. JATS / NLM / PubMed Central / Open-Access publisher XML (``<fig>`` +
     ``<graphic>``), with automatic resolution against the public PMC Open Data
     AWS S3 bucket, PLOS figure endpoints, and direct HTTPS image URLs.

All downloaded images are normalized to validated JPEG files via atomic writes
(optional Pillow conversion for PNG/WebP/GIF/TIFF).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import Request, urlopen

try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None


# ---------------------------------------------------------------------------
# Default configuration (can be overridden via environment variables or the
# `settings` dict passed by `v2.figure_downloader.process_paper_parallel`).
# ---------------------------------------------------------------------------
API_KEY = os.getenv("ELSEVIER_API_KEY", "")
INSTITUTION_TOKEN = os.getenv("ELSEVIER_INSTITUTION_TOKEN", "")

BASE_DIR = Path(__file__).resolve().parent
XML_INPUT = BASE_DIR / "data" / "sample_papers"
OUTPUT_DIR = BASE_DIR / "output" / "figures"

DOWNLOAD_IMAGES = True
IMAGE_QUALITY = "high"          # "high" or "standard"
FALLBACK_TO_STANDARD = True     # Fall back to standard resolution if high-res is absent
INCLUDE_GRAPHICAL_ABSTRACT = False

SAVE_CAPTION_TXT = True
SAVE_ORIGINAL_CAPTION_XML = True
SAVE_JSON = True
SAVE_CSV = True

SKIP_EXISTING_VALID_IMAGES = True
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 3
WAIT_BETWEEN_IMAGES_SECONDS = 0.5
RETRY_BACKOFF_SECONDS = 2.0

# XML namespaces used by Elsevier ScienceDirect articles
NS = {
    "ce": "http://www.elsevier.com/xml/common/dtd",
    "prism": "http://prismstandard.org/namespaces/basic/2.0/",
}
RETRIABLE_CODES = {429, 500, 502, 503, 504}
CSV_FIELDS = [
    "doi", "figure", "ref", "caption", "image_url",
    "image_file", "image_path", "caption_file", "caption_path",
    "caption_xml_file", "caption_xml_path",
    "image_quality", "status", "error",
]


# ---------------------------------------------------------------------------
# Identifier and XML format detection helpers
# ---------------------------------------------------------------------------
def safe_file_part(value: str) -> str:
    """Replace characters unsafe for filenames or directory names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._") or "paper"


def caption_text(element: ET.Element | None) -> str:
    """Extract normalized plain-text caption from an Elsevier <ce:caption> node."""
    if element is None:
        return ""
    paragraphs = element.findall(".//ce:simple-para", NS)
    if not paragraphs:
        paragraphs = [element]
    result = []
    for p in paragraphs:
        raw = "".join(p.itertext())
        normalized = re.sub(r"\s+", " ", raw).strip()
        if normalized:
            result.append(normalized)
    return "\n".join(result)


def get_doi(root: ET.Element, fallback_name: str) -> str:
    """Resolve article DOI from Elsevier prism:doi or JATS article-id metadata."""
    core = root.find("./{*}coredata")
    if core is not None:
        el = core.find("prism:doi", NS)
        if el is not None and el.text:
            return el.text.strip()
    for el in root.findall(".//prism:doi", NS):
        if el.text:
            return el.text.strip()
    for el in root.findall(".//{*}article-id"):
        if (el.get("pub-id-type") or "").strip().lower() == "doi" and el.text:
            return el.text.strip()
    return fallback_name


def _get_pmcid(root: ET.Element) -> str:
    """Extract normalized PMCID (e.g., PMC1234567) from JATS XML when present."""
    for el in root.findall(".//{*}article-id"):
        id_type = (el.get("pub-id-type") or "").strip().lower()
        if id_type in ("pmc", "pmcid") and el.text:
            raw = el.text.strip().upper()
            return raw if raw.startswith("PMC") else f"PMC{raw}"
    return ""


def _is_jats_xml(root: ET.Element) -> bool:
    """Distinguish JATS/NLM/PMC XML from Elsevier ScienceDirect XML."""
    if root.find(".//ce:figure", NS) is not None or root.find("./{*}objects/{*}object") is not None:
        return False
    return (
        root.find(".//{*}fig") is not None
        or root.find(".//{*}article-meta") is not None
        or root.find(".//{*}body") is not None
    )


# ---------------------------------------------------------------------------
# JATS / PMC figure parsing and Open-Data S3 asset resolution
# ---------------------------------------------------------------------------
def _jats_element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    raw = "".join(element.itertext())
    return re.sub(r"\s+", " ", raw).strip()


def _jats_caption_text(caption_el: ET.Element | None) -> str:
    if caption_el is None:
        return ""
    parts = []
    for child in caption_el:
        txt = _jats_element_text(child)
        if txt:
            parts.append(txt)
    if not parts:
        whole = _jats_element_text(caption_el)
        if whole:
            parts.append(whole)
    return "\n".join(parts)


def _graphic_href(element: ET.Element) -> str:
    """Extract the xlink:href or href target from a JATS <graphic> element."""
    for g in element.findall(".//{*}graphic"):
        for k, v in g.attrib.items():
            if (k == "href" or k.endswith("}href")) and v and v.strip():
                return v.strip()
    return ""


def _list_pmc_s3_assets(pmcid: str, timeout: int = 20) -> list[str]:
    """Query the public PMC Open Data AWS S3 bucket for an article's image keys."""
    if not pmcid:
        return []
    url = f"https://pmc-oa-opendata.s3.amazonaws.com/?list-type=2&prefix={quote(pmcid)}."
    try:
        req = Request(url, headers={"User-Agent": "SteelExtractionV2/1.0"}, method="GET")
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        s3_root = ET.fromstring(data)
        keys = [el.text.strip() for el in s3_root.findall(".//{*}Key") if el.text]
        return [
            k for k in keys
            if k.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".tif", ".tiff"))
        ]
    except Exception:
        return []


def _match_pmc_s3_key(href: str, s3_keys: list[str]) -> str:
    """Match a JATS graphic href to the best available image key in PMC S3."""
    if not href or not s3_keys:
        return ""
    target = Path(href).name
    target_lower = target.lower()
    target_stem = Path(target).stem.lower()
    # 1. Exact filename match
    for k in s3_keys:
        if Path(k).name.lower() == target_lower:
            return k
    # 2. Stem match preferring web-friendly raster formats
    preferred_exts = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".tif", ".tiff")
    stem_matches = [k for k in s3_keys if Path(k).stem.lower() == target_stem]
    if stem_matches:
        stem_matches.sort(
            key=lambda k: preferred_exts.index(Path(k).suffix.lower())
            if Path(k).suffix.lower() in preferred_exts
            else 99
        )
        return stem_matches[0]
    # 3. Substring stem match (e.g., Fig1_HTML vs Fig1)
    for k in s3_keys:
        if target_stem and target_stem in Path(k).stem.lower():
            return k
    return ""


def _resolve_jats_image_url(
    href: str,
    *,
    doi: str = "",
    pmcid: str = "",
    s3_keys: list[str] | None = None,
    base_url: str = "",
) -> str:
    """Resolve a JATS graphic href to a downloadable absolute HTTP(S) URL."""
    if not href:
        return ""
    if href.startswith("http://") or href.startswith("https://"):
        return href
    if href.startswith("//"):
        return "https:" + href
    if href.lower().startswith("info:doi/10.1371/"):
        fig_id = href.split("info:doi/", 1)[1]
        return f"https://journals.plos.org/plosone/article/figure/image?size=large&id={quote(fig_id, safe='')}"
    if doi.startswith("10.1371/") and not href.startswith("http"):
        fig_id = href if href.startswith("10.1371/") else f"{doi}.{href}"
        return f"https://journals.plos.org/plosone/article/figure/image?size=large&id={quote(fig_id, safe='')}"
    if pmcid and s3_keys:
        matched_key = _match_pmc_s3_key(href, s3_keys)
        if matched_key:
            return f"https://pmc-oa-opendata.s3.amazonaws.com/{quote(matched_key, safe='/')}"
    if base_url:
        return urljoin(base_url, href)
    return ""


def _get_jats_figures_and_assets(
    root: ET.Element,
    doi: str,
    *,
    include_graphical_abstract: bool = True,
    download_images: bool = True,
    timeout: int = 20,
) -> tuple[list[dict], dict]:
    """Parse all JATS <fig> elements and map each locator to its resolved image URL."""
    pmcid = _get_pmcid(root)
    base_url = ""
    for el in root.findall(".//{*}self-uri"):
        for k, v in el.attrib.items():
            if (k == "href" or k.endswith("}href")) and v and v.startswith(("http://", "https://")):
                base_url = v.strip()
                break
        if base_url:
            break

    fig_elements = root.findall(".//{*}fig")
    need_pmc_s3 = bool(
        download_images
        and pmcid
        and any(
            (href := _graphic_href(f))
            and not href.startswith(("http://", "https://", "//", "info:doi/10.1371/"))
            for f in fig_elements
        )
    )
    s3_keys = _list_pmc_s3_assets(pmcid, timeout=timeout) if need_pmc_s3 else []

    figures = []
    assets = {}
    seen_locators = set()
    used_stems = set()

    for idx, fig in enumerate(fig_elements, start=1):
        fig_type = (fig.get("fig-type") or "").strip().lower()
        if "graphical" in fig_type and not include_graphical_abstract:
            continue
        locator = (fig.get("id") or f"fig_{idx}").strip()
        if locator in seen_locators:
            locator = f"{locator}_{idx}"
        seen_locators.add(locator)

        label_el = fig.find("./{*}label")
        caption_el = fig.find("./{*}caption")
        label = _jats_element_text(label_el) or f"Fig. {idx}"
        caption = _jats_caption_text(caption_el)

        num_match = re.search(r"(\d+)", label) or re.search(r"(\d+)", locator)
        stem = f"Fig_{int(num_match.group(1))}" if num_match else safe_file_part(locator)
        if stem in used_stems:
            stem = f"{stem}_{idx}"
        used_stems.add(stem)

        href = _graphic_href(fig)
        url = _resolve_jats_image_url(
            href,
            doi=doi,
            pmcid=pmcid,
            s3_keys=s3_keys,
            base_url=base_url,
        )
        if url:
            assets[locator] = {"high": url}

        figures.append({
            "locator": locator,
            "label": label,
            "stem": stem,
            "caption": caption,
            "caption_xml": (
                ET.tostring(caption_el, encoding="unicode")
                if caption_el is not None else ""
            ),
        })

    return figures, assets


# ---------------------------------------------------------------------------
# Elsevier XML figure and object-asset parsing
# ---------------------------------------------------------------------------
def get_image_assets(root: ET.Element) -> dict:
    """Collect JPEG URLs from Elsevier <objects>; each locator stores high/standard URLs."""
    assets: dict = {}
    for obj in root.findall("./{*}objects/{*}object"):
        locator = obj.get("ref", "").strip()
        category = obj.get("category", "")
        mime = obj.get("mimetype", "")
        url = (obj.text or "").strip()
        if not locator or not url or mime != "image/jpeg":
            continue
        if category not in ("high", "standard"):
            continue
        assets.setdefault(locator, {})[category] = url
    return assets


def get_figures(root: ET.Element, include_graphical_abstract: bool | None = None) -> list[dict]:
    """Match each Elsevier <ce:figure> caption to the locator on its <ce:link>."""
    if include_graphical_abstract is None:
        include_graphical_abstract = INCLUDE_GRAPHICAL_ABSTRACT
    result = []
    seen = set()
    for figure in root.findall(".//ce:figure", NS):
        link = figure.find(".//ce:link", NS)
        if link is None:
            continue
        locator = link.get("locator", "").strip()
        if not locator or locator in seen:
            continue
        seen.add(locator)

        if locator.startswith("ga") and not include_graphical_abstract:
            continue

        label_el = figure.find("ce:label", NS)
        caption_el = figure.find("ce:caption", NS)
        label = caption_text(label_el)
        if not label:
            label = "Graphical Abstract" if locator.startswith("ga") else locator

        # Derive stable filename stem from locator ID rather than free-text label.
        if locator.startswith("gr") and locator[2:].isdigit():
            stem = "Fig_" + str(int(locator[2:]))
        elif locator.startswith("ga"):
            stem = "Graphical_Abstract"
        else:
            stem = safe_file_part(locator)

        result.append({
            "locator": locator,
            "label": label,
            "stem": stem,
            "caption": caption_text(caption_el),
            "caption_xml": (
                ET.tostring(caption_el, encoding="unicode")
                if caption_el is not None else ""
            ),
        })
    return result


# ---------------------------------------------------------------------------
# Image download, JPEG normalization, and summary export
# ---------------------------------------------------------------------------
def choose_url(asset: dict, image_quality: str | None = None, fallback_to_standard: bool | None = None) -> tuple[str, str]:
    """Return (url, actual_quality) according to quality preference and fallback policy."""
    preferred = str(image_quality or IMAGE_QUALITY).strip().lower()
    if preferred not in ("high", "standard"):
        raise ValueError('IMAGE_QUALITY must be either "high" or "standard"')
    if preferred in asset:
        return asset[preferred], preferred
    fallback = "standard" if preferred == "high" else "high"
    if FALLBACK_TO_STANDARD if fallback_to_standard is None else fallback_to_standard:
        if fallback in asset:
            return asset[fallback], fallback
    return "", ""


def is_jpeg(data: bytes) -> bool:
    """Check JPEG SOI magic bytes (FF D8 FF)."""
    return len(data) >= 3 and data[:3] == b"\xff\xd8\xff"


def existing_image_ok(path: Path) -> bool:
    """Verify an existing image file on disk is a valid non-empty JPEG."""
    if not path.exists() or path.stat().st_size < 3:
        return False
    with path.open("rb") as f:
        return is_jpeg(f.read(3))


def _convert_to_jpeg_bytes(data: bytes, received_type: str = "") -> bytes:
    """Return JPEG bytes directly or convert PNG/WebP/GIF/TIFF to RGB JPEG via Pillow."""
    if is_jpeg(data):
        return data
    if _PILImage is None:
        raise ValueError(
            f"HTTP 200 payload is not JPEG and Pillow is not installed for conversion (Content-Type={received_type!r})"
        )
    try:
        with _PILImage.open(io.BytesIO(data)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = _PILImage.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=92)
            out = buf.getvalue()
            if not is_jpeg(out):
                raise ValueError("Converted JPEG output failed magic-byte validation")
            return out
    except Exception as exc:
        raise ValueError(
            f"HTTP 200 image could not be decoded/converted to JPEG (Content-Type={received_type!r}): {exc}"
        ) from exc


def fetch_jpeg(
    url: str,
    target: Path,
    *,
    api_key: str | None = None,
    institution_token: str | None = None,
    request_timeout_seconds: int | None = None,
    max_retries: int | None = None,
    retry_backoff_seconds: float | None = None,
) -> int:
    """Download an image (Elsevier API or public OA URL), normalize to JPEG, and atomically persist it."""
    api_key = API_KEY if api_key is None else str(api_key)
    institution_token = INSTITUTION_TOKEN if institution_token is None else str(institution_token)
    request_timeout_seconds = (
        REQUEST_TIMEOUT_SECONDS
        if request_timeout_seconds is None
        else int(request_timeout_seconds)
    )
    max_retries = MAX_RETRIES if max_retries is None else int(max_retries)
    retry_backoff_seconds = (
        RETRY_BACKOFF_SECONDS
        if retry_backoff_seconds is None
        else float(retry_backoff_seconds)
    )
    host = (urlparse(url).hostname or "").lower()
    is_elsevier = "elsevier.com" in host or "sciencedirect.com" in host
    if is_elsevier:
        headers = {
            "X-ELS-APIKey": api_key.strip(),
            "Accept": "image/jpeg",
            "User-Agent": "SteelExtractionV2/1.0",
        }
        if institution_token.strip():
            headers["X-ELS-Insttoken"] = institution_token.strip()
    else:
        headers = {
            "Accept": "image/jpeg,image/png,image/webp,image/*;q=0.8,*/*;q=0.5",
            "User-Agent": "SteelExtractionV2/1.0 (Academic Literature Research)",
        }

    for attempt in range(max_retries + 1):
        try:
            req = Request(url, headers=headers, method="GET")
            with urlopen(req, timeout=request_timeout_seconds) as response:
                raw_data = response.read()
                received_type = response.headers.get("Content-Type", "")
            data = _convert_to_jpeg_bytes(raw_data, received_type=received_type)
            tmp_path = target.with_suffix(target.suffix + ".part")
            tmp_path.write_bytes(data)
            tmp_path.replace(target)  # Atomic rename prevents corrupted partial files on crash
            return len(data)
        except HTTPError as e:
            detail = ""
            try:
                detail = e.read(250).decode("utf-8", errors="replace")
            except Exception:
                pass
            error_message = f"HTTP {e.code}: {detail}"
            if e.code not in RETRIABLE_CODES or attempt >= max_retries:
                raise RuntimeError(error_message) from e
            # Honor numeric Retry-After headers when rate-limited (HTTP 429)
            retry_after = e.headers.get("Retry-After", "")
            try:
                delay = max(0.5, min(120.0, float(retry_after)))
            except ValueError:
                delay = retry_backoff_seconds * 2 ** attempt
            print(f"    Retrying after {delay:g}s (HTTP {e.code})")
            time.sleep(delay)
        except (URLError, TimeoutError, OSError) as e:
            if attempt >= max_retries:
                raise RuntimeError(f"Network or I/O error: {e}") from e
            delay = retry_backoff_seconds * 2 ** attempt
            print(f"    Network error; retrying after {delay:g}s")
            time.sleep(delay)
    raise RuntimeError("Exceeded maximum image download retries")


def write_summary(rows: list[dict], target_dir: Path, *, save_json: bool | None = None, save_csv: bool | None = None) -> None:
    """Persist per-article figure metadata to captions.json and/or captions.csv."""
    if SAVE_JSON if save_json is None else save_json:
        (target_dir / "captions.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if SAVE_CSV if save_csv is None else save_csv:
        with (target_dir / "captions.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def process_paper(xml_path: Path | str, output_dir: Path | str | None = None, *, settings: dict | None = None) -> list[dict]:
    """Extract one XML article's captions and sequentially download images to a paper folder.

    ``settings`` overrides API credentials and download options without mutating
    module globals, allowing safe concurrent reuse from the v2 pipeline.
    """
    settings = dict(settings or {})
    xml_path = Path(xml_path)
    output_root = Path(output_dir) if output_dir is not None else Path(OUTPUT_DIR)
    root = ET.parse(xml_path).getroot()
    doi = get_doi(root, xml_path.stem)
    folder = output_root / safe_file_part(doi)
    folder.mkdir(parents=True, exist_ok=True)

    if _is_jats_xml(root):
        figures, assets = _get_jats_figures_and_assets(
            root,
            doi,
            include_graphical_abstract=settings.get(
                "include_graphical_abstract", INCLUDE_GRAPHICAL_ABSTRACT
            ),
            download_images=bool(settings.get("download_images", DOWNLOAD_IMAGES)),
            timeout=int(settings.get("request_timeout_seconds", REQUEST_TIMEOUT_SECONDS)),
        )
    else:
        assets = get_image_assets(root)
        figures = get_figures(
            root,
            settings.get("include_graphical_abstract", INCLUDE_GRAPHICAL_ABSTRACT),
        )
    print(f"\nArticle: {doi} | Found {len(figures)} figure(s)")

    rows = []
    save_caption_txt = bool(settings.get("save_caption_txt", SAVE_CAPTION_TXT))
    save_caption_xml = bool(
        settings.get("save_original_caption_xml", SAVE_ORIGINAL_CAPTION_XML)
    )
    for fig in figures:
        ref = fig["locator"]
        stem = fig["stem"]
        txt_file = folder / f"{stem}.txt"
        caption_xml_file = folder / f"{stem}.caption.xml"
        jpg_file = folder / f"{stem}.jpg"

        if save_caption_txt:
            content = f'{fig["label"]}\n{fig["caption"] or "[No text caption in source XML]"}\n'
            txt_file.write_text(content, encoding="utf-8")
        if save_caption_xml and fig["caption_xml"]:
            caption_xml_file.write_text(fig["caption_xml"], encoding="utf-8")

        image_url, quality = choose_url(
            assets.get(ref, {}),
            settings.get("image_quality", IMAGE_QUALITY),
            settings.get("fallback_to_standard", FALLBACK_TO_STANDARD),
        )
        status = "captions_only"
        error = ""

        if settings.get("download_images", DOWNLOAD_IMAGES):
            if not image_url:
                status = "missing_image_url"
                error = "No matching image URL found in XML"
            elif SKIP_EXISTING_VALID_IMAGES and existing_image_ok(jpg_file):
                status = "already_exists"
                print(f"  Cached: {jpg_file.name}")
            else:
                try:
                    byte_count = fetch_jpeg(
                        image_url,
                        jpg_file,
                        api_key=settings.get("api_key"),
                        institution_token=settings.get("institution_token"),
                        request_timeout_seconds=settings.get("request_timeout_seconds"),
                        max_retries=settings.get("max_retries"),
                        retry_backoff_seconds=settings.get("retry_backoff_seconds"),
                    )
                    status = "downloaded"
                    print(f"  Downloaded: {jpg_file.name} ({byte_count / 1024:.1f} KB)")
                except (RuntimeError, ValueError) as exc:
                    status = "failed"
                    error = str(exc)
                    print(f"  Failed: {jpg_file.name} | {error}")
                time.sleep(
                    float(
                        settings.get(
                            "wait_between_images_seconds", WAIT_BETWEEN_IMAGES_SECONDS
                        )
                    )
                )

        rows.append({
            "doi": doi,
            "figure": fig["label"],
            "ref": ref,
            "caption": fig["caption"],
            "image_url": image_url,
            "image_file": jpg_file.name if status in ("downloaded", "already_exists") else "",
            "image_path": str(jpg_file.resolve()) if status in ("downloaded", "already_exists") else "",
            "caption_file": txt_file.name if save_caption_txt else "",
            "caption_path": str(txt_file.resolve()) if save_caption_txt else "",
            "caption_xml_file": caption_xml_file.name if save_caption_xml and fig["caption_xml"] else "",
            "caption_xml_path": str(caption_xml_file.resolve()) if save_caption_xml and fig["caption_xml"] else "",
            "image_quality": quality,
            "status": status,
            "error": error,
        })

    write_summary(
        rows,
        folder,
        save_json=settings.get("save_json", SAVE_JSON),
        save_csv=settings.get("save_csv", SAVE_CSV),
    )
    return rows


def main() -> None:
    if not XML_INPUT.exists():
        raise FileNotFoundError(f"XML_INPUT path does not exist: {XML_INPUT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if XML_INPUT.is_dir():
        xml_files = [
            p for p in XML_INPUT.rglob("*.xml")
            if not p.name.endswith(".caption.xml")
            and OUTPUT_DIR.resolve() not in p.resolve().parents
        ]
        xml_files.sort()
    else:
        xml_files = [XML_INPUT]
    if not xml_files:
        print("No XML files found.")
        return

    all_rows = []
    for xml in xml_files:
        try:
            all_rows.extend(process_paper(xml))
        except (ET.ParseError, OSError, ValueError) as exc:
            print(f"Parse failed: {xml.name} | {exc}")
            continue

    if len(xml_files) > 1:
        write_summary(all_rows, OUTPUT_DIR)

    downloaded = sum(row["status"] == "downloaded" for row in all_rows)
    skipped = sum(row["status"] == "already_exists" for row in all_rows)
    failed = sum(row["status"] in ("failed", "missing_image_url") for row in all_rows)
    print("\n================= DONE =================")
    print(f"Articles processed : {len(xml_files)}")
    print(f"Figures discovered : {len(all_rows)}")
    print(f"Images downloaded  : {downloaded}")
    print(f"Images cached      : {skipped}")
    print(f"Images failed      : {failed}")
    print(f"Output directory   : {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
