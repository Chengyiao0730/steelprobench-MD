"""Concurrent per-paper multi-source figure downloader for the v2 pipeline.

Reuses the XML figure parsing and JPEG normalization utilities from root
``xmldimg.py`` while downloading figures of the same article concurrently and
applying adaptive per-host rate pacing (fast for open CDNs such as PMC S3 /
J-STAGE / PLOS; polite for rate-limited publisher endpoints such as Elsevier
or Springer).
"""

from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import xmldimg


# Host substrings treated as high-throughput public CDNs (shorter pacing delay)
_OPEN_CDN_HOST_HINTS = (
    "s3.amazonaws.com",
    "jstage.jst.go.jp",
    "journals.plos.org",
    "ncbi.nlm.nih.gov",
)

# Thread-safe per-hostname next-allowed timestamp registry for polite rate pacing
_HOST_PACING_LOCK = threading.Lock()
_HOST_NEXT_ALLOWED: dict[str, float] = {}


def _adaptive_wait_seconds(url: str, settings: dict[str, Any]) -> float:
    """Return the minimum spacing between consecutive image requests to the same host."""
    host = (urlparse(url).hostname or "").lower()
    if any(hint in host for hint in _OPEN_CDN_HOST_HINTS):
        return float(settings.get("wait_open_cdn_seconds", 0.05))
    return float(
        settings.get(
            "wait_publisher_seconds",
            settings.get("wait_between_images_seconds", 0.3),
        )
    )


def _pace_host(url: str, wait_seconds: float) -> None:
    """Reserve a time slot for ``url``'s host so parallel workers do not burst the server."""
    if wait_seconds <= 0:
        return
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return
    sleep_for = 0.0
    with _HOST_PACING_LOCK:
        now = time.monotonic()
        next_ok = _HOST_NEXT_ALLOWED.get(host, 0.0)
        if next_ok > now:
            sleep_for = next_ok - now
            _HOST_NEXT_ALLOWED[host] = next_ok + wait_seconds
        else:
            _HOST_NEXT_ALLOWED[host] = now + wait_seconds
    if sleep_for > 0:
        time.sleep(sleep_for)


def process_paper_parallel(
    xml_path: Path | str,
    output_dir: Path | str,
    *,
    settings: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract figure captions and download images concurrently for one XML article."""
    settings = dict(settings or {})
    xml_path = Path(xml_path)
    output_root = Path(output_dir)
    root = ET.parse(xml_path).getroot()
    doi = xmldimg.get_doi(root, xml_path.stem)
    folder = output_root / xmldimg.safe_file_part(doi)
    folder.mkdir(parents=True, exist_ok=True)

    download_images = bool(settings.get("download_images", xmldimg.DOWNLOAD_IMAGES))
    include_ga = bool(
        settings.get("include_graphical_abstract", xmldimg.INCLUDE_GRAPHICAL_ABSTRACT)
    )
    timeout = int(settings.get("request_timeout_seconds", xmldimg.REQUEST_TIMEOUT_SECONDS))

    # Dispatch between JATS/PMC XML and Elsevier ScienceDirect XML formats
    if xmldimg._is_jats_xml(root):
        figures, assets = xmldimg._get_jats_figures_and_assets(
            root,
            doi,
            include_graphical_abstract=include_ga,
            download_images=download_images,
            timeout=timeout,
        )
    else:
        assets = xmldimg.get_image_assets(root)
        figures = xmldimg.get_figures(root, include_ga)

    save_caption_txt = bool(settings.get("save_caption_txt", xmldimg.SAVE_CAPTION_TXT))
    save_caption_xml = bool(
        settings.get("save_original_caption_xml", xmldimg.SAVE_ORIGINAL_CAPTION_XML)
    )
    image_quality = settings.get("image_quality", xmldimg.IMAGE_QUALITY)
    fallback_to_standard = settings.get(
        "fallback_to_standard", xmldimg.FALLBACK_TO_STANDARD
    )
    per_paper_workers = max(1, int(settings.get("per_paper_workers", 4)))

    def handle_one(idx_fig: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        """Persist caption artifacts and download/validate one figure image."""
        idx, fig = idx_fig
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

        image_url, quality = xmldimg.choose_url(
            assets.get(ref, {}),
            image_quality,
            fallback_to_standard,
        )
        status = "captions_only"
        error = ""

        if download_images:
            if not image_url:
                status = "missing_image_url"
                error = "No matching image URL found in source XML"
            elif xmldimg.SKIP_EXISTING_VALID_IMAGES and xmldimg.existing_image_ok(jpg_file):
                status = "already_exists"
            else:
                _pace_host(image_url, _adaptive_wait_seconds(image_url, settings))
                try:
                    xmldimg.fetch_jpeg(
                        image_url,
                        jpg_file,
                        api_key=settings.get("api_key"),
                        institution_token=settings.get("institution_token"),
                        request_timeout_seconds=timeout,
                        max_retries=settings.get("max_retries"),
                        retry_backoff_seconds=settings.get("retry_backoff_seconds"),
                    )
                    status = "downloaded"
                except (RuntimeError, ValueError) as exc:
                    status = "failed"
                    error = str(exc)

        row = {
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
        }
        return idx, row

    # Execute per-figure downloads in parallel while preserving original XML figure order
    indexed_rows: list[tuple[int, dict[str, Any]]] = []
    if len(figures) <= 1 or per_paper_workers <= 1 or not download_images:
        for item in enumerate(figures):
            indexed_rows.append(handle_one(item))
    else:
        workers = min(per_paper_workers, len(figures))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="v2-fig-item") as pool:
            futs = [pool.submit(handle_one, item) for item in enumerate(figures)]
            for fut in as_completed(futs):
                indexed_rows.append(fut.result())
        indexed_rows.sort(key=lambda pair: pair[0])

    rows = [row for _, row in indexed_rows]
    xmldimg.write_summary(
        rows,
        folder,
        save_json=settings.get("save_json", xmldimg.SAVE_JSON),
        save_csv=settings.get("save_csv", xmldimg.SAVE_CSV),
    )
    return rows
