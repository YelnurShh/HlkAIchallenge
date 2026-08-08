"""
Extracts text from every PDF in the documents/ folder.

Design notes:
- The dataset intentionally contains noise: irrelevant document types (brand
  guides, incident reports, insurance memos), and at least one corrupted /
  empty PDF. The extractor must never crash the whole run on a single bad
  file - it records the failure and moves on.
- Three extraction strategies are tried in order, cheapest first:
    1. pdfplumber (fast, works for normal text PDFs)
    2. pypdf (fallback if pdfplumber chokes on the file structure)
    3. OCR via pdf2image + pytesseract (for scanned / image-only pages, or
       pages where the two text extractors return near-empty text)
- Results are cached to disk (cache/extracted.json) keyed by filename, so
  re-runs during development don't reprocess 90+ PDFs / re-run OCR.
"""
from __future__ import annotations
import json
import os
import sys
import glob
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("extract")

MIN_CHARS_BEFORE_OCR = 40  # if a page yields less text than this, try OCR


def _extract_pdfplumber(path: str) -> str | None:
    import pdfplumber
    try:
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)
    except Exception as e:
        log.debug("pdfplumber failed on %s: %s", path, e)
        return None


def _extract_pypdf(path: str) -> str | None:
    from pypdf import PdfReader
    try:
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        log.debug("pypdf failed on %s: %s", path, e)
        return None


def _extract_ocr(path: str) -> str | None:
    """Rasterize pages and OCR them. Used for scanned pages or files that
    fail both text extractors."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
        images = convert_from_path(path, dpi=200)
        parts = []
        for img in images:
            parts.append(pytesseract.image_to_string(img, lang="rus+eng"))
        return "\n".join(parts)
    except Exception as e:
        log.debug("OCR failed on %s: %s", path, e)
        return None


def extract_one(path: str) -> dict:
    """Returns {'text': str, 'method': str, 'ok': bool, 'error': str|None}"""
    if os.path.getsize(path) == 0:
        return {"text": "", "method": "none", "ok": False, "error": "empty file (0 bytes)"}

    text = _extract_pdfplumber(path)
    method = "pdfplumber"
    if not text or len(text.strip()) < MIN_CHARS_BEFORE_OCR:
        alt = _extract_pypdf(path)
        if alt and len(alt.strip()) > len((text or "").strip()):
            text, method = alt, "pypdf"

    if not text or len(text.strip()) < MIN_CHARS_BEFORE_OCR:
        ocr_text = _extract_ocr(path)
        if ocr_text and len(ocr_text.strip()) > len((text or "").strip()):
            text, method = ocr_text, "ocr"

    if not text:
        return {"text": "", "method": "none", "ok": False, "error": "all extraction methods failed"}
    return {"text": text, "method": method, "ok": True, "error": None}


def _extract_path(path: str) -> tuple[str, dict]:
    doc_id = Path(path).stem
    result = extract_one(path)
    result["path"] = path
    return doc_id, result


def extract_all(documents_dir: str, cache_path: str, force: bool = False, max_workers: int = 4) -> dict:
    """Local extraction is CPU-bound (pdfplumber/OCR), not I/O-bound like the
    LLM steps, so max_workers defaults low - raise it if the machine has
    more cores. With 200+ PDFs this still cuts wall-clock time noticeably,
    especially if any pages need OCR."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache: dict = {}
    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    pdf_files = sorted(glob.glob(os.path.join(documents_dir, "*.pdf")))
    log.info("Found %d PDF files in %s", len(pdf_files), documents_dir)

    todo = [p for p in pdf_files if force or Path(p).stem not in cache]
    changed = False
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_extract_path, p): p for p in todo}
            for fut in as_completed(futures):
                doc_id, result = fut.result()
                cache[doc_id] = result
                changed = True
                if not result["ok"]:
                    log.warning("  FAILED: %s (%s)", doc_id, result["error"])
                else:
                    log.info("  ok: %s via %s, %d chars", doc_id, result["method"], len(result["text"]))

    if changed:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)

    n_ok = sum(1 for v in cache.values() if v["ok"])
    log.info("Extraction complete: %d/%d documents readable", n_ok, len(cache))
    return cache


if __name__ == "__main__":
    documents_dir = sys.argv[1] if len(sys.argv) > 1 else "data/documents"
    cache_path = sys.argv[2] if len(sys.argv) > 2 else "cache/extracted.json"
    extract_all(documents_dir, cache_path, force="--force" in sys.argv)
