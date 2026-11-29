"""
Text extraction that never imports Paddle.

Native PDF pages use the same PyMuPDF spans as the full extractor. A page the
existing classifier would send to OCR (scanned, hidden text layer, garbled)
returns ``needs_ocr`` immediately. Word files return their paragraphs and
tables; a file with almost no text is handed to the full extractor so embedded
images are still read.
"""

from __future__ import annotations

import os
from typing import Any

from extractor.pdf_utils import (
    classify_page,
    extract_page_spans,
    open_pdf,
    reconstruct_text,
    spans_to_lines,
)

# Same threshold extract_docx uses before it OCRs embedded images.
_DOCX_MIN_TEXT_CHARS = 40


def fast_extract_file(path: str, *, filename: str | None = None) -> dict[str, Any]:
    name = (filename or path or "").lower()
    _, ext = os.path.splitext(name)
    if ext == ".pdf":
        return _fast_pdf(path, filename)
    if ext == ".docx":
        return _fast_docx(path, filename)
    if ext in {".png", ".jpg", ".jpeg"}:
        return _needs_ocr(filename)
    raise ValueError(f"Unsupported format: {ext or 'unknown'}. Accepted: PDF, PNG, JPG, DOCX")


def _needs_ocr(filename: str | None) -> dict[str, Any]:
    return {
        "ok": False,
        "needs_ocr": True,
        "filename": filename,
        "raw_text": "",
        "method": "needs_ocr",
        "ocr_confidence": None,
        "warnings": [],
    }


def _fast_pdf(path: str, filename: str | None) -> dict[str, Any]:
    doc = open_pdf(path)
    try:
        spans: list[dict[str, Any]] = []
        for page_index in range(doc.page_count):
            page = doc[page_index]
            kind = classify_page(page)
            if kind not in {"native", "empty"}:
                return _needs_ocr(filename)
            if kind == "native":
                spans.extend(extract_page_spans(page, page_index + 1))
        raw_text = reconstruct_text(spans_to_lines(spans))
        return {
            "ok": bool(raw_text.strip()),
            "needs_ocr": False,
            "filename": filename,
            "raw_text": raw_text,
            "method": "native",
            "ocr_confidence": None,
            "page_count": doc.page_count,
            "warnings": [],
        }
    finally:
        doc.close()


def _fast_docx(path: str, filename: str | None) -> dict[str, Any]:
    from docx import Document

    document = Document(path)
    parts: list[str] = []
    for para in document.paragraphs:
        text = (para.text or "").strip()
        if text:
            parts.append(text)
    for table_index, table in enumerate(document.tables, start=1):
        parts.append(f"--- table {table_index} ---")
        for row in table.rows:
            cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    body = "\n".join(parts).strip()
    if len(body) < _DOCX_MIN_TEXT_CHARS:
        return _needs_ocr(filename)
    return {
        "ok": True,
        "needs_ocr": False,
        "filename": filename,
        "raw_text": body,
        "method": "docx",
        "ocr_confidence": None,
        "page_count": 1,
        "warnings": [],
    }
