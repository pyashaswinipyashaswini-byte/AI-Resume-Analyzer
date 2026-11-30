"""PDF text extraction utilities using pypdf."""

import re
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def clean_extracted_text(text: str) -> str:
    """Normalize repeated spaces and line breaks into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def extract_text_from_pdf(source: str | Path | BinaryIO) -> str:
    """Extract and clean text from every page of a PDF path or byte stream."""
    try:
        reader = PdfReader(source)
    except (PdfReadError, OSError) as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    page_texts: list[str] = []
    for page in reader.pages:
        raw_text = page.extract_text() or ""
        cleaned_page = clean_extracted_text(raw_text)
        if cleaned_page:
            page_texts.append(cleaned_page)

    full_text = "\n".join(page_texts).strip()
    if not full_text:
        raise ValueError(
            "No selectable text was found in this PDF. "
            "It may be empty or a scanned image."
        )
    return full_text
