"""Text normalization for raw PDF-extracted contract text.

Legal PDFs frequently contain artifacts from the extraction process:
hyphenated line-break words, inconsistent whitespace, mojibake/encoding
glitches, stray page-number/header lines, and smart-quote inconsistency.
This module cleans that up into normalized plain text suitable for both
embedding-based clause detection and summarization.
"""

from __future__ import annotations

import re
import unicodedata

import ftfy

from src.logger import get_logger

logger = get_logger(__name__)

# Matches a hyphen at end-of-line immediately followed by a lowercase
# continuation word start, e.g. "confiden-\ntiality" -> "confidentiality".
_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")

# Collapses 3+ consecutive newlines down to a paragraph break.
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Collapses runs of horizontal whitespace (spaces/tabs) into a single space.
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Standalone numeric page-number lines, e.g. "12" or "Page 12 of 40".
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(page\s+)?\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE | re.MULTILINE
)

# Control characters (except newline/tab) that sometimes leak through PDF
# extraction and break downstream tokenizers.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(raw_text: str) -> str:
    """Clean and normalize raw text extracted from a contract PDF.

    Pipeline:
        1. Fix encoding artifacts / mojibake (via ``ftfy``).
        2. Unicode-normalize to NFKC form (canonicalizes smart quotes,
           ligatures, full-width characters, etc.).
        3. Rejoin words split across a line-break hyphen.
        4. Strip standalone page-number lines.
        5. Remove stray control characters.
        6. Collapse redundant whitespace and blank lines.

    Args:
        raw_text: Unprocessed text as returned by
            ``src.pdf_extractor.extract_text_from_pdf``.

    Returns:
        str: Normalized, whitespace-clean text. Returns an empty string
        unchanged if ``raw_text`` is empty or whitespace-only.
    """
    if not raw_text or not raw_text.strip():
        return ""

    text = ftfy.fix_text(raw_text)
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)
    text = _PAGE_NUMBER_RE.sub("", text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)

    # Trim trailing whitespace on each line, then trim the whole block.
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()

    return text


def word_count(text: str) -> int:
    """Count whitespace-delimited words in ``text``.

    Args:
        text: Text to count words in.

    Returns:
        int: Number of words.
    """
    if not text:
        return 0
    return len(text.split())


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.text_normalizer`
    sample = (
        "This is a confiden-\ntiality clause.\n\n\n\n"
        "Page 12 of 40\n\n"
        "It   has     irregular\t\tspacing and a "
        "\u201csmart quote\u201d artifact."
    )
    cleaned = normalize_text(sample)
    print("--- BEFORE ---")
    print(repr(sample))
    print("--- AFTER ---")
    print(repr(cleaned))
    print(f"Word count: {word_count(cleaned)}")
