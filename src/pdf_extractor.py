"""PDF discovery and text extraction for the Legal Contract Analyzer.

Uses PyMuPDF (``fitz``) to extract raw text from contract PDFs. Handles
corrupt files, encrypted files, and PDFs with no extractable text
(e.g. pure image scans) gracefully — a failure on one file never aborts
a batch run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from config.config import CONFIG
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ExtractionResult:
    """Result of attempting to extract text from a single PDF.

    Attributes:
        contract_id: Stable identifier for the contract, derived from the
            PDF filename stem (e.g. ``"acme_supply_agreement"``).
        file_path: Absolute path to the source PDF.
        text: Extracted raw text. Empty string on failure.
        page_count: Number of pages in the PDF (0 if it could not be
            opened).
        char_count: Length of ``text``.
        success: Whether extraction yielded usable text (at least
            ``CONFIG.pdf.min_extractable_chars`` characters).
        error_message: Human-readable failure reason, or ``None`` on
            success.
    """

    contract_id: str
    file_path: Path
    text: str
    page_count: int
    char_count: int
    success: bool
    error_message: str | None = None


def discover_pdfs(raw_dir: Path | None = None) -> List[Path]:
    """Find every PDF file inside the raw contracts directory.

    Args:
        raw_dir: Directory to scan. Defaults to ``CONFIG.paths.raw_dir``.

    Returns:
        List[Path]: Sorted list of absolute paths to ``.pdf`` files found
        directly inside ``raw_dir`` (non-recursive by design, matching
        the CUAD flat-file layout). Returns an empty list if the
        directory has no PDFs.
    """
    directory = raw_dir if raw_dir is not None else CONFIG.paths.raw_dir
    if not directory.exists():
        logger.warning("Raw contracts directory does not exist: %s", directory)
        return []

    pdf_paths = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in CONFIG.pdf.supported_extensions
    )
    logger.info("Discovered %d PDF file(s) in %s", len(pdf_paths), directory)
    return pdf_paths


def extract_text_from_pdf(pdf_path: Path) -> ExtractionResult:
    """Extract raw text from a single PDF file.

    Args:
        pdf_path: Path to the PDF file to process.

    Returns:
        ExtractionResult: Structured extraction outcome. Never raises —
        any failure (corrupt file, encrypted file, zero-text scan, etc.)
        is captured in ``success`` / ``error_message`` so batch
        processing can continue past bad files.
    """
    contract_id = pdf_path.stem

    try:
        document = fitz.open(pdf_path)
    except Exception as exc:  # noqa: BLE001 - we must not crash the batch
        logger.error("Failed to open PDF '%s': %s", pdf_path.name, exc)
        return ExtractionResult(
            contract_id=contract_id,
            file_path=pdf_path,
            text="",
            page_count=0,
            char_count=0,
            success=False,
            error_message=f"Failed to open PDF: {exc}",
        )

    try:
        if document.is_encrypted:
            # Attempt an empty-password unlock (common for CUAD-style
            # "protected but not really secret" contract exports).
            if not document.authenticate(""):
                logger.error("PDF '%s' is encrypted and could not be opened.", pdf_path.name)
                document.close()
                return ExtractionResult(
                    contract_id=contract_id,
                    file_path=pdf_path,
                    text="",
                    page_count=0,
                    char_count=0,
                    success=False,
                    error_message="PDF is encrypted and password-protected.",
                )

        page_count = document.page_count
        text_parts: List[str] = []
        for page in document:
            text_parts.append(page.get_text("text"))
        document.close()

    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to extract text from '%s': %s", pdf_path.name, exc)
        return ExtractionResult(
            contract_id=contract_id,
            file_path=pdf_path,
            text="",
            page_count=0,
            char_count=0,
            success=False,
            error_message=f"Text extraction error: {exc}",
        )

    full_text = "\n".join(text_parts)
    char_count = len(full_text.strip())
    success = char_count >= CONFIG.pdf.min_extractable_chars

    if not success:
        logger.warning(
            "PDF '%s' yielded only %d extractable characters "
            "(likely a scanned/image-only document with no OCR layer).",
            pdf_path.name,
            char_count,
        )

    return ExtractionResult(
        contract_id=contract_id,
        file_path=pdf_path,
        text=full_text,
        page_count=page_count,
        char_count=char_count,
        success=success,
        error_message=None if success else "Insufficient extractable text (possible scanned image PDF).",
    )


def extract_all(raw_dir: Path | None = None) -> List[ExtractionResult]:
    """Discover and extract text from every PDF in ``raw_dir``.

    Args:
        raw_dir: Directory to scan. Defaults to ``CONFIG.paths.raw_dir``.

    Returns:
        List[ExtractionResult]: One result per discovered PDF, in sorted
        filename order.
    """
    results: List[ExtractionResult] = []
    for pdf_path in discover_pdfs(raw_dir):
        results.append(extract_text_from_pdf(pdf_path))
    succeeded = sum(1 for r in results if r.success)
    logger.info("Extraction complete: %d/%d PDFs succeeded.", succeeded, len(results))
    return results


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.pdf_extractor`
    outcomes = extract_all()
    for outcome in outcomes:
        status = "OK" if outcome.success else "FAILED"
        print(f"[{status}] {outcome.contract_id}: {outcome.char_count} chars, "
              f"{outcome.page_count} pages")
    if not outcomes:
        print(f"No PDFs found in {CONFIG.paths.raw_dir}. "
              f"Add CUAD PDF contracts there to test extraction.")
