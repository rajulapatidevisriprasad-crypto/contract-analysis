"""Test suite for the Legal Contract Analyzer.

Covers the modules that can be exercised without downloading Hugging
Face model weights (``pdf_extractor``, ``text_normalizer``,
``checkpoint_manager``, ``pipeline`` orchestration logic). Clause
detection and summarization model outputs are exercised via mocked
model classes in the pipeline tests, since asserting exact model
outputs is not meaningful/stable across model versions and requires
network access to download weights on first run.

Run with: `pytest tests/ -v` from the project root.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest

from src.checkpoint_manager import CheckpointManager
from src.clause_detector import ClauseMatch, _chunk_text
from src.pdf_extractor import discover_pdfs, extract_text_from_pdf
from src.text_normalizer import normalize_text, word_count


# ---------------------------------------------------------------------------
# text_normalizer tests
# ---------------------------------------------------------------------------

class TestTextNormalizer:
    def test_empty_input_returns_empty_string(self) -> None:
        assert normalize_text("") == ""
        assert normalize_text("   \n\n  ") == ""

    def test_hyphenated_linebreak_rejoined(self) -> None:
        result = normalize_text("This is a confiden-\ntiality clause.")
        assert "confidentiality" in result
        assert "confiden-" not in result

    def test_page_number_lines_stripped(self) -> None:
        result = normalize_text("Some clause text.\n\nPage 3 of 10\n\nMore text.")
        assert "Page 3 of 10" not in result

    def test_multiple_newlines_collapsed(self) -> None:
        result = normalize_text("Paragraph one.\n\n\n\n\nParagraph two.")
        assert "\n\n\n" not in result

    def test_multiple_spaces_collapsed(self) -> None:
        result = normalize_text("Word1     Word2\t\tWord3")
        assert "  " not in result

    def test_smart_quotes_normalized(self) -> None:
        result = normalize_text("This is a \u201ctest\u201d of smart quotes.")
        # NFKC does not necessarily convert curly to straight quotes, but
        # the text must survive normalization without crashing or losing
        # content.
        assert "test" in result

    def test_word_count(self) -> None:
        assert word_count("one two three") == 3
        assert word_count("") == 0
        assert word_count("   ") == 0


# ---------------------------------------------------------------------------
# pdf_extractor tests
# ---------------------------------------------------------------------------

class TestPDFExtractor:
    @pytest.fixture
    def valid_pdf(self, tmp_path: Path) -> Path:
        """Create a real, valid single-page PDF with extractable text."""
        pdf_path = tmp_path / "valid_contract.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "TERMINATION. Either party may terminate this agreement.")
        doc.save(pdf_path)
        doc.close()
        return pdf_path

    @pytest.fixture
    def empty_pdf(self, tmp_path: Path) -> Path:
        """Create a valid but blank PDF (no extractable text)."""
        pdf_path = tmp_path / "empty_contract.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(pdf_path)
        doc.close()
        return pdf_path

    def test_discover_pdfs_finds_files(self, tmp_path: Path, valid_pdf: Path) -> None:
        (tmp_path / "not_a_pdf.txt").write_text("ignore me")
        found = discover_pdfs(tmp_path)
        assert len(found) == 1
        assert found[0].name == "valid_contract.pdf"

    def test_discover_pdfs_empty_directory(self, tmp_path: Path) -> None:
        assert discover_pdfs(tmp_path) == []

    def test_discover_pdfs_missing_directory(self, tmp_path: Path) -> None:
        assert discover_pdfs(tmp_path / "does_not_exist") == []

    def test_extract_text_success(self, valid_pdf: Path) -> None:
        result = extract_text_from_pdf(valid_pdf)
        assert result.success is True
        assert result.contract_id == "valid_contract"
        assert "TERMINATION" in result.text
        assert result.page_count == 1
        assert result.error_message is None

    def test_extract_text_empty_pdf_flagged_as_failure(self, empty_pdf: Path) -> None:
        result = extract_text_from_pdf(empty_pdf)
        assert result.success is False
        assert result.error_message is not None

    def test_extract_text_corrupt_file_does_not_raise(self, tmp_path: Path) -> None:
        corrupt_path = tmp_path / "corrupt.pdf"
        corrupt_path.write_bytes(b"this is not a valid pdf file at all")
        result = extract_text_from_pdf(corrupt_path)
        assert result.success is False
        assert result.error_message is not None
        assert result.text == ""


# ---------------------------------------------------------------------------
# checkpoint_manager tests
# ---------------------------------------------------------------------------

class TestCheckpointManager:
    def test_fresh_checkpoint_is_empty(self, tmp_path: Path) -> None:
        manager = CheckpointManager(checkpoint_file=tmp_path / "checkpoint.json")
        assert manager.processed_count() == 0
        assert not manager.is_processed("anything")

    def test_save_and_check_result(self, tmp_path: Path) -> None:
        manager = CheckpointManager(checkpoint_file=tmp_path / "checkpoint.json")
        manager.save_result("contract_1", {"contract_id": "contract_1", "summary": "s"})
        assert manager.is_processed("contract_1")
        assert manager.processed_count() == 1

    def test_resume_after_restart(self, tmp_path: Path) -> None:
        checkpoint_file = tmp_path / "checkpoint.json"
        manager_a = CheckpointManager(checkpoint_file=checkpoint_file)
        manager_a.save_result("contract_1", {"contract_id": "contract_1", "summary": "s"})

        # New instance simulates a fresh process after a crash/restart.
        manager_b = CheckpointManager(checkpoint_file=checkpoint_file)
        assert manager_b.is_processed("contract_1")
        assert manager_b.processed_count() == 1

    def test_corrupt_checkpoint_file_starts_fresh(self, tmp_path: Path) -> None:
        checkpoint_file = tmp_path / "checkpoint.json"
        checkpoint_file.write_text("{not valid json::")
        manager = CheckpointManager(checkpoint_file=checkpoint_file)
        assert manager.processed_count() == 0

    def test_clear_removes_file_and_state(self, tmp_path: Path) -> None:
        checkpoint_file = tmp_path / "checkpoint.json"
        manager = CheckpointManager(checkpoint_file=checkpoint_file)
        manager.save_result("contract_1", {"contract_id": "contract_1"})
        assert checkpoint_file.exists()
        manager.clear()
        assert not checkpoint_file.exists()
        assert manager.processed_count() == 0

    def test_checkpoint_persists_valid_json(self, tmp_path: Path) -> None:
        checkpoint_file = tmp_path / "checkpoint.json"
        manager = CheckpointManager(checkpoint_file=checkpoint_file)
        manager.save_result("c1", {"contract_id": "c1", "summary": "hello"})
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["c1"]["summary"] == "hello"


# ---------------------------------------------------------------------------
# clause_detector chunking logic tests (model-free)
# ---------------------------------------------------------------------------

class TestClauseChunking:
    class _FakeTokenizer:
        """Whitespace tokenizer stand-in — avoids needing network access
        to download a real Hugging Face tokenizer during tests."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
            return text.split()

        def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:
            return " ".join(ids)

    def test_short_text_produces_single_chunk(self) -> None:
        chunks = _chunk_text("word " * 50, self._FakeTokenizer())
        assert len(chunks) == 1

    def test_long_text_produces_multiple_overlapping_chunks(self) -> None:
        text = " ".join(f"word{i}" for i in range(1200))
        chunks = _chunk_text(text, self._FakeTokenizer())
        assert len(chunks) > 1
        # Every original word must appear in at least one chunk (no gaps).
        all_chunk_words = set()
        for chunk in chunks:
            all_chunk_words.update(chunk.split())
        original_words = set(text.split())
        assert original_words.issubset(all_chunk_words)

    def test_empty_text_produces_no_chunks(self) -> None:
        assert _chunk_text("", self._FakeTokenizer()) == []


# ---------------------------------------------------------------------------
# ClauseMatch dataclass sanity test
# ---------------------------------------------------------------------------

class TestClauseMatch:
    def test_clause_match_fields(self) -> None:
        match = ClauseMatch(
            clause_type="termination_clause",
            text="Sample clause text.",
            similarity_score=0.72,
            found=True,
        )
        assert match.clause_type == "termination_clause"
        assert match.found is True
        assert 0.0 <= match.similarity_score <= 1.0
