"""End-to-end pipeline orchestrator for the Legal Contract Analyzer.

Ties together PDF discovery, text extraction, normalization, clause
detection, summarization, checkpointing, and CSV/JSON export into a
single resumable batch process.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

from config.config import CONFIG
from src.checkpoint_manager import CheckpointManager
from src.clause_detector import ClauseDetector
from src.logger import get_logger
from src.pdf_extractor import discover_pdfs, extract_text_from_pdf
from src.summarizer import ContractSummarizer
from src.text_normalizer import normalize_text

logger = get_logger(__name__)


@dataclass
class ContractResult:
    """Final per-contract output record matching the project's export schema."""

    contract_id: str
    summary: str
    termination_clause: str
    confidentiality_clause: str
    liability_clause: str


def _build_error_result(contract_id: str, reason: str) -> ContractResult:
    """Construct a placeholder result for a contract that failed processing.

    Args:
        contract_id: Contract identifier.
        reason: Short human-readable failure reason, surfaced in every
            field so the failure is visible in the final CSV/JSON rather
            than silently dropped.

    Returns:
        ContractResult: Result record with the failure reason recorded
        in every text field.
    """
    message = f"[PROCESSING FAILED] {reason}"
    return ContractResult(
        contract_id=contract_id,
        summary=message,
        termination_clause=message,
        confidentiality_clause=message,
        liability_clause=message,
    )


class ContractAnalysisPipeline:
    """Orchestrates the full batch contract analysis workflow."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        fresh_run: bool = False,
    ) -> None:
        """Initialize the pipeline and lazily-loaded models.

        Args:
            raw_dir: Directory containing input PDF contracts. Defaults
                to ``CONFIG.paths.raw_dir``.
            checkpoint_manager: Optional pre-constructed
                ``CheckpointManager``. A new one is created if omitted.
            fresh_run: If True, clears any existing checkpoint before
                starting, forcing all contracts to be reprocessed.
        """
        self.raw_dir = raw_dir if raw_dir is not None else CONFIG.paths.raw_dir
        self.checkpoint = checkpoint_manager if checkpoint_manager is not None else CheckpointManager()

        if fresh_run:
            self.checkpoint.clear()

        # Models are loaded once, lazily, on first use — this keeps
        # `discover_pdfs`-only or dry-run invocations fast and avoids
        # loading multi-hundred-MB models when there is nothing to do.
        self._clause_detector: Optional[ClauseDetector] = None
        self._summarizer: Optional[ContractSummarizer] = None

    @property
    def clause_detector(self) -> ClauseDetector:
        """Lazily instantiate and cache the ClauseDetector."""
        if self._clause_detector is None:
            self._clause_detector = ClauseDetector()
        return self._clause_detector

    @property
    def summarizer(self) -> ContractSummarizer:
        """Lazily instantiate and cache the ContractSummarizer."""
        if self._summarizer is None:
            self._summarizer = ContractSummarizer()
        return self._summarizer

    def _process_single_pdf(self, pdf_path: Path) -> ContractResult:
        """Run the full per-contract pipeline: extract -> normalize -> analyze.

        Args:
            pdf_path: Path to the contract PDF.

        Returns:
            ContractResult: Structured analysis result. On any failure
            at any stage, returns an error-flagged result rather than
            raising, so one bad contract never aborts the whole batch.
        """
        contract_id = pdf_path.stem

        extraction = extract_text_from_pdf(pdf_path)
        if not extraction.success:
            logger.error(
                "Skipping analysis for '%s': %s",
                contract_id,
                extraction.error_message,
            )
            return _build_error_result(contract_id, extraction.error_message or "extraction failed")

        try:
            normalized = normalize_text(extraction.text)
        except Exception as exc:  # noqa: BLE001
            logger.error("Normalization failed for '%s': %s", contract_id, exc)
            return _build_error_result(contract_id, f"normalization error: {exc}")

        try:
            clause_matches = self.clause_detector.detect(normalized)
        except Exception as exc:  # noqa: BLE001
            logger.error("Clause detection failed for '%s': %s", contract_id, exc)
            return _build_error_result(contract_id, f"clause detection error: {exc}")

        try:
            summary = self.summarizer.summarize(normalized)
        except Exception as exc:  # noqa: BLE001
            logger.error("Summarization failed for '%s': %s", contract_id, exc)
            summary = "[SUMMARY UNAVAILABLE] Summarization step failed for this document."

        return ContractResult(
            contract_id=contract_id,
            summary=summary or "[SUMMARY UNAVAILABLE] Document text was insufficient to summarize.",
            termination_clause=clause_matches["termination_clause"].text,
            confidentiality_clause=clause_matches["confidentiality_clause"].text,
            liability_clause=clause_matches["liability_clause"].text,
        )

    def run(self) -> List[ContractResult]:
        """Run the full batch pipeline over every PDF in ``raw_dir``.

        Automatically skips contracts already present in the checkpoint
        (resume-after-interruption), shows a progress bar, and saves a
        checkpoint entry after every single contract so interruption at
        any point loses at most the one in-flight contract.

        Returns:
            List[ContractResult]: All results, including both
            newly-processed and previously-checkpointed contracts.
        """
        pdf_paths = discover_pdfs(self.raw_dir)[:2]
        if not pdf_paths:
            logger.warning(
                "No PDF files found in %s. Add CUAD contract PDFs there and re-run.",
                self.raw_dir,
            )
            return []

        pending = [p for p in pdf_paths if not self.checkpoint.is_processed(p.stem)]
        already_done = len(pdf_paths) - len(pending)
        if already_done:
            logger.info(
                "Resuming: %d contract(s) already processed, %d remaining.",
                 already_done,
        len(pending),
           )

        for pdf_path in tqdm(pending, desc="Analyzing contracts", unit="contract"):
            result = self._process_single_pdf(pdf_path)
            self.checkpoint.save_result(result.contract_id, asdict(result))

            current_results = [
               ContractResult(**data) for data in self.checkpoint.all_results()
                  ]
            self.export(current_results)
        # if already_done:
        #     logger.info(
        #         "Resuming: %d contract(s) already processed, %d remaining.",
        #         already_done,
        #         len(pending),
        #     )
        #     for pdf_path in tqdm(pending, desc="Analyzing contracts", unit="contract"):
        #         result = self._process_single_pdf(pdf_path)
        #         self.checkpoint.save_result(result.contract_id, asdict(result))

        #         current_results = [
        #            ContractResult(**data) for data in self.checkpoint.all_results()
        #  ]
        #         self.export(current_results)
          
        # for pdf_path in tqdm(pending, desc="Analyzing contracts", unit="contract"):
        #     result = self._process_single_pdf(pdf_path)
        #     self.checkpoint.save_result(result.contract_id, asdict(result))

        all_results = [
            ContractResult(**data) for data in self.checkpoint.all_results()
        ]
        logger.info("Pipeline run complete. Total contracts in checkpoint: %d", len(all_results))
        return all_results

    def export(self, results: List[ContractResult]) -> None:
        """Export results to both CSV and JSON in ``data/outputs/``.

        Args:
            results: Contract results to export, typically the return
                value of ``run()``.
        """
        CONFIG.paths.outputs_dir.mkdir(parents=True, exist_ok=True)

        records = [asdict(r) for r in results]

        df = pd.DataFrame(
            records,
            columns=[
                "contract_id",
                "summary",
                "termination_clause",
                "confidentiality_clause",
                "liability_clause",
            ],
        )
        df.to_csv(CONFIG.paths.results_csv_path, index=False, encoding="utf-8")
        logger.info("Wrote CSV results to %s (%d rows)", CONFIG.paths.results_csv_path, len(df))

        with open(CONFIG.paths.results_json_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        logger.info("Wrote JSON results to %s (%d records)", CONFIG.paths.results_json_path, len(records))


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.pipeline`
    # NOTE: this loads Legal-BERT and DistilBART, requiring internet
    # access on first run to populate the local Hugging Face cache.
    analysis_pipeline = ContractAnalysisPipeline()
    all_contract_results = analysis_pipeline.run()
    analysis_pipeline.export(all_contract_results)
    print(f"Processed {len(all_contract_results)} contract(s).")
    print(f"CSV:  {CONFIG.paths.results_csv_path}")
    print(f"JSON: {CONFIG.paths.results_json_path}")
