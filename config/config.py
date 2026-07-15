"""Centralized configuration for the Legal Contract Analyzer.

This module defines a single source of truth for all paths, model names,
hyperparameters, and runtime settings used throughout the pipeline. It is
intentionally dependency-light (stdlib + torch only, torch used solely for
CUDA availability detection) so it can be imported safely by every other
module without triggering heavy model downloads at import time.

All models referenced here are open-source Hugging Face models that run
fully offline once downloaded/cached locally. No paid or cloud LLM API
(OpenAI, Gemini, Claude, Groq, etc.) is used anywhere in this project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _detect_device() -> str:
    """Detect the best available compute device.

    Returns:
        str: ``"cuda"`` if a CUDA-capable GPU is available and torch can
        see it, otherwise ``"cpu"``. Import of torch is deferred and
        wrapped in a try/except so that this module never hard-fails if
        torch is not yet installed (e.g. during initial project scaffolding
        or documentation builds).
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


@dataclass(frozen=True)
class PathConfig:
    """Filesystem layout for the project.

    All paths are resolved relative to ``PROJECT_ROOT`` so the project can
    be cloned/moved anywhere without breaking path resolution.
    """

    project_root: Path = Path(__file__).resolve().parent.parent

    data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    training_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    checkpoint_file: Path = field(init=False)
    results_csv_path: Path = field(init=False)
    results_json_path: Path = field(init=False)
    log_file: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", self.project_root / "data")
        object.__setattr__(self, "raw_dir", self.data_dir / "raw")
        object.__setattr__(self, "processed_dir", self.data_dir / "processed")
        object.__setattr__(self, "outputs_dir", self.data_dir / "outputs")
        object.__setattr__(self, "models_dir", self.project_root / "models")
        object.__setattr__(self, "training_dir", self.project_root / "training")
        object.__setattr__(self, "logs_dir", self.project_root / "logs")
        object.__setattr__(
            self, "checkpoint_file", self.processed_dir / "checkpoint.json"
        )
        object.__setattr__(
            self, "results_csv_path", self.outputs_dir / "results.csv"
        )
        object.__setattr__(
            self, "results_json_path", self.outputs_dir / "results.json"
        )
        object.__setattr__(self, "log_file", self.logs_dir / "pipeline.log")

    def ensure_directories(self) -> None:
        """Create all required directories if they do not already exist."""
        for directory in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.outputs_dir,
            self.models_dir,
            self.training_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    """Hugging Face model identifiers and inference hyperparameters."""

    # Encoder used for semantic clause detection via embedding similarity,
    # and as the base model for optional fine-tuning (see training/).
    legal_bert_model_name: str = "nlpaueb/legal-bert-base-uncased"

    # Lightweight open-source abstractive summarization model. DistilBART
    # (~306M params, ~1.2GB fp32) runs comfortably on CPU and produces
    # fluent, coherent summaries — well suited for offline batch use.
    summarization_model_name: str = "sshleifer/distilbart-cnn-12-6"

    # Device is resolved once at config-load time; individual modules may
    # still override this per-call if needed (e.g. forcing CPU in tests).
    device: str = field(default_factory=_detect_device)

    # Legal-BERT / BERT-family models have a 512 sub-token limit.
    max_sequence_length: int = 512
    chunk_overlap_tokens: int = 64

    # Summary length targets (word count), per project spec: 100-150 words.
    summary_min_words: int = 100
    summary_max_words: int = 150
    # Token budget passed to generate(); words != tokens, so we pad the
    # token ceiling generously and truncate to the word target afterward.
    summary_max_new_tokens: int = 220
    summary_min_new_tokens: int = 90

    inference_batch_size: int = 4
    random_seed: int = 42


@dataclass(frozen=True)
class ClauseConfig:
    """Clause taxonomy and detection anchor phrases.

    Detection is performed via cosine similarity between a contract
    chunk's Legal-BERT [CLS] embedding and the mean embedding of a set of
    canonical "anchor" sentences describing each clause type. This is a
    zero-shot, label-free approach that works out of the box on any PDF
    dropped into ``data/raw/`` without requiring pre-labeled training
    data. See ``training/`` for an optional supervised fine-tuning path
    that uses CUAD's labeled annotations to replace/augment this
    similarity-based detector with a trained classification head.
    """

    clause_types: List[str] = field(
        default_factory=lambda: [
            "termination_clause",
            "confidentiality_clause",
            "liability_clause",
        ]
    )

    anchor_phrases: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "termination_clause": [
                "Either party may terminate this agreement upon written notice.",
                "This agreement may be terminated for cause or convenience "
                "with a specified notice period.",
                "Termination of this contract shall occur upon breach, "
                "insolvency, or expiration of the term.",
                "Upon termination, all rights and obligations under this "
                "agreement shall cease.",
            ],
            "confidentiality_clause": [
                "Each party shall keep confidential information secret and "
                "not disclose it to third parties.",
                "The receiving party agrees to protect proprietary and "
                "confidential information disclosed by the other party.",
                "Confidential information shall not be used for any purpose "
                "other than as permitted under this agreement.",
                "Non-disclosure obligations shall survive termination of "
                "this agreement.",
            ],
            "liability_clause": [
                "In no event shall either party be liable for indirect, "
                "incidental, or consequential damages.",
                "Each party's total liability under this agreement shall "
                "not exceed the fees paid.",
                "The limitation of liability set forth herein applies to "
                "all claims arising from this agreement.",
                "Neither party shall be liable to the other for any loss "
                "of profits or special damages.",
            ],
        }
    )

    # Minimum cosine similarity for a chunk to be considered a positive
    # match for a given clause type. Tuned empirically on CUAD contracts;
    # can be adjusted via environment variable for experimentation.
    similarity_threshold: float = float(
        os.environ.get("CLAUSE_SIMILARITY_THRESHOLD", "0.55")
    )

    not_found_text: str = "Clause not found in document."


@dataclass(frozen=True)
class PDFConfig:
    """PDF extraction settings."""

    supported_extensions: List[str] = field(default_factory=lambda: [".pdf"])
    min_extractable_chars: int = 50  # below this, flag extraction as failed


@dataclass(frozen=True)
class LoggingConfig:
    """Logging behavior settings."""

    log_level: str = os.environ.get("LOG_LEVEL", "INFO")
    log_format: str = (
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    date_format: str = "%Y-%m-%d %H:%M:%S"
    max_bytes: int = 5 * 1024 * 1024  # 5 MB per log file before rotation
    backup_count: int = 5


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration aggregating all sub-configs."""

    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    clauses: ClauseConfig = field(default_factory=ClauseConfig)
    pdf: PDFConfig = field(default_factory=PDFConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        self.paths.ensure_directories()


# Module-level singleton — import this from anywhere in the project:
#   from config.config import CONFIG
CONFIG = AppConfig()


if __name__ == "__main__":
    # Quick manual sanity check: `python3 config/config.py`
    print(f"Project root:        {CONFIG.paths.project_root}")
    print(f"Raw PDFs dir:        {CONFIG.paths.raw_dir}")
    print(f"Outputs dir:         {CONFIG.paths.outputs_dir}")
    print(f"Legal-BERT model:    {CONFIG.model.legal_bert_model_name}")
    print(f"Summarizer model:    {CONFIG.model.summarization_model_name}")
    print(f"Device:              {CONFIG.model.device}")
    print(f"Clause types:        {CONFIG.clauses.clause_types}")
    print(f"Similarity threshold:{CONFIG.clauses.similarity_threshold}")
