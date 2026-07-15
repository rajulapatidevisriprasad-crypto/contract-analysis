#!/usr/bin/env python3
"""Command-line entry point for the Legal Contract Analyzer.

Usage:
    python3 main.py                  # process all PDFs in data/raw/
    python3 main.py --fresh          # ignore checkpoint, reprocess everything
    python3 main.py --raw-dir PATH   # use a custom input directory

The script automatically discovers every PDF placed in ``data/raw/``
(or the directory passed via ``--raw-dir``), runs the full analysis
pipeline (extraction -> normalization -> clause detection ->
summarization), and writes ``results.csv`` and ``results.json`` to
``data/outputs/``. Progress is checkpointed after every contract, so
interrupting the run (Ctrl-C, crash, power loss) and re-running the
same command resumes from where it left off rather than starting over.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config.config import CONFIG
from src.logger import get_logger
from src.pipeline import ContractAnalysisPipeline

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list to parse. Defaults to ``sys.argv[1:]`` when
            ``None`` (standard CLI behavior); an explicit list is
            accepted to make this function unit-testable.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Offline, open-source Legal Contract Analyzer. Reads PDF "
            "contracts, detects termination/confidentiality/liability "
            "clauses via Legal-BERT, generates a summary via a local "
            "Hugging Face model, and exports results.csv/results.json."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory containing input PDF contracts "
             f"(default: {CONFIG.paths.raw_dir})",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing checkpoint and reprocess every contract "
             "from scratch.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the Legal Contract Analyzer end to end.

    Args:
        argv: Command-line arguments (excluding program name). Defaults
            to ``sys.argv[1:]``.

    Returns:
        int: Process exit code — ``0`` on success, ``1`` if no PDFs were
        found to process.
    """
    args = parse_args(argv)
    raw_dir = args.raw_dir if args.raw_dir is not None else CONFIG.paths.raw_dir

    logger.info("=" * 70)
    logger.info("Legal Contract Analyzer — starting run")
    logger.info("Raw contracts directory: %s", raw_dir)
    logger.info("Device: %s", CONFIG.model.device)
    logger.info("Fresh run (ignore checkpoint): %s", args.fresh)
    logger.info("=" * 70)

    start_time = time.time()

    pipeline = ContractAnalysisPipeline(raw_dir=raw_dir, fresh_run=args.fresh)
    results = pipeline.run()

    if not results:
        logger.warning(
            "No contracts were processed. Place PDF files in %s and re-run.",
            raw_dir,
        )
        return 1

    pipeline.export(results)

    elapsed = time.time() - start_time
    succeeded = sum(1 for r in results if "[PROCESSING FAILED]" not in r.summary)
    failed = len(results) - succeeded

    logger.info("=" * 70)
    logger.info("Run complete in %.1f seconds.", elapsed)
    logger.info("Contracts processed successfully: %d", succeeded)
    logger.info("Contracts failed: %d", failed)
    logger.info("Results CSV:  %s", CONFIG.paths.results_csv_path)
    logger.info("Results JSON: %s", CONFIG.paths.results_json_path)
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
