"""Checkpoint management for resumable batch contract processing.

Persists per-contract results to a JSON checkpoint file as soon as each
contract finishes processing. If the pipeline is interrupted (crash,
Ctrl-C, out-of-memory kill, power loss) it can be re-run and will skip
every contract already present in the checkpoint, only processing the
remainder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from config.config import CONFIG
from src.logger import get_logger

logger = get_logger(__name__)


class CheckpointManager:
    """Reads/writes an incremental JSON checkpoint of processed contracts."""

    def __init__(self, checkpoint_file: Path | None = None) -> None:
        """Initialize the checkpoint manager.

        Args:
            checkpoint_file: Path to the checkpoint JSON file. Defaults
                to ``CONFIG.paths.checkpoint_file``.
        """
        self.checkpoint_file = (
            checkpoint_file if checkpoint_file is not None
            else CONFIG.paths.checkpoint_file
        )
        self._results: Dict[str, dict] = self._load()

    def _load(self) -> Dict[str, dict]:
        """Load existing checkpoint data from disk, if present.

        Returns:
            Dict[str, dict]: Mapping of ``contract_id -> result dict``.
            Returns an empty dict if no checkpoint exists yet or if the
            file is corrupt (in which case a warning is logged and
            processing starts fresh rather than crashing).
        """
        if not self.checkpoint_file.exists():
            logger.info("No existing checkpoint found at %s. Starting fresh.", self.checkpoint_file)
            return {}

        try:
            with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(
                "Loaded checkpoint with %d previously processed contract(s) from %s",
                len(data),
                self.checkpoint_file,
            )
            return data
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Checkpoint file at %s is unreadable (%s). Starting fresh.",
                self.checkpoint_file,
                exc,
            )
            return {}

    def is_processed(self, contract_id: str) -> bool:
        """Check whether a contract has already been successfully processed.

        Args:
            contract_id: Contract identifier (PDF filename stem).

        Returns:
            bool: True if a result for this contract is already
            checkpointed.
        """
        return contract_id in self._results

    def save_result(self, contract_id: str, result: dict) -> None:
        """Persist a single contract's result to the checkpoint immediately.

        Writes to a temporary file and atomically replaces the checkpoint
        file, so a crash mid-write never corrupts previously saved
        progress.

        Args:
            contract_id: Contract identifier (PDF filename stem).
            result: Result dictionary for this contract (matching the
                project's output schema).
        """
        self._results[contract_id] = result

        temp_file = self.checkpoint_file.with_suffix(".tmp")
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(self._results, f, indent=2, ensure_ascii=False)
        temp_file.replace(self.checkpoint_file)

        logger.debug("Checkpoint updated for contract_id='%s'", contract_id)

    def all_results(self) -> List[dict]:
        """Return all checkpointed results as a list, in insertion order.

        Returns:
            List[dict]: All processed contract result dictionaries.
        """
        return list(self._results.values())

    def processed_count(self) -> int:
        """Return the number of contracts currently checkpointed.

        Returns:
            int: Count of processed contracts.
        """
        return len(self._results)

    def clear(self) -> None:
        """Delete the checkpoint file and reset in-memory state.

        Useful for forcing a full clean re-run via a CLI ``--fresh`` flag.
        """
        self._results = {}
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        logger.info("Checkpoint cleared: %s", self.checkpoint_file)


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.checkpoint_manager`
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        test_checkpoint = Path(tmp_dir) / "checkpoint.json"
        manager = CheckpointManager(checkpoint_file=test_checkpoint)

        assert not manager.is_processed("contract_a")
        manager.save_result("contract_a", {"contract_id": "contract_a", "summary": "test"})
        assert manager.is_processed("contract_a")
        assert manager.processed_count() == 1

        # Simulate a restart: create a fresh manager pointed at the same file.
        manager2 = CheckpointManager(checkpoint_file=test_checkpoint)
        assert manager2.is_processed("contract_a")
        assert manager2.processed_count() == 1
        print("CheckpointManager resume-after-interruption test PASSED.")

        manager2.clear()
        assert not test_checkpoint.exists()
        print("CheckpointManager clear() test PASSED.")
