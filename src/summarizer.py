"""Contract summarization using a lightweight open-source HF model.

Uses ``sshleifer/distilbart-cnn-12-6`` (a distilled BART checkpoint,
~306M params) for abstractive summarization. Runs comfortably on CPU
and produces fluent multi-sentence summaries — no paid/cloud LLM API is
used.

Since contracts routinely exceed BART's 1024-token input limit, long
documents are summarized in two passes:
    1. Map: each chunk of the contract is summarized independently.
    2. Reduce: the chunk summaries are concatenated and summarized again
       into a single final summary, then trimmed/padded to the
       100-150 word target range specified in the project requirements.
"""

from __future__ import annotations

from typing import List

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from config.config import CONFIG
from src.logger import get_logger
from src.text_normalizer import word_count

logger = get_logger(__name__)

# BART-family models support up to 1024 input tokens; leave headroom for
# special tokens.
_MAX_INPUT_TOKENS = 1000


class ContractSummarizer:
    """Loads the summarization model once and summarizes contract text."""

    def __init__(self, device: str | None = None) -> None:
        """Load the summarization tokenizer/model/pipeline.

        Args:
            device: Compute device override (``"cpu"`` or ``"cuda"``).
                Defaults to ``CONFIG.model.device`` (auto-detected).
        """
        self.device = device if device is not None else CONFIG.model.device
        device_index = 0 if self.device == "cuda" else -1

        logger.info(
            "Loading summarization model '%s' on device '%s'...",
            CONFIG.model.summarization_model_name,
            self.device,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.model.summarization_model_name
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            CONFIG.model.summarization_model_name
        )
        self.summarizer = pipeline(
            task="summarization",
            model=self.model,
            tokenizer=self.tokenizer,
            device=device_index,
        )
        logger.info("Summarization model loaded successfully.")

    def _chunk_for_summarization(self, text: str) -> List[str]:
        """Split text into chunks that fit the model's input token limit."""
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            return []

        chunks: List[str] = []
        for start in range(0, len(token_ids), _MAX_INPUT_TOKENS):
            chunk_ids = token_ids[start:start + _MAX_INPUT_TOKENS]
            chunks.append(self.tokenizer.decode(chunk_ids, skip_special_tokens=True))
        return chunks

    def _run_model_summary(
        self, text: str, max_new_tokens: int, min_new_tokens: int
    ) -> str:
        """Run a single summarization pass on text that fits the model."""
        try:
            output = self.summarizer(
                text,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                do_sample=False,
                truncation=True,
            )
            return output[0]["summary_text"].strip()
        except Exception as exc:  # noqa: BLE001 - never crash the batch
            logger.error("Summarization pass failed: %s", exc)
            return ""

    def _trim_to_word_range(self, summary: str) -> str:
        """Trim a summary to at most ``summary_max_words`` words.

        If the summary is shorter than ``summary_min_words``, it is
        returned as-is (padding a summary with filler text would harm
        quality more than a slightly-short but accurate summary).

        Args:
            summary: Candidate summary text.

        Returns:
            str: Summary trimmed to the configured max word count,
            ending on a clean sentence boundary where possible.
        """
        words = summary.split()
        max_words = CONFIG.model.summary_max_words
        if len(words) <= max_words:
            return summary

        truncated = " ".join(words[:max_words])
        # Prefer to end on the last full sentence within the limit.
        last_period = truncated.rfind(".")
        if last_period > 0 and last_period > len(truncated) * 0.5:
            return truncated[: last_period + 1]
        return truncated.rstrip(",;: ") + "."

    def summarize(self, text: str) -> str:
        """Generate a 100-150 word summary of a contract.

        Args:
            text: Full normalized contract text.

        Returns:
            str: Generated summary, trimmed to the configured word-count
            range. Returns an empty string if ``text`` is empty or
            summarization fails entirely.
        """
        if not text or not text.strip():
            return ""

        chunks = self._chunk_for_summarization(text)
        if not chunks:
            return ""

        if len(chunks) == 1:
            summary = self._run_model_summary(
                chunks[0],
                max_new_tokens=CONFIG.model.summary_max_new_tokens,
                min_new_tokens=CONFIG.model.summary_min_new_tokens,
            )
        else:
            logger.debug(
                "Contract text spans %d chunks; running map-reduce summarization.",
                len(chunks),
            )
            # Map: summarize each chunk more tersely.
            chunk_summaries = [
                self._run_model_summary(chunk, max_new_tokens=120, min_new_tokens=40)
                for chunk in chunks
            ]
            chunk_summaries = [s for s in chunk_summaries if s]

            # Reduce: summarize the concatenation of chunk summaries.
            combined = " ".join(chunk_summaries)
            combined_chunks = self._chunk_for_summarization(combined)
            reduce_input = combined_chunks[0] if combined_chunks else combined
            summary = self._run_model_summary(
                reduce_input,
                max_new_tokens=CONFIG.model.summary_max_new_tokens,
                min_new_tokens=CONFIG.model.summary_min_new_tokens,
            )

        if not summary:
            logger.warning("Summarization produced no output for this contract.")
            return ""

        final_summary = self._trim_to_word_range(summary)
        logger.debug(
            "Final summary word count: %d (target %d-%d)",
            word_count(final_summary),
            CONFIG.model.summary_min_words,
            CONFIG.model.summary_max_words,
        )
        return final_summary


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.summarizer`
    # NOTE: this downloads/loads the DistilBART model and requires
    # internet access on first run to populate the local HF cache.
    sample_text = (
        "This Supply Agreement is entered into between Acme Corp and Beta "
        "LLC for the supply of industrial components. The agreement "
        "establishes pricing terms, delivery schedules, and quality "
        "standards for all goods provided under this contract. Either "
        "party may terminate this agreement upon 30 days written notice "
        "to the other party, or immediately in the event of a material "
        "breach that remains uncured after 15 days. Each party shall keep "
        "confidential information secret and shall not disclose such "
        "information to any third party without prior written consent, "
        "with these obligations surviving termination for a period of "
        "five years. In no event shall either party be liable for "
        "indirect, incidental, or consequential damages arising out of "
        "this agreement, and each party's total liability shall not "
        "exceed the total fees paid in the twelve months preceding the "
        "claim. This agreement shall be governed by the laws of the "
        "State of Delaware, and any disputes shall be resolved through "
        "binding arbitration in Wilmington, Delaware."
    )
    summarizer = ContractSummarizer()
    result = summarizer.summarize(sample_text)
    print(f"Summary ({word_count(result)} words):\n{result}")
