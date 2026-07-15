"""Clause detection using Legal-BERT semantic similarity.

``nlpaueb/legal-bert-base-uncased`` is a base encoder (no classification
head). Rather than fabricating a fake classifier, this module implements
a zero-shot, label-free detection strategy:

    1. The contract is split into overlapping chunks (Legal-BERT has a
       512 sub-token context limit).
    2. Each chunk is embedded via mean-pooled last-hidden-state vectors.
    3. A small set of canonical "anchor" sentences per clause type
       (defined in ``config.config.ClauseConfig``) are embedded the same
       way and averaged into one reference vector per clause type.
    4. Cosine similarity between each chunk and each clause anchor
       determines matches; the highest-scoring chunk above
       ``similarity_threshold`` is returned as that clause's extracted
       text.

This requires no labeled training data and works immediately on any PDF
dropped into ``data/raw/``. For higher precision on the CUAD dataset
specifically, see ``training/train_legal_bert_classifier.py``, which
fine-tunes a supervised classification head on CUAD's labeled clause
spans; its output can be swapped in as a drop-in replacement for
``ClauseDetector.detect`` once trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config.config import CONFIG
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ClauseMatch:
    """A single clause-detection outcome for one clause type.

    Attributes:
        clause_type: One of ``CONFIG.clauses.clause_types``.
        text: Extracted clause text, or the configured "not found"
            placeholder if no chunk cleared the similarity threshold.
        similarity_score: Best cosine similarity achieved (0.0 if no
            match found).
        found: Whether a match above threshold was found.
    """

    clause_type: str
    text: str
    similarity_score: float
    found: bool


def _chunk_text(text: str, tokenizer: AutoTokenizer) -> List[str]:
    """Split text into overlapping chunks that fit Legal-BERT's context.

    Args:
        text: Full normalized contract text.
        tokenizer: Tokenizer used to measure sub-token length.

    Returns:
        List[str]: Text chunks, each decodable within
        ``CONFIG.model.max_sequence_length`` sub-tokens, with
        ``CONFIG.model.chunk_overlap_tokens`` of overlap between
        consecutive chunks to avoid splitting a clause across a
        boundary.
    """
    max_len = CONFIG.model.max_sequence_length - 2  # reserve for [CLS]/[SEP]
    overlap = CONFIG.model.chunk_overlap_tokens

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_len, len(token_ids))
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        if chunk_text.strip():
            chunks.append(chunk_text)
        if end == len(token_ids):
            break
        start = end - overlap

    return chunks


class ClauseDetector:
    """Loads Legal-BERT once and detects clauses via embedding similarity."""

    def __init__(self, device: str | None = None) -> None:
        """Load the Legal-BERT tokenizer/model and pre-compute anchors.

        Args:
            device: Compute device override (``"cpu"`` or ``"cuda"``).
                Defaults to ``CONFIG.model.device`` (auto-detected).
        """
        self.device = device if device is not None else CONFIG.model.device
        logger.info(
            "Loading Legal-BERT model '%s' on device '%s'...",
            CONFIG.model.legal_bert_model_name,
            self.device,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.model.legal_bert_model_name
        )
        self.model = AutoModel.from_pretrained(
            CONFIG.model.legal_bert_model_name
        ).to(self.device)
        self.model.eval()
        logger.info("Legal-BERT model loaded successfully.")

        self._anchor_embeddings: Dict[str, np.ndarray] = self._build_anchors()

    def _build_anchors(self) -> Dict[str, np.ndarray]:
        """Pre-compute one averaged embedding vector per clause type."""
        anchors: Dict[str, np.ndarray] = {}
        for clause_type, phrases in CONFIG.clauses.anchor_phrases.items():
            phrase_embeddings = self._embed_batch(phrases)
            anchors[clause_type] = phrase_embeddings.mean(axis=0)
        return anchors

    @torch.no_grad()
    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        """Mean-pool Legal-BERT embeddings for a batch of texts.

        Args:
            texts: List of raw text chunks to embed.

        Returns:
            np.ndarray: Array of shape ``(len(texts), hidden_size)``.
        """
        if not texts:
            return np.zeros((0, self.model.config.hidden_size))

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=CONFIG.model.max_sequence_length,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**encoded)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden)
        attention_mask = encoded["attention_mask"].unsqueeze(-1)  # (batch, seq_len, 1)

        # Mean-pool over non-padding tokens only.
        summed = (hidden_states * attention_mask).sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        mean_pooled = summed / counts

        return mean_pooled.cpu().numpy()

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two 1-D vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def detect(self, text: str) -> Dict[str, ClauseMatch]:
        """Detect all configured clause types in a contract's text.

        Args:
            text: Full normalized contract text.

        Returns:
            Dict[str, ClauseMatch]: One entry per clause type in
            ``CONFIG.clauses.clause_types``.
        """
        results: Dict[str, ClauseMatch] = {}

        if not text or not text.strip():
            for clause_type in CONFIG.clauses.clause_types:
                results[clause_type] = ClauseMatch(
                    clause_type=clause_type,
                    text=CONFIG.clauses.not_found_text,
                    similarity_score=0.0,
                    found=False,
                )
            return results

        chunks = _chunk_text(text, self.tokenizer)
        if not chunks:
            for clause_type in CONFIG.clauses.clause_types:
                results[clause_type] = ClauseMatch(
                    clause_type=clause_type,
                    text=CONFIG.clauses.not_found_text,
                    similarity_score=0.0,
                    found=False,
                )
            return results

        chunk_embeddings = self._embed_batch(chunks)

        for clause_type, anchor_vector in self._anchor_embeddings.items():
            best_score = -1.0
            best_chunk_idx = -1
            for idx, chunk_embedding in enumerate(chunk_embeddings):
                score = self._cosine_similarity(chunk_embedding, anchor_vector)
                if score > best_score:
                    best_score = score
                    best_chunk_idx = idx

            found = best_score >= CONFIG.clauses.similarity_threshold
            results[clause_type] = ClauseMatch(
                clause_type=clause_type,
                text=chunks[best_chunk_idx].strip() if found else CONFIG.clauses.not_found_text,
                similarity_score=round(max(best_score, 0.0), 4),
                found=found,
            )
            logger.debug(
                "Clause '%s': best_score=%.4f, found=%s",
                clause_type,
                best_score,
                found,
            )

        return results


if __name__ == "__main__":
    # Quick manual sanity check: `python3 -m src.clause_detector`
    # NOTE: this downloads/loads the Legal-BERT model and requires
    # internet access on first run to populate the local HF cache.
    sample_text = (
        "This Supply Agreement is entered into between Acme Corp and Beta LLC. "
        "TERMINATION. Either party may terminate this agreement upon 30 days "
        "written notice to the other party. "
        "CONFIDENTIALITY. Each party shall keep confidential information "
        "secret and shall not disclose such information to any third party. "
        "LIMITATION OF LIABILITY. In no event shall either party be liable "
        "for indirect or consequential damages, and total liability shall "
        "not exceed fees paid in the prior 12 months."
    )
    detector = ClauseDetector()
    matches = detector.detect(sample_text)
    for clause_type, match in matches.items():
        print(f"\n[{clause_type}] found={match.found} score={match.similarity_score}")
        print(f"  -> {match.text}")
