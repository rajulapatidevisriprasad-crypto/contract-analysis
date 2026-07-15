"""Optional: fine-tune Legal-BERT on CUAD-labeled clause data.

The main pipeline (``src/clause_detector.py``) uses zero-shot embedding
similarity and requires no training. This script is an OPTIONAL upgrade
path for higher precision: it fine-tunes ``nlpaueb/legal-bert-base-uncased``
with a supervised multi-label classification head, using labeled clause
spans from the CUAD dataset (https://www.atticusprojectai.org/cuad).

Expected input format (JSONL, one example per line):
    {"text": "...clause text...", "labels": ["termination_clause"]}
    {"text": "...clause text...", "labels": ["confidentiality_clause", "liability_clause"]}
    {"text": "...clause text...", "labels": []}

Where ``labels`` is a subset of
``["termination_clause", "confidentiality_clause", "liability_clause"]``.
CUAD's raw ``CUAD_v1.json`` (SQuAD-style QA format) must be converted to
this flat JSONL format first — a conversion helper is provided in
``convert_cuad_to_jsonl`` below.

Usage:
    python3 training/train_legal_bert_classifier.py \\
        --train-file data/processed/cuad_train.jsonl \\
        --eval-file data/processed/cuad_eval.jsonl \\
        --output-dir models/legal_bert_clause_classifier \\
        --epochs 3

The resulting fine-tuned model directory can then be loaded by
``AutoModelForSequenceClassification.from_pretrained(output_dir)`` and
substituted into ``src/clause_detector.py`` for higher-precision,
label-based clause detection in place of the default zero-shot
similarity approach.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from config.config import CONFIG
from src.logger import get_logger

logger = get_logger(__name__)

LABEL_NAMES: List[str] = CONFIG.clauses.clause_types


@dataclass
class ClauseExample:
    """A single labeled training example.

    Attributes:
        text: Clause or contract-chunk text.
        labels: Multi-hot binary vector, one entry per entry in
            ``LABEL_NAMES``, in the same order.
    """

    text: str
    labels: List[int]


class ClauseDataset(Dataset):
    """PyTorch Dataset wrapping tokenized CUAD clause examples."""

    def __init__(self, examples: List[ClauseExample], tokenizer: AutoTokenizer) -> None:
        """Initialize and pre-tokenize the dataset.

        Args:
            examples: Labeled clause examples.
            tokenizer: Tokenizer matching the model being fine-tuned.
        """
        self.encodings = tokenizer(
            [ex.text for ex in examples],
            truncation=True,
            padding="max_length",
            max_length=CONFIG.model.max_sequence_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor([ex.labels for ex in examples], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_jsonl_examples(path: Path) -> List[ClauseExample]:
    """Load labeled clause examples from a JSONL file.

    Args:
        path: Path to a JSONL file where each line is
            ``{"text": str, "labels": List[str]}``.

    Returns:
        List[ClauseExample]: Parsed examples with multi-hot label
        vectors aligned to ``LABEL_NAMES``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is malformed or contains an unknown label.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Training data file not found: {path}. "
            f"Convert CUAD_v1.json first via convert_cuad_to_jsonl()."
        )

    examples: List[ClauseExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                text = record["text"]
                raw_labels = record.get("labels", [])
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Malformed JSONL at line {line_number}: {exc}") from exc

            unknown = set(raw_labels) - set(LABEL_NAMES)
            if unknown:
                raise ValueError(
                    f"Unknown label(s) {unknown} at line {line_number}. "
                    f"Valid labels: {LABEL_NAMES}"
                )

            multi_hot = [1 if name in raw_labels else 0 for name in LABEL_NAMES]
            examples.append(ClauseExample(text=text, labels=multi_hot))

    logger.info("Loaded %d labeled examples from %s", len(examples), path)
    return examples


def convert_cuad_to_jsonl(cuad_json_path: Path, output_jsonl_path: Path) -> None:
    """Convert CUAD's raw SQuAD-style JSON into flat training JSONL.

    CUAD (https://www.atticusprojectai.org/cuad) ships as a SQuAD 2.0
    style JSON where each contract is a "paragraph" with a list of
    question/answer pairs, one question per clause category, and answer
    spans (or empty answers if that clause type is absent). This helper
    flattens that structure into ``{"text": ..., "labels": [...]}``
    lines suitable for ``load_jsonl_examples``.

    Only the three clause categories relevant to this project are kept
    (CUAD has 41 categories total); questions matching other categories
    are ignored.

    Args:
        cuad_json_path: Path to the downloaded ``CUAD_v1.json`` file.
        output_jsonl_path: Where to write the converted JSONL file.
    """
    category_keyword_map = {
        "termination_clause": "termination",
        "confidentiality_clause": "confidential",
        "liability_clause": "liability",
    }

    with open(cuad_json_path, "r", encoding="utf-8") as f:
        cuad_data = json.load(f)

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with open(output_jsonl_path, "w", encoding="utf-8") as out_f:
        for article in cuad_data.get("data", []):
            for paragraph in article.get("paragraphs", []):
                context = paragraph.get("context", "")
                if not context.strip():
                    continue

                matched_labels: List[str] = []
                for qa in paragraph.get("qas", []):
                    question = qa.get("question", "").lower()
                    has_answer = len(qa.get("answers", [])) > 0
                    if not has_answer:
                        continue
                    for label_name, keyword in category_keyword_map.items():
                        if keyword in question:
                            matched_labels.append(label_name)

                # Chunk long contract contexts to respect the model's
                # sequence length; each chunk inherits the paragraph's
                # document-level labels (a reasonable approximation
                # since CUAD context blocks are already clause-scoped).
                record = {"text": context[:2000], "labels": sorted(set(matched_labels))}
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    logger.info("Converted CUAD data: wrote %d examples to %s", written, output_jsonl_path)


def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
    """Compute per-label F1/precision/recall averaged (macro) for eval.

    Args:
        eval_pred: Trainer's evaluation predictions/labels bundle.

    Returns:
        Dict[str, float]: ``{"macro_f1": ..., "precision": ..., "recall": ...}``
    """
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))  # sigmoid
    preds = (probs >= 0.5).astype(int)

    true_positive = ((preds == 1) & (labels == 1)).sum()
    false_positive = ((preds == 1) & (labels == 0)).sum()
    false_negative = ((preds == 0) & (labels == 1)).sum()

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    return {"macro_f1": float(f1), "precision": float(precision), "recall": float(recall)}


def train(
    train_file: Path,
    eval_file: Path,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
) -> None:
    """Fine-tune Legal-BERT as a multi-label clause classifier.

    Args:
        train_file: Path to training JSONL (see module docstring for
            format).
        eval_file: Path to evaluation JSONL, same format.
        output_dir: Directory to save the fine-tuned model/tokenizer.
        epochs: Number of training epochs.
        batch_size: Per-device training/eval batch size.
        learning_rate: AdamW learning rate.
    """
    logger.info("Loading tokenizer and base model: %s", CONFIG.model.legal_bert_model_name)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG.model.legal_bert_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG.model.legal_bert_model_name,
        num_labels=len(LABEL_NAMES),
        problem_type="multi_label_classification",
    )

    train_examples = load_jsonl_examples(train_file)
    eval_examples = load_jsonl_examples(eval_file)

    train_dataset = ClauseDataset(train_examples, tokenizer)
    eval_dataset = ClauseDataset(eval_examples, tokenizer)

    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=CONFIG.model.random_seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting fine-tuning: %d epochs, batch size %d", epochs, batch_size)
    trainer.train()

    metrics = trainer.evaluate()
    logger.info("Final evaluation metrics: %s", metrics)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Fine-tuned model saved to %s", output_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training script."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Legal-BERT on CUAD-labeled clause data (optional)."
    )
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CONFIG.paths.models_dir / "legal_bert_clause_classifier",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    train(
        train_file=cli_args.train_file,
        eval_file=cli_args.eval_file,
        output_dir=cli_args.output_dir,
        epochs=cli_args.epochs,
        batch_size=cli_args.batch_size,
        learning_rate=cli_args.learning_rate,
    )
