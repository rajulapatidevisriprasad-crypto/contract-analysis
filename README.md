# Legal Contract Analyzer

An **offline, open-source** AI pipeline that reads legal contract PDFs (e.g. the
[CUAD dataset](https://www.atticusprojectai.org/cuad)), detects **Termination**,
**Confidentiality**, and **Liability** clauses, generates a **100–150 word summary**
per contract, and exports results to `results.csv` and `results.json`.

**No paid or cloud LLM API is used anywhere in this project** — no OpenAI, no
Google Gemini, no Anthropic Claude, no Groq. Every model is an open-source
Hugging Face checkpoint that runs entirely on your own machine (CPU or GPU),
with no network calls required after the initial one-time model download.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Flow Diagram](#flow-diagram)
3. [Folder Structure](#folder-structure)
4. [Installation](#installation)
5. [Dataset Setup](#dataset-setup)
6. [Inference (Running the Analyzer)](#inference-running-the-analyzer)
7. [Output Format](#output-format)
8. [Training (Optional)](#training-optional)
9. [Testing](#testing)
10. [Resuming Interrupted Runs](#resuming-interrupted-runs)
11. [CPU / GPU Support](#cpu--gpu-support)
12. [Troubleshooting](#troubleshooting)

---

## Architecture

The system is built as a modular, resumable batch pipeline:

| Stage | Module | Responsibility |
|---|---|---|
| Discovery | `src/pdf_extractor.py` | Find every `.pdf` in `data/raw/` |
| Extraction | `src/pdf_extractor.py` | Extract raw text via **PyMuPDF** |
| Normalization | `src/text_normalizer.py` | Fix encoding, dehyphenate, strip page numbers/whitespace |
| Clause Detection | `src/clause_detector.py` | Zero-shot semantic similarity using **Legal-BERT** (`nlpaueb/legal-bert-base-uncased`) embeddings |
| Summarization | `src/summarizer.py` | Abstractive summary via **DistilBART** (`sshleifer/distilbart-cnn-12-6`) |
| Checkpointing | `src/checkpoint_manager.py` | Persist per-contract results for crash-safe resume |
| Orchestration | `src/pipeline.py` | Wires every stage together into one batch run |
| Entry Point | `main.py` | CLI |

### Why Legal-BERT + similarity instead of fine-tuning by default?

`nlpaueb/legal-bert-base-uncased` is a **base encoder** — it produces contextual
embeddings, not clause labels. Rather than bolting on an unstrained/fake
classification head, the default pipeline uses **zero-shot detection**:

1. Each contract is split into overlapping ~510-token chunks.
2. Every chunk is embedded (mean-pooled Legal-BERT hidden states).
3. Three **anchor vectors** — one per clause type — are pre-computed by
   embedding a handful of canonical clause-describing sentences (defined in
   `config/config.py`) and averaging them.
4. Cosine similarity between each chunk and each anchor determines matches;
   the highest-scoring chunk above a threshold (default `0.55`, tunable via
   the `CLAUSE_SIMILARITY_THRESHOLD` environment variable) is returned as
   that clause's extracted text.

This requires **zero labeled data** and works immediately on any 50 (or 5, or
500) PDFs you drop into `data/raw/`. For higher precision specifically on
CUAD, an **optional supervised fine-tuning path** is provided in
`training/train_legal_bert_classifier.py`, which trains a real multi-label
classification head on CUAD's labeled clause spans. Its output model
directory is a drop-in replacement — see [Training (Optional)](#training-optional).

### Why DistilBART for summarization?

`sshleifer/distilbart-cnn-12-6` is a distilled BART checkpoint (~306M
parameters) that produces fluent, coherent abstractive summaries and runs
comfortably on CPU — no GPU required, no cloud API, no per-request cost.
Contracts longer than BART's 1024-token input window are handled via a
map-reduce summarization pass (summarize chunks, then summarize the
concatenation of chunk-summaries), then trimmed to the target 100–150 word
range.

---

## Flow Diagram

```
                         ┌─────────────────────────┐
                         │   data/raw/*.pdf (50)    │
                         └────────────┬─────────────┘
                                      │
                          ① discover_pdfs()
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │  PyMuPDF text extraction │  ← corrupt/encrypted/scanned
                         └────────────┬─────────────┘    PDFs flagged, batch continues
                                      │
                          ② extract_text_from_pdf()
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │   Text normalization     │  ftfy + NFKC + dehyphenate
                         └────────────┬─────────────┘  + whitespace/page-number cleanup
                                      │
                          ③ normalize_text()
                                      │
                          ┌───────────┴───────────┐
                          ▼                        ▼
             ┌─────────────────────┐   ┌─────────────────────────┐
             │   Legal-BERT chunk   │   │   DistilBART map-reduce  │
             │   embedding +        │   │   summarization           │
             │   cosine similarity  │   │   (100-150 words)         │
             └──────────┬───────────┘   └────────────┬─────────────┘
                        │                             │
              ④ detect()                    ⑤ summarize()
                        │                             │
                        └──────────────┬──────────────┘
                                       ▼
                         ┌─────────────────────────┐
                         │  CheckpointManager.save   │  ← atomic write after
                         │  (per-contract, atomic)   │    EVERY contract
                         └────────────┬─────────────┘
                                      │
                          ⑥ (repeat ①-⑤ for all 50 PDFs,
                             skipping any already checkpointed)
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │   pipeline.export()       │
                         │  results.csv + results.json│
                         └─────────────────────────┘
```

---

## Folder Structure

```
contract-analysis/
├── data/
│   ├── raw/            ← Place your 50 CUAD PDF contracts here
│   ├── processed/       ← checkpoint.json (auto-generated, resumable state)
│   └── outputs/         ← results.csv, results.json (final deliverables)
├── models/               ← Fine-tuned model checkpoints (if you run training/)
├── training/
│   └── train_legal_bert_classifier.py   ← Optional supervised fine-tuning
├── src/
│   ├── logger.py                ← Centralized rotating-file + console logging
│   ├── pdf_extractor.py         ← PyMuPDF discovery + extraction
│   ├── text_normalizer.py       ← Text cleanup pipeline
│   ├── clause_detector.py       ← Legal-BERT zero-shot clause detection
│   ├── summarizer.py            ← DistilBART summarization
│   ├── checkpoint_manager.py    ← Resumable JSON checkpoint I/O
│   └── pipeline.py              ← Orchestrates all of the above
├── tests/
│   └── test_pipeline_components.py   ← 23 pytest unit/integration tests
├── logs/                 ← pipeline.log (rotating, auto-generated)
├── config/
│   └── config.py         ← All paths, model names, hyperparameters
├── main.py               ← CLI entry point
├── requirements.txt
└── README.md              ← You are here
```

---

## Installation

**Requirements:** Python 3.11 (3.9+ generally works, but 3.11 is the tested
target), pip, ~3GB free disk space for model weights, internet access for the
**one-time** initial model download (all inference afterward is fully
offline).

```bash
# 1. Clone / unzip the project, then cd into it
cd contract-analysis

# 2. (Recommended) create a virtual environment
python3.11 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### First-run model download

The first time you run the pipeline, `transformers` will automatically
download and cache two models from the Hugging Face Hub:

- `nlpaueb/legal-bert-base-uncased` (~440MB)
- `sshleifer/distilbart-cnn-12-6` (~1.2GB)

They're cached under `~/.cache/huggingface/` (or `%USERPROFILE%\.cache\huggingface`
on Windows) and reused on every subsequent run — **no further internet access
is required after this first download.**

To pre-download without running the full pipeline:

```bash
python3 -c "
from transformers import AutoModel, AutoTokenizer, AutoModelForSeq2SeqLM
AutoTokenizer.from_pretrained('nlpaueb/legal-bert-base-uncased')
AutoModel.from_pretrained('nlpaueb/legal-bert-base-uncased')
AutoTokenizer.from_pretrained('sshleifer/distilbart-cnn-12-6')
AutoModelForSeq2SeqLM.from_pretrained('sshleifer/distilbart-cnn-12-6')
print('Models cached successfully.')
"
```

---

## Dataset Setup

1. Download the [CUAD dataset](https://www.atticusprojectai.org/cuad) (or use
   your own contract PDFs — the pipeline works with any legal contract PDF,
   not just CUAD).
2. Copy your 50 (or however many) PDF files directly into `data/raw/`:

   ```bash
   cp /path/to/your/cuad_pdfs/*.pdf data/raw/
   ```

3. That's it — no manual configuration needed. The pipeline auto-discovers
   every `.pdf` file in `data/raw/` on each run.

---

## Inference (Running the Analyzer)

```bash
# Process every PDF in data/raw/
python3 main.py

# Force a full clean re-run, ignoring any existing checkpoint
python3 main.py --fresh

# Use a custom input directory instead of data/raw/
python3 main.py --raw-dir /path/to/other/pdfs
```

Progress is shown via a `tqdm` progress bar, and detailed logs are written to
both the console and `logs/pipeline.log`. On completion:

- `data/outputs/results.csv`
- `data/outputs/results.json`

are written/overwritten with the complete result set (including any
contracts that were already checkpointed from a prior run).

---

## Output Format

### `results.csv`

| contract_id | summary | termination_clause | confidentiality_clause | liability_clause |
|---|---|---|---|---|
| acme_supply_agreement | "This agreement..." | "Either party may terminate..." | "Each party shall keep..." | "In no event shall..." |

### `results.json`

```json
[
  {
    "contract_id": "acme_supply_agreement",
    "summary": "This agreement establishes a supply relationship between...",
    "termination_clause": "Either party may terminate this agreement upon 30 days written notice...",
    "confidentiality_clause": "Each party shall keep confidential information secret...",
    "liability_clause": "In no event shall either party be liable for indirect damages..."
  }
]
```

If a clause type is not detected in a contract, its field contains
`"Clause not found in document."` rather than being omitted, so every row/
record always has all five fields populated.

If a specific PDF fails to process entirely (corrupt file, encrypted,
scanned-image-only with no text layer), its record's fields are populated
with a `"[PROCESSING FAILED] <reason>"` message rather than being silently
dropped — you'll always get exactly one output record per input PDF.

---

## Training (Optional)

The default pipeline needs no training. If you want higher-precision,
**label-based** clause classification instead of zero-shot similarity:

1. Download CUAD's `CUAD_v1.json` (SQuAD-style QA format).
2. Convert it to the flat JSONL format this project expects:

   ```python
   from pathlib import Path
   from training.train_legal_bert_classifier import convert_cuad_to_jsonl

   convert_cuad_to_jsonl(
       cuad_json_path=Path("CUAD_v1.json"),
       output_jsonl_path=Path("data/processed/cuad_train.jsonl"),
   )
   ```

3. Split into train/eval JSONL files, then fine-tune:

   ```bash
   python3 training/train_legal_bert_classifier.py \
       --train-file data/processed/cuad_train.jsonl \
       --eval-file data/processed/cuad_eval.jsonl \
       --output-dir models/legal_bert_clause_classifier \
       --epochs 3
   ```

4. The fine-tuned model is saved to `models/legal_bert_clause_classifier/`
   and can be loaded with
   `AutoModelForSequenceClassification.from_pretrained(...)` as a drop-in
   upgrade to the similarity-based detector in `src/clause_detector.py`.

---

## Testing

```bash
pytest tests/ -v
```

The test suite (23 tests) covers PDF extraction (valid/corrupt/blank/encrypted
files), text normalization, checkpoint save/resume/corruption-recovery, and
the clause-chunking algorithm — all without requiring a model download, so
tests run fast and work in offline/CI environments.

---

## Resuming Interrupted Runs

Every contract's result is written to `data/processed/checkpoint.json`
**immediately** after that contract finishes (via an atomic temp-file-then-
rename write, so a crash mid-write never corrupts prior progress). If
`main.py` is interrupted — Ctrl-C, OOM kill, power loss — simply re-run:

```bash
python3 main.py
```

Already-processed contracts are automatically skipped; only the remaining
ones are analyzed. Use `--fresh` to discard the checkpoint and start over.

---

## CPU / GPU Support

The pipeline auto-detects CUDA availability (`config/config.py`,
`_detect_device()`) and uses your GPU automatically if `torch.cuda.is_available()`
returns `True` — no configuration needed. On CPU-only machines, both
Legal-BERT and DistilBART run at production-usable speed for batch sizes like
50 contracts (expect roughly 5–20 seconds per contract on a modern CPU,
faster on GPU).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No PDF files found in data/raw` | Empty/missing input directory | Copy your PDFs into `data/raw/` |
| First run hangs / times out | Downloading model weights | Ensure internet access for the one-time download; see [Installation](#installation) |
| A contract's fields all say `[PROCESSING FAILED]` | Corrupt, encrypted, or scanned-image-only PDF with no text layer | Check `logs/pipeline.log` for the specific reason; OCR the file first if it's a pure scan |
| Clause fields say `Clause not found in document.` | No chunk cleared the similarity threshold | Lower `CLAUSE_SIMILARITY_THRESHOLD` env var (default `0.55`), or use the optional fine-tuned classifier |
| Out of memory on GPU | Batch too large for VRAM | Reduce `inference_batch_size` in `config/config.py`, or run on CPU |
| Re-running doesn't reprocess a contract I fixed | Old checkpoint entry still present | `python3 main.py --fresh`, or delete `data/processed/checkpoint.json` |
