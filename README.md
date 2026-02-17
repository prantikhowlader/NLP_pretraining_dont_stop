# Don't Stop Pretraining — HuggingFace Implementation

A clean, model-agnostic reimplementation of **"Don't Stop Pretraining: Adapt Language Models to Domains and Tasks"** ([Gururangan et al., ACL 2020](https://arxiv.org/abs/2004.10964)) using HuggingFace Transformers.

Unlike the [original implementation](https://github.com/allenai/dont-stop-pretraining) which is built on AllenNLP and tied to RoBERTa, this version works with **any HuggingFace model** (RoBERTa, BERT, DeBERTa, ALBERT, etc.).

## Key Idea

The paper shows that continuing pretraining on domain- and task-specific data significantly improves downstream performance:

```
Base Model → DAPT (domain data) → TAPT (task data) → Fine-tune (labeled data)
```

| Stage | What | Data | Training |
|-------|------|------|----------|
| **DAPT** | Domain-Adaptive Pretraining | Large domain corpus (e.g., biomedical papers) | MLM, 12.5K steps, lr=5e-4 |
| **TAPT** | Task-Adaptive Pretraining | Task-specific text (e.g., IMDB reviews) | MLM, 100 epochs, lr=1e-4 |
| **Fine-tune** | Downstream classification | Labeled task data | Classification, 10 epochs, lr=2e-5 |

Each stage is optional — any combination works (DAPT only, TAPT only, DAPT+TAPT, or baseline).

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Fine-tune baseline (no adaptation)

```bash
python scripts/run_finetune.py \
    --model_name_or_path roberta-base \
    --task_name imdb \
    --evaluate_on_test \
    --output_dir ./output/baseline_imdb
```

### 2. TAPT → Fine-tune

```bash
# Step 1: Task-adaptive pretraining
python scripts/run_tapt.py \
    --model_name_or_path roberta-base \
    --task_name imdb \
    --output_dir ./output/tapt_imdb

# Step 2: Fine-tune the adapted model
python scripts/run_finetune.py \
    --model_name_or_path ./output/tapt_imdb/final \
    --task_name imdb \
    --evaluate_on_test \
    --output_dir ./output/finetune_tapt_imdb
```

### 3. DAPT → TAPT → Fine-tune (full pipeline)

```bash
python scripts/run_pipeline.py \
    --model_name_or_path roberta-base \
    --task_name imdb \
    --domain_file /path/to/reviews_corpus.txt \
    --run_dapt --run_tapt \
    --evaluate_on_test \
    --output_dir ./output/full_pipeline_imdb
```

### 4. Use any HuggingFace model

```bash
# With BERT
python scripts/run_pipeline.py \
    --model_name_or_path bert-base-uncased \
    --task_name ag \
    --run_tapt \
    --evaluate_on_test \
    --output_dir ./output/bert_tapt_ag

# With DeBERTa
python scripts/run_finetune.py \
    --model_name_or_path microsoft/deberta-v3-base \
    --task_name imdb \
    --evaluate_on_test \
    --output_dir ./output/deberta_imdb
```

## Tasks & Domains

The paper studies 8 tasks across 4 domains:

| Domain | Task | Classes | Metric | HF Dataset |
|--------|------|---------|--------|------------|
| Biomedical | ChemProt | 13 | micro-F1 | Local JSONL |
| Biomedical | RCT-20K | 5 | micro-F1 | Local JSONL |
| CS | ACL-ARC (Citation Intent) | 6 | macro-F1 | Local JSONL |
| CS | SciERC | 7 | macro-F1 | Local JSONL |
| News | HyperPartisan | 2 | macro-F1 | HuggingFace |
| News | AG News | 4 | macro-F1 | HuggingFace |
| Reviews | IMDB | 2 | macro-F1 | HuggingFace |
| Reviews | Amazon | 2 | macro-F1 | HuggingFace |

Tasks with "HuggingFace" are automatically downloaded. For others, provide a `--data_dir` with `train.jsonl`, `dev.jsonl`, `test.jsonl` files (each line: `{"text": "...", "label": "..."}`).

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/run_dapt.py` | Domain-Adaptive Pretraining |
| `scripts/run_tapt.py` | Task-Adaptive Pretraining (+ optional k-NN augmentation) |
| `scripts/run_finetune.py` | Downstream task fine-tuning |
| `scripts/run_data_selection.py` | k-NN data selection for Augmented TAPT |
| `scripts/run_pipeline.py` | Full pipeline (DAPT → TAPT → Fine-tune) |

## Augmented TAPT (k-NN Data Selection)

The paper proposes selecting relevant domain examples to augment task data:

```bash
# Step 1: Select nearest neighbors from domain corpus
python scripts/run_data_selection.py \
    --task_name imdb \
    --domain_file /path/to/reviews_corpus.txt \
    --k 50 \
    --output_file ./output/selected_reviews.txt

# Step 2: TAPT on augmented data
python scripts/run_tapt.py \
    --model_name_or_path roberta-base \
    --train_file ./output/selected_reviews.txt \
    --output_dir ./output/knn_tapt_imdb
```

Or do it in one step:

```bash
python scripts/run_tapt.py \
    --model_name_or_path roberta-base \
    --task_name imdb \
    --augment_with_knn \
    --domain_file /path/to/reviews_corpus.txt \
    --knn_k 50 \
    --output_dir ./output/knn_tapt_imdb
```

## Multi-Seed Evaluation

The paper reports results averaged over 5 random seeds:

```bash
python scripts/run_finetune.py \
    --model_name_or_path roberta-base \
    --task_name imdb \
    --seeds 1 2 3 4 5 \
    --evaluate_on_test \
    --output_dir ./output/multi_seed_imdb
```

## Project Structure

```
├── configs/
│   ├── dapt.yaml            # DAPT hyperparameters (paper defaults)
│   ├── tapt.yaml            # TAPT hyperparameters (paper defaults)
│   └── finetune.yaml        # Fine-tuning hyperparameters (paper defaults)
├── scripts/
│   ├── run_dapt.py          # Domain-adaptive pretraining
│   ├── run_tapt.py          # Task-adaptive pretraining
│   ├── run_finetune.py      # Downstream fine-tuning
│   ├── run_data_selection.py # k-NN data selection
│   └── run_pipeline.py      # Full pipeline
├── src/
│   ├── data/
│   │   ├── datasets.py      # Dataset definitions & loaders
│   │   └── data_utils.py    # Tokenization & preprocessing
│   ├── models/
│   │   ├── classifier.py    # Transformer classifier (CLS → FF → Logits)
│   │   └── finetune.py      # Fine-tuning trainer
│   ├── pretraining/
│   │   ├── mlm_pretraining.py  # MLM pretraining (DAPT/TAPT)
│   │   └── data_selection.py   # k-NN selection with FAISS
│   └── utils/
│       └── training_utils.py   # Seeds, metrics, optimizer utils
├── requirements.txt
└── README.md
```

## Key Differences from Original

| Aspect | Original (AllenNLP) | This (HuggingFace) |
|--------|---------------------|---------------------|
| Framework | AllenNLP + custom configs | HuggingFace Transformers + Trainer |
| Models | RoBERTa only | Any HuggingFace model |
| Config | Jsonnet | YAML + argparse |
| Data selection | VAMPIRE embeddings | sentence-transformers (flexible) |
| Dependencies | AllenNLP, allentune | transformers, datasets, scikit-learn |

## Hyperparameters (Paper Defaults)

### DAPT (Table 9)
- Learning rate: 5e-4
- Batch size: 2048 (via gradient accumulation)
- Steps: 12,500
- Optimizer: Adam (β1=0.9, β2=0.98, ε=1e-6)
- Warmup: 6%, linear decay
- Weight decay: 0.01

### TAPT (Table 9)
- Learning rate: 1e-4
- Batch size: 256 (via gradient accumulation)
- Epochs: 100
- Same optimizer settings as DAPT

### Fine-tuning (Table 8)
- Learning rate: 2e-5
- Batch size: 16
- Epochs: 10 (with patience=3 early stopping)
- Dropout: 0.1
- Weight decay: 0.1

## Citation

```bibtex
@inproceedings{gururangan-etal-2020-dont,
    title = "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks",
    author = "Gururangan, Suchin and Marasovi{\'c}, Ana and Swayamdipta, Swabha
              and Lo, Kyle and Beltagy, Iz and Downey, Doug and Smith, Noah A.",
    booktitle = "Proceedings of ACL",
    year = "2020",
    url = "https://arxiv.org/abs/2004.10964",
}
```
