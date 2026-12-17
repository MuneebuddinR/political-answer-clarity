# Political Answer Clarity (SemEval-2026 Task 6: CLARITY)

Classifies presidential-interview answers by clarity (Subtask 1, 3 classes) and evasion strategy (Subtask 2, 9 classes).

Built as a course project for CS421 (Natural Language Processing).

## Layout
- `src/config.py` – paths, label inventory, evasion→clarity hierarchy, input assumptions (fields, MAX_LEN, chunk size)
- `src/data.py` – loads QEvasion parquet files; grouped train/dev split by answer text
- `src/metrics.py` – official macro-F1 ("correct if it matches any annotator") + hierarchical prob. mapping
- `src/features.py` – TF-IDF + handcrafted cues; chunked frozen MiniLM embeddings
- `src/train_classic.py` – majority, TF-IDF+LR, embedding+LR (direct and hierarchical)
- `src/train_transformer.py` – fine-tunes DistilRoBERTa cross-encoder on evasion labels (CPU, ~3 h)
- `src/analyze.py` – results table, confusion matrices, length/agreement breakdowns, example dump
- `outputs/` – logs, confusion matrices, `results_table.csv`, `analysis_summary.json` (the per-example prediction files are not included, see Data)
- `report/report.html` → `report/report.pdf`

## Reproduce
```
python -c "from huggingface_hub import snapshot_download as s; s('ailsntua/QEvasion', repo_type='dataset', local_dir='data/QEvasion')"
python -c "from huggingface_hub import snapshot_download as s; [s(m) for m in ['distilroberta-base','sentence-transformers/all-MiniLM-L12-v2']]"
python -m src.train_classic
python -m src.train_transformer
python -m src.analyze
```
On this machine `transformers` crashes when it opens a network connection, so models are pre-downloaded
and loaded with `HF_HUB_OFFLINE=1` (set inside the scripts).

Render the PDF (Edge headless):
```
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless --no-pdf-header-footer --print-to-pdf="report\report.pdf" "report\report.html"
```

## Data

The model is trained and evaluated on the QEvasion dataset (ailsntua/QEvasion on Hugging Face), which is licensed CC BY-NC-ND 4.0. The dataset is not included in this repository, and neither are the files that quote its text (per-example predictions and example dumps); the Reproduce commands above download it and regenerate them. Please credit the dataset authors if you build on this work.
