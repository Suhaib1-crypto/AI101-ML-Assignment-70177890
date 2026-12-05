# Task C2 Dataset: BBC XSum (`EdinburghNLP/xsum`)

- **Hugging Face Dataset:** `EdinburghNLP/xsum` (Extreme Summarisation)
- **Original Splits:** ~204,045 train / 11,332 validation / 11,334 test BBC news articles paired with single-sentence editorial summaries.
- **Task C2 Subset (`seed=42`):** `20,000` train / `1,000` validation / `1,000` test pairs sampled cleanly from the official splits.
- **Download Instructions:** Run Cell 2 in `C2_notebook.ipynb` (`load_dataset("EdinburghNLP/xsum")`) on Google Colab or Kaggle (T4 GPU recommended). No raw dataset files or model checkpoints are committed to Git.
