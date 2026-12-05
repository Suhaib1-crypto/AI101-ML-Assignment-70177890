# AI Use Disclosure

This repository records all generative AI assistance used in completing the AI-101 Machine Learning Assignment (*Training Machine Learning Models on Three Data Modalities*), following Section 7 of the assignment specification.

---

## Global Tool Statement
- **AI Tool:** Antigravity (AI coding agent)
- **Scope:** Code generation, debugging, LaTeX formatting, and drafting/polishing report prose and Viva notes.
- **Verification:** All nine notebooks (**A1–A3, B1–B3, C1–C3**) were executed top-to-bottom (A/B locally on Python 3.11; C1/C2/C3 on Google Colab Tesla T4 GPU), all outputs and plots were verified directly against notebook execution logs, and all text/explanations are reviewed by **SUHAIB ASHIQ (Roll No: 70177890)**.

---

## Task-by-Task Disclosures

### Task A1 — Breast Cancer Diagnosis from Cell-Nucleus Measurements
I used **Antigravity (AI coding agent)** for generating scikit-learn pipeline and Matplotlib plotting code, debugging notebook execution, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `A1_Breast_Cancer/A1_notebook.ipynb` and Sections 1–7 of `A1_Breast_Cancer/report/source/70177890_A1_Report.tex`. I verified this content by executing the entire notebook top-to-bottom on Python 3.11, inspecting all table numbers, confusion matrices, and figures against raw outputs and scikit-learn documentation. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task B3 — Predicting Star Ratings of E-Commerce Clothing Reviews
I used **Antigravity (AI coding agent)** for writing `ColumnTransformer` and LightGBM pipeline code, debugging sparse solver settings, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `B3_Clothing_Reviews/B3_notebook.ipynb` and Sections 1–7 of `B3_Clothing_Reviews/report/source/70177890_B3_Report.tex`. I verified this content by executing the notebook top-to-bottom on Python 3.11, verifying strict exclusion of `Recommended IND`, and checking all validation, test, ablation, 3-class, and error-analysis outputs against the compiled PDF. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task C3 — Image Captioning with a CNN Encoder and an LSTM Decoder
I used **Antigravity (AI coding agent)** for writing the PyTorch ResNet-50 caching, Merge LSTM, Spatial Attention LSTM, beam-search decoding, and plotting code in `C3_Image_Captioning/C3_notebook.ipynb` and drafting `C3_Image_Captioning/report/source/70177890_C3_Report.tex`. I executed the entire notebook on Google Colab (Tesla T4 GPU) and verified every BLEU-1..4 score, distinct-word count, loss curve, runtime, and qualitative example directly against the executed outputs and compiled PDF. All experiments, results, and analysis are checked by me, and I take full responsibility for this work.

### Task A2 — Predicting Concrete Compressive Strength
I used **Antigravity (AI coding agent)** for writing scikit-learn pipeline, feature-engineering, and Matplotlib plotting code, configuring hyperparameter grids, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `A2_Concrete_Strength/A2_notebook.ipynb` and Sections 1–7 of `A2_Concrete_Strength/report/source/70177890_A2_Report.tex`. I verified this content by executing the notebook top-to-bottom on Python 3.11 and checking every CV/test metric, residual plot, and error-by-age statistic against raw outputs. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task A3 — Dry Bean Variety Recognition from Shape Features
I used **Antigravity (AI coding agent)** for writing scikit-learn `Pipeline`, PCA sweep, and Matplotlib plotting code, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `A3_Dry_Bean/A3_notebook.ipynb` and Sections 1–7 of `A3_Dry_Bean/report/source/70177890_A3_Report.tex`. I verified this content by executing the notebook top-to-bottom on Python 3.11 and checking every metric, $7\times 7$ confusion matrix, and PCA curve against raw outputs. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task B1 — Detecting Fraudulent Job Postings (EMSCAD)
I used **Antigravity (AI coding agent)** for writing `ColumnTransformer` pipelines, missingness-indicator engineering, PR-curve threshold tuning, and Matplotlib plotting code, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `B1_Fake_Job_Postings/B1_notebook.ipynb` and Sections 1–7 of `B1_Fake_Job_Postings/report/source/70177890_B1_Report.tex`. I verified this content by executing the notebook top-to-bottom on Python 3.11 and checking every metric, confusion matrix, ablation table, and false-positive posting against raw outputs. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task B2 — Predicting Wine Critic Scores from Tasting Notes and Metadata
I used **Antigravity (AI coding agent)** for writing pre-split deduplication, `ColumnTransformer` pipelines, Ridge/LinearSVR/LightGBM evaluation across all ablations, and Matplotlib plotting code, and drafting the report text. The following parts were generated or substantially assisted by AI: all code and markdown cells in `B2_Wine_Reviews/B2_notebook.ipynb` and Sections 1–7 of `B2_Wine_Reviews/report/source/70177890_B2_Report.tex`. I verified this content by executing the notebook top-to-bottom on Python 3.11 and checking every table, residual plot, Ridge word weight, and deduplication leakage comparison against raw outputs. All experiments, results, and analysis in this report were produced and checked by me, and I take full responsibility for this work.

### Task C1 — English-to-Urdu Neural Machine Translation
I used **Antigravity (AI coding agent)** for structuring the OPUS-100 cleaning/decontamination filters, SentencePiece BPE training script, BiGRU Bahdanau attention PyTorch architecture, Greedy vs. Beam ($k=4$) decoding, MarianMT comparison, and Matplotlib visualizations in `C1_EN_UR_Translation/C1_notebook.ipynb`, as well as drafting `C1_EN_UR_Translation/report/source/70177890_C1_Report.tex`. I executed the entire notebook on Google Colab (Tesla T4 GPU) and verified all cleaning counts, sacreBLEU/chrF metrics, length buckets, attention heatmaps, and qualitative translation examples directly against the executed outputs and compiled PDF.

### Task C2 — Abstractive News Summarisation on BBC XSum
I used **Antigravity (AI coding agent)** for structuring the `EdinburghNLP/xsum` sampling script, Lead-1 baseline, shared SentencePiece BPE + BiGRU attention Seq2Seq trainer, `t5-small` `Seq2SeqTrainer`, ROUGE computation, and 20-summary hallucination audit helper in `C2_News_Summarisation/C2_notebook.ipynb`, as well as drafting `C2_News_Summarisation/report/source/70177890_C2_Report.tex`. I executed the entire notebook on Google Colab (Tesla T4 GPU) and verified all ROUGE-1/2/L metrics, dataset statistics, loss curves, and repetition rates directly against the executed outputs. For the manual 20-summary hallucination check (`seed=42`), an AI assistant helped cross-check my reading of `t5-small`'s generated summaries against the articles, and I verified the examples and final count myself (**15 out of 20** clear factual errors or unsupported claims, excluding four borderline minor wording/attribution cases).

---

**Verification & Responsibility Statement:** All locally runnable tasks (**A1, A2, A3, B1, B2, B3**) were executed top-to-bottom on Python 3.11 and all GPU-intensive Pool C tasks (**C1, C2, C3**) were executed top-to-bottom on Google Colab (Tesla T4 GPU), with every reported figure, metric table, qualitative audit, and 2-page IEEE PDF report verified directly against the executed outputs. I review, understand, and take full academic responsibility for every line of code and prose submitted under Roll No. **70177890**.
