# AI-101 Machine Learning Assignment — Viva Defense Notes (SUHAIB ASHIQ, Roll No. 70177890)

This guide explains **what was done, why each choice was made, and what key findings emerged** across all 9 tasks in clear, plain language for your oral viva.

---

## Core Concepts Asked Across Every Task

1. **What is Data Leakage and how did we prevent it?**
   - *Definition:* Allowing information from validation or test examples to leak into training or preprocessing (e.g., fitting a `StandardScaler`, `SimpleImputer`, `OneHotEncoder`, `TfidfVectorizer`, PCA projection, or BPE/word vocabulary on the full dataset before splitting). That makes test scores artificially optimistic because the model indirectly "saw" the test distribution.
   - *How we prevented it:* In every single notebook, we **split the raw dataset first** (`random_state=42`) using stratified/group/chronological rules appropriate to the task, and wrapped preprocessors inside scikit-learn `Pipeline` / `ColumnTransformer` (or fitted vocabularies/SentencePiece strictly on the training split). The test set was touched **once** at the very end.

2. **Why fix `RANDOM_SEED = 42`?**
   - Ensures deterministic splits, weight initialization, subsampling, and cross-validation folds so another reviewer running our notebook gets reproducible metrics.

3. **Why compare against a Dummy / Lead-1 / Simple baseline?**
   - A trivial baseline reveals when a metric is misleading (for example, predicting "always benign" or "always real job" already scores high **Accuracy** under class imbalance, or **Mean Baseline** shows real $R^2$ lift).

---

## Graded Tasks (Prepare These Deeply First!)

### Task A1 — Breast Cancer Diagnosis (Tabular Binary Classification)
- **Target encoding:** Remapped so `1 = malignant` (positive medical risk class) and `0 = benign`, ensuring Recall/Sensitivity directly measures catching cancer cases.
- **Why Accuracy misleads:** Always predicting benign (`DummyClassifier`) gets `0.6316` accuracy on test (`63.2%`), yet catches **0%** of cancers (`Recall = 0`). False Negatives (missing cancer) are far costlier than False Positives (extra biopsy).
- **Best models (`random_state=42`):** `LogisticRegression (C=0.1, balanced)` achieved Test Accuracy `0.9912`, Precision `1.0000`, Recall `0.9762`, F1 `0.9880`, ROC-AUC `0.9977` (CV F1 `0.9671 ± 0.0112`). `SVM-RBF (C=5, gamma='scale')` topped 5-fold CV (`0.9731 ± 0.0117`) and scored `0.9630` Test F1 (`Recall = 0.9286`). Tree ensembles (`RF 0.9630`, `GB 0.9500`) performed slightly behind linear/kernel boundaries on smooth, strongly correlated geometry.
- **Threshold Study (SVM-RBF):** Default threshold (`0.50`) gave 3 False Negatives (`Recall = 0.9286`). Lowering to `0.435` cut False Negatives from 3 to 2 (`Recall = 0.9524`) at **zero precision cost (`0.0000`)**; lowering further to `0.300` reached `Recall = 0.9762` (`FN=1, FP=2`, precision cost `-0.0465`).
- **Multicollinearity check:** Dropping 10 redundant features with `|r| > 0.90` computed on `X_train` only slightly changed F1 (`LogReg -0.0123`, `SVM +0.0126`, `RF -0.0516`, `GB -0.0250`), showing linear/kernel margins stay stable while trees miss finer split combinations.

### Task B3 — Women's E-Commerce Clothing Reviews (Structured + Text Ordinal Classification)
- **Target & Leakage Trap (`Recommended IND`):** Dropping 845 rows with empty `Review Text` leaves `22,641` rows split `70/15/15` (`15,848 / 3,396 / 3,397`). We strictly **excluded `Recommended IND`** because it is written at submission time alongside the star rating (proxy target leakage).
- **Why Accuracy misleads on skewed ratings:** Reviews are heavily skewed toward 5-star ratings (~55%+). Unweighted models (`LogReg(None)`) achieve higher Accuracy (`0.6547`) by over-predicting 5 stars while collapsing on rare 1–3 star reviews (Macro-F1 `0.4466`). Adding `class_weight='balanced'` improves minority sensitivity (Macro-F1 rises to `0.4850` for `LogReg(bal)`, `0.4757` for `LinearSVC(bal)`, and `0.4942` for `LightGBM(bal)`).
- **Why MAE matters alongside Macro-F1:** Predicting 4 instead of 5 is a small ordinal error (`error = 1`), whereas predicting 1 instead of 5 (`error = 4`) is severe. Unweighted `LogReg` gets better MAE (`0.4254` vs `0.4572`) because accuracy aligns with minimizing majority error, while Macro-F1 rewards balanced class boundaries.
- **Mandatory Ablation (`LogReg balanced`):** Structured metadata only (Age, Positive Feedback Count, Division/Department/Class) scored **Macro-F1 `0.2045` (MAE `1.4922`)**; Text only (12k TF-IDF) jumped to **Macro-F1 `0.4697` (MAE `0.4890`)**; Combined reached **Macro-F1 `0.4850` (MAE `0.4572`)** — proving sentiment words inside the review text dominate metadata.
- **3-Class Sentiment Collapse & Error Analysis:** Merging `{1,2}->Negative`, `{3}->Neutral`, `{4,5}->Positive` jumps `LogReg(bal)` to Accuracy `0.8148` and Macro-F1 `0.6525`, because **`561 / 1,260` (`44.5%`)** of all 5-class errors happen purely between adjacent **4 vs 5 stars** (e.g., praising fit while noting one minor flaw, or sarcastic short remarks).

### Task C3 — Flickr8k Image Captioning (Vision + Sequence Colab-Ready)
- **Image-Level Split:** Splitting strictly by unique image (`6,000 train / 1,000 val / 1,091 test`) keeps all 5 human captions per image together so identical photos never cross into val/test. Vocabulary (`min_freq=5`) is built strictly on training captions.
- **Two Trained Architectures + BLIP:**
  1. **Model 1 (`MergeCaptioner`):** Frozen ResNet-50 (`2048`-d global feature) + LSTM reading caption tokens -> fused right before predicting the next word. Fast, low VRAM, cached `.npy` features.
  2. **Model 2 (`AttentionCaptioner` — Show, Attend and Tell):** Uses ResNet-50 $7\times 7 \times 2048$ spatial grid cached on disk (`memmap`) with Bahdanau spatial attention, letting each generated word attend to specific image regions (overlayable on $7\times 7$ heat-maps).
  3. **Model 3 (Optional Pretrained Comparison):** Zero-shot `Salesforce/blip-image-captioning-base`.
- **Greedy vs. Beam Search ($k=3, 5$):** Greedy picks the single highest-probability word per step, which can trap the decoder in generic phrases; Beam Search keeps top-$k$ sequences by cumulative length-normalized log-probability, improving Corpus BLEU-1..4 though too wide a beam can favor shorter, safer captions. *(Execute `C3_notebook.ipynb` on Colab T4 GPU to collect final BLEU numbers.)*

---

## Bonus Tasks (Pools A, B, and C)

### Task A2 — Concrete Compressive Strength (Tabular Regression)
- **Dataset & Feature Engineering:** `1,030` samples split `80/20` (`824 / 206`). Adding just two civil-engineering features (`water_cement_ratio` and `log_age`) transformed Linear Regression (`RMSE 9.7965 -> 6.5623`, `$R^2$ 0.6276 -> 0.8329`) because concrete curing follows logarithmic time kinetics and Abrams' water-cement law!
- **Best Model:** Gradient Boosting on engineered features reached Test **RMSE `4.4058` MPa**, **MAE `3.0118` MPa**, **$R^2$ `0.9247`** (beating RF `5.3883`, MLP `5.2525`, Poly+Ridge `5.9222`).
- **Age Error Band Insight:** Error is lowest on mature concrete (`>28d` RMSE `3.313`) and young mixes (`<=7d` RMSE `3.790`), and highest in standard curing (`8-28d` RMSE `5.290`) where rapid hydration sensitivity varies across blast-furnace slag and fly-ash blends.

### Task A3 — Dry Bean Variety Recognition (Multi-Class Tabular)
- **Split & Balance:** `13,611` beans across 7 varieties (`9,527 / 2,042 / 2,042` stratified `70/15/15`).
- **Results:** `SVM-RBF` led with Macro-F1 `0.9360` (`None`) / `0.9353` (`balanced`, Acc `0.9256`/`0.9236`), closely followed by `RF` (`0.9328`/`0.9298`), `MLP` (`0.9324`), and `LogReg` (`0.9322`). `BOMBAY` scored `78/78` (`1.0000` F1) because it is physically giant, whereas `76` test errors occurred between overlapping `DERMASON` and `SIRA`.
- **PCA Study (`k=2, 4, 8, 16`):** Fitted inside `Pipeline` on `X_train` only. Macro-F1 reached `0.8773` (`k=2`), `0.8999` (`k=4`), and **`0.9356` (`k=8`, `100.0%` of full `k=16` `0.9353`)** — showing the 16 geometric measurements contain strong collinearity captured cleanly in 8 orthogonal axes.

### Task B1 — Fraudulent Job Postings (Severe Class Imbalance, ~4.85% Fraud)
- **Setup:** `17,880` postings split `70/15/15` (`12,516 / 2,682 / 2,682`), combining **11 explicit missingness indicators** (e.g., missing company logo/salary/department), structured fields, and 20k TF-IDF text features.
- **Why Accuracy Fails:** Predicting "always real" achieves `95.15%` Accuracy (`0.9515`) while missing **100% of scams** (`Fraud F1 = 0`). We evaluate **Fraud F1** and **PR-AUC** instead.
- **Best Model & Ablation (`Linear SVM`):** Fraud F1 **`0.8678`**, PR-AUC **`0.9424`**, ROC-AUC `0.9911` (`2,545 TN, 7 FP, 25 FN, 105 TP`). Ablation on `Linear SVM`: Metadata-only Fraud F1 `0.4689` (`PR-AUC 0.4101`), Text-only `0.8492` (`0.9192`), Combined `0.8678` (`0.9424`). Red-flag phrases (money transfers, vague work-from-home promises) combine with missing `has_company_logo` / metadata cues.

### Task B2 — Wine Critic-Score Prediction (Text + Metadata Regression)
- **Pre-Split Deduplication Leakage Check:** Removing `10,016` duplicate descriptions left `119,955` unique reviews (`95,964 / 11,995 / 11,996` `80/10/10` split). Without deduplication, `1,576` test rows leak verbatim descriptions from training and artificially lower RMSE from **`1.4993` (`$R^2=0.7655$`)** to **`1.4639` (`$R^2=0.7734$`)**!
- **Ablation (`Ridge Regression`, $\alpha=1.0$):** Metadata-only (`ln(price)` + top-40 country/variety/province/winery) scored **RMSE `2.3390` (`$R^2=0.4292$`)**, Text-only (15k TF-IDF) **`1.6825` (`0.7046`)**, Combined **`1.4993` (`0.7655`, MAE `1.1751`)**, outperforming `LinearSVR` (`1.5542`) and `LightGBM` (`1.6631`) on high-dimensional sparse TF-IDF.
- **Regression to the Mean:** Score-band evaluation shows negative bias at low scores (`80-84`: mean actual `83.14`, predicted `84.28`, bias `-1.1487`) and positive bias at elite scores (`95-100`: actual `95.66`, predicted `94.03`, bias `+1.6266`), while the dense middle (`85-89`) has the lowest MAE (`1.0413`).

### Task C1 — English-to-Urdu Machine Translation (OPUS-100 Colab-Ready)
- **Cleaning & Contamination Check:** Five cleaning filters remove empty pairs, duplicates, non-Urdu-script targets (`[\u0600-\u06FF]`), lengths $>30$ tokens, and length ratios $>3.0$, followed by removing any train EN sentences overlapping official `validation`/`test` (`2,000`/`2,000`) before sampling `75,000` training pairs (`seed=42`).
- **Why SentencePiece BPE (`8,000` per language):** Urdu has rich morphology and variable space/ZWNJ usage; word-level vocabularies suffer severe `<unk>` rates on unseen test inflections, whereas BPE splits unknown compounds into subwords strictly from the training split.
- **Models & Decoding:** BiGRU Encoder-Decoder with **Bahdanau Attention** aligns English **SVO** to Urdu **SOV** word order (visualized in heat-maps), compared across Greedy vs Beam Search ($k=4$) and pretrained **`Helsinki-NLP/opus-mt-en-ur`** (`sacreBLEU` & `chrF`, plus length buckets). *(Execute `C1_notebook.ipynb` on Colab T4 GPU for metrics.)*

### Task C2 — Abstractive News Summarisation (BBC XSum Colab-Ready)
- **Subset & Abstractiveness:** `20,000 train / 1,000 val / 1,000 test` (`seed=42`) from `EdinburghNLP/xsum`. XSum has an extreme compression ratio and high novel-bigram percentage because summaries synthesize editorial takeaways across the body rather than copying the opening sentence (making **Lead-1** far weaker than on CNN/DailyMail).
- **Models & Hallucination Audit:** Compares **Lead-1**, a shared-10k-BPE **BiGRU + Attention** (`400 -> 40` token cap, early stopping), and 3-epoch fine-tuned **`t5-small`** with beam search (`k=4`) and **`no_repeat_ngram_size=3`** (suppressing Model 1's repetition loops). Includes a 20-sample printout helper for manually counting factual hallucinations in `t5-small`. *(Execute `C2_notebook.ipynb` on Colab T4 GPU for ROUGE-1/2/L & counts.)*
