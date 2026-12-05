# OPUS-100 English–Urdu Translation Dataset (Task C1)

## Source & Access
- **Dataset Name:** OPUS-100 (`Helsinki-NLP/opus-100`, config `en-ur`)
- **Repository:** Hugging Face Datasets
- **URL:** https://huggingface.co/datasets/Helsinki-NLP/opus-100
- **Pretrained Comparison Model:** https://huggingface.co/Helsinki-NLP/opus-mt-en-ur
- **Citation:** B. Zhang, P. Williams, I. Titov, and R. Sennrich, "Improving Massively Multilingual Neural Machine Translation and Zero-Shot Translation," *ACL*, 2020. (OPUS-100 corpus, Tiedemann, 2012).
- **License:** Publicly available OPUS research corpus.

## Size & Usage
- ~750k raw training pairs, 2,000 validation pairs, and 2,000 test pairs.
- Following the assignment specification, `C1_notebook.ipynb` cleans the raw splits (removing empty/duplicate pairs, length ratio > 3, sentences > 30 tokens, and targets lacking Urdu script), samples a cleaned **75,000** training subset (within the required 50k–100k range), and trains on a **Google Colab / Kaggle T4 GPU** runtime.
