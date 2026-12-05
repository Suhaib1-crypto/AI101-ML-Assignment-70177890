# AI101-ML-Assignment-70177890

**Introduction to Artificial Intelligence (AI-101) — Fall 2026**  
**Instructor:** Dr. Muhammad Awais (Department of Intelligent Systems, The University of Lahore)

## Student Details
| Field | Value |
|---|---|
| **Name** | SUHAIB ASHIQ |
| **Roll No / SAP ID** | 70177890 |
| **Section** | `[YOUR_SECTION]` |
| **GitHub Username** | `[YOUR_GITHUB_USERNAME]` |
| **Repository URL** | `https://github.com/[YOUR_GITHUB_USERNAME]/AI101-ML-Assignment-70177890` |

## Tasks Overview

### Graded Tasks (1 from each Pool)
| Pool | Task ID | Task Title | Notebook | Report (PDF / TeX Template) | Status |
|---|---|---|---|---|---|
| Pool A | **A1** | Breast Cancer Diagnosis | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [70177890_A1_Report.pdf](A1_Breast_Cancer/report/70177890_A1_Report.pdf) | Complete (Local) |
| Pool B | **B3** | Clothing Review Star Ratings | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [70177890_B3_Report.pdf](B3_Clothing_Reviews/report/70177890_B3_Report.pdf) | Complete (Local) |
| Pool C | **C3** | Image Captioning (Flickr8k) | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70177890_C3_Report.tex](C3_Image_Captioning/report/source/70177890_C3_Report.tex) | Colab-Ready (Needs T4 GPU Run) |

### Bonus Tasks (All Remaining 6 Tasks)
| Pool | Task ID | Task Title | Notebook | Report (PDF / TeX Template) | Status |
|---|---|---|---|---|---|
| Pool A | **A2** | Concrete Compressive Strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70177890_A2_Report.pdf](A2_Concrete_Strength/report/70177890_A2_Report.pdf) | Complete (Local) |
| Pool A | **A3** | Dry Bean Variety Recognition | [A3_notebook.ipynb](A3_Dry_Bean/A3_notebook.ipynb) | [70177890_A3_Report.pdf](A3_Dry_Bean/report/70177890_A3_Report.pdf) | Complete (Local) |
| Pool B | **B1** | Fraudulent Job Postings | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177890_B1_Report.pdf](B1_Fake_Job_Postings/report/70177890_B1_Report.pdf) | Complete (Local) |
| Pool B | **B2** | Wine Critic-Score Prediction | [B2_notebook.ipynb](B2_Wine_Reviews/B2_notebook.ipynb) | [70177890_B2_Report.pdf](B2_Wine_Reviews/report/70177890_B2_Report.pdf) | Complete (Local) |
| Pool C | **C1** | English-to-Urdu Machine Translation | [C1_notebook.ipynb](C1_EN_UR_Translation/C1_notebook.ipynb) | [70177890_C1_Report.tex](C1_EN_UR_Translation/report/source/70177890_C1_Report.tex) | Colab-Ready (Needs T4 GPU Run) |
| Pool C | **C2** | Abstractive News Summarisation (XSum) | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [70177890_C2_Report.tex](C2_News_Summarisation/report/source/70177890_C2_Report.tex) | Colab-Ready (Needs T4 GPU Run) |

## How to Run Locally (Python 3.11)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

For Pool C tasks (`C1`, `C2`, `C3`), open the corresponding `.ipynb` in **Google Colab** or **Kaggle Notebooks** with a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`), run all cells top-to-bottom (checkpoints and figures auto-save to Google Drive), replace the `[PENDING COLAB RUN]` placeholders in `report/source/70177890_<TaskID>_Report.tex` with the printed outputs, and compile to PDF with `tectonic` or `pdflatex`.

## Additional Documentation
- [AI_DISCLOSURE.md](AI_DISCLOSURE.md) — Truthful per-task disclosure of Antigravity AI assistance and verification scope.
- [VIVA_NOTES.md](VIVA_NOTES.md) — Plain-language Viva study guide explaining every task's models, leakage prevention, ablations, and failure modes.
