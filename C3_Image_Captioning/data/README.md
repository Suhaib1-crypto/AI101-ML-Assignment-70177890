# Flickr8k Image Captioning Dataset (Task C3)

## Source & Access
- **Dataset Name:** Flickr8k
- **Repository:** Kaggle (`adityajn105/flickr8k`)
- **URL:** https://www.kaggle.com/datasets/adityajn105/flickr8k
- **Citation:** M. Hodosh, P. Young, and J. Hockenmaier, "Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics," *Journal of Artificial Intelligence Research (JAIR)*, vol. 47, pp. 853–899, 2013.
- **License:** Publicly available for research / academic use (via Kaggle `adityajn105/flickr8k`).

## Size & Structure
- **8,091 images** (`.jpg`) with **5 reference captions** per image (**40,455 captions** total) in `captions.txt`.
- Split by **image** into `6,000` train / `1,000` validation / `1,091` test images so all 5 captions of an image remain in the same split.

## How to Run (Google Colab / Kaggle T4 GPU Recommended)
This task requires CNN feature extraction (ResNet-50) and LSTM/Attention sequence-to-sequence training over 8,091 images, which is designed for a **T4 GPU** runtime:
1. Open `C3_notebook.ipynb` in **Google Colab** (`Runtime -> Change runtime type -> T4 GPU`) or **Kaggle Notebooks** (`Accelerator -> GPU T4 x2`).
2. Run all cells from top to bottom — the notebook downloads `adityajn105/flickr8k` automatically via `kagglehub` and saves checkpoints to Google Drive.
3. Download the executed notebook (`File -> Download .ipynb`) and generated figures (`figures/*.png`) back into `C3_Image_Captioning/`.
