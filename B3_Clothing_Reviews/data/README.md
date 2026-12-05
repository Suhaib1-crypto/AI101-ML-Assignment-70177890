# Women's E-Commerce Clothing Reviews Dataset (Task B3)

## Source & Access
- **Dataset Name:** Women's E-Commerce Clothing Reviews
- **Repository:** Kaggle (`nicapotato/womens-ecommerce-clothing-reviews`)
- **URL:** https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- **Citation:** N. Agarwal, "Women's E-Commerce Clothing Reviews," Kaggle, 2018.
- **License:** CC0: Public Domain

## How to Download
Option 1 — Using `kagglehub` (works cleanly in Python / Colab):
```python
import kagglehub
path = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
```

Option 2 — Using the official Kaggle CLI (requires `~/.kaggle/kaggle.json`):
```bash
kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews --unzip -p B3_Clothing_Reviews/data/
```

Place `Womens Clothing E-Commerce Reviews.csv` inside `B3_Clothing_Reviews/data/`. Raw CSV files are excluded from Git via `.gitignore`.
