# Breast Cancer Wisconsin (Diagnostic) Dataset (Task A1)

## Source & Access
- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic)
- **Repository:** UCI Machine Learning Repository (Dataset ID: 17)
- **URL:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Citation:** W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," *IS&T/SPIE International Symposium on Electronic Imaging: Science and Technology*, vol. 1905, pp. 861–870, 1993. (Also Wolberg et al., UCI ML Repository, 1995, DOI: `10.24432/C5DW2B`).
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International)

## How to Download / Load
This dataset is small (569 samples, 30 numeric features) and ships directly with `scikit-learn`:

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
```

Alternatively, using `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo
bc = fetch_ucirepo(id=17)
X, y = bc.data.features, bc.data.targets
```

No raw data files are committed to this repository in accordance with the assignment instructions.
