# Dry Bean Dataset (Task A3)

## Source & Access
- **Dataset Name:** Dry Bean Dataset
- **Repository:** UCI Machine Learning Repository (Dataset ID: 602)
- **URL:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- **Citation:** M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques," *Computers and Electronics in Agriculture*, vol. 174, 105507, 2020. (UCI ML Repository, DOI: `10.24432/C50S4B`).
- **License:** CC BY 4.0

## How to Download / Load
```python
from ucimlrepo import fetch_ucirepo
bean = fetch_ucirepo(id=602)
X = bean.data.features
y = bean.data.targets
```
No raw dataset files are committed to GitHub.
