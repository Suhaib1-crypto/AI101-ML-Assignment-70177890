# Concrete Compressive Strength Dataset (Task A2)

## Source & Access
- **Dataset Name:** Concrete Compressive Strength
- **Repository:** UCI Machine Learning Repository (Dataset ID: 165)
- **URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Citation:** I.-C. Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," *Cement and Concrete Research*, vol. 28, no. 12, pp. 1797–1808, 1998. (UCI ML Repository, DOI: `10.24432/C5PK67`).
- **License:** CC BY 4.0

## How to Download / Load
```python
from ucimlrepo import fetch_ucirepo
concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets
```
No raw dataset files are committed to GitHub.
