# CS24200 Project 3: PCA, SVD and Clustering

Purdue CS24200 (Fall 2026). Builds a user × movie ratings matrix from the MovieLens `ml-latest-small` dataset, clusters users with k-means, and reduces dimensionality with PCA and SVD.

## Setup

1. Download [`ml-latest-small`](https://grouplens.org/datasets/movielens/latest/) and unzip it so the CSVs are in `data/ml-latest-small/`.
2. Install dependencies (Python 3.12+, [uv](https://docs.astral.sh/uv/)):
    ```bash
    uv sync
    ```

## Running

Run each script from the project root:

```bash
uv run src/section1.py   # build the matrix, top items and users
uv run src/section2.py   # k-means, inertia plot, per-cluster top items
uv run src/section3.py   # PCA on movies
uv run src/section4.py   # SVD on users
```

Plots are saved to `figures/`.

## Report

```bash
cd report
latexmk -pdf report.tex
```

## Layout

- `src/`: code (`process.py` has the shared loading and matrix helpers)
- `figures/`: generated plots
- `report/`: LaTeX source and the built PDF
- `data/`: dataset (not committed)
