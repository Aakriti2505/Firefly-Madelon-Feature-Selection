# Firefly–Madelon Feature Selection

A research and experimentation project exploring **binary Firefly Algorithm–based feature selection** for the UCI Madelon classification dataset, using an SVM wrapper evaluator. The project also includes a FastAPI backend and an interactive browser dashboard for exploring optimization runs.

> **Reproducibility note:** The current implementation loads the Madelon *training* and *validation* splits (`madelon_train.*` and `madelon_valid.*`). The saved experiment summary reports results on that validation split; it should not be described as a held-out test-set result.

## What this project explores

- Binary metaheuristic search over a 500-dimensional feature mask.
- Wrapper-based evaluation with an SVM classifier and cross-validation.
- A fitness objective balancing classification accuracy and the number of selected features.
- Comparison against an all-feature baseline and random feature selection.
- Optimization telemetry and plots.
- A FastAPI service and interactive dashboard for viewing saved runs and launching configured runs.

## Repository layout

```text
.
├── firefly_project.py       # Firefly optimizer, evaluation and plotting
├── withoutml.py             # Baseline/random comparison entry point
├── server.py                # FastAPI dashboard backend
├── project.ipynb            # Notebook experiment
├── requirements.txt
├── data/
│   └── README.md            # Dataset download and placement instructions
├── outputs/
│   └── README.md            # Saved experiment output notes
└── web/
    └── index.html           # Interactive dashboard
```

The raw dataset files are not committed. Download them from the [UCI Madelon dataset page](https://archive.ics.uci.edu/dataset/171/madelon) and place the required files in `data/` as described in [data/README.md](data/README.md).

## Results snapshot

The included `outputs/run_results.json` records one saved run with the following reported values:

| Method | Validation accuracy | F1-score | Features |
|---|---:|---:|---:|
| All-feature baseline | 59.83% | 60.03% | 500 |
| Random selection | 57.50% | 57.43% | 153 |
| Firefly-selected subset | 60.83% | 60.64% | 153 |

In this run, the Firefly solution retained **153 of 500 features** (a **69.4% reduction**) and improved validation accuracy by approximately **1.00 percentage point** over the all-feature baseline.

These are results from the saved experiment configuration, not a claim of broad generalization. The optimization is stochastic and results can vary with hyperparameters, random seed, and data split. The current saved run also has a short optimization budget (8 fireflies and 10 iterations); run multiple seeds and report mean and standard deviation before drawing strong conclusions.

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/Aakriti2505/Firefly-Madelon-Feature-Selection.git
cd Firefly-Madelon-Feature-Selection

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows: .venv\\Scripts\\activate

pip install -r requirements.txt
```

Download and extract the dataset files into `data/` before running the scripts.

## Run the experiment

```bash
python firefly_project.py
```

The script writes experiment telemetry and plots to `outputs/`.

Run the baseline/random comparison:

```bash
python withoutml.py
```

## Launch the interactive dashboard

```bash
uvicorn server:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

The dashboard is served by the FastAPI application. Live optimization requires the dataset files to be present in `data/`.

## Fitness objective

The optimizer evaluates a candidate feature mask using a score of the form:

```text
fitness = cross-validation accuracy
          - lambda * (selected feature count / total feature count)
```

This encourages compact feature subsets while retaining predictive performance. The SVM kernel and optimization parameters are configurable in the implementation and dashboard.

## Dependencies

- Python
- NumPy and pandas
- scikit-learn
- Matplotlib
- FastAPI and Uvicorn

See [requirements.txt](requirements.txt).

## Dataset reference

The Madelon dataset is part of the NIPS 2003 feature selection challenge and is hosted by the UCI Machine Learning Repository. Please consult the [UCI dataset page](https://archive.ics.uci.edu/dataset/171/madelon) for dataset details and terms of use.

## Future improvements

- Add repeated-seed experiments and confidence intervals.
- Separate validation and final test evaluation more explicitly.
- Add automated tests for data loading, fitness evaluation, and optimizer behavior.
- Track runtime and model-evaluation counts alongside accuracy and feature reduction.
- Add a reproducible environment lock file and CI workflow.

---
Built as an applied exploration of nature-inspired optimization and wrapper-based feature selection.
