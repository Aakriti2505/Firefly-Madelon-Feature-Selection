# Dataset files

The raw Madelon data files are intentionally not tracked in this repository.

1. Download the **Madelon** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/171/madelon).
2. Extract the dataset files into this directory.
3. Ensure the following files are available here:

```text
data/
├── madelon_train.data
├── madelon_train.labels
├── madelon_valid.data
└── madelon_valid.labels
```

The current `load_data()` implementation uses the training split for fitting and the validation split for evaluation. The additional test split, if downloaded, is not currently used by that function.

Do not rename the files unless you also update `resolve_data_dir()` / `load_data()` in `firefly_project.py`.
