"""Baseline & Random Feature Selection Comparison (without Firefly optimization)."""

from firefly_project import evaluate_model_on_test, load_data, random_selection_benchmark


def main():
    X_train, y_train, X_test, y_test = load_data()

    print("Running model WITHOUT optimization (all 500 features, linear SVC)...")
    baseline = evaluate_model_on_test(
        X_train, y_train, X_test, y_test, selected_indices=None, kernel="linear", C=1.0
    )
    print(f"Accuracy without optimization: {baseline['accuracy']:.4f} ({baseline['n_features']} features)")

    print("\nRunning Random Feature Selection (linear SVC)...")
    random_res = random_selection_benchmark(
        X_train, y_train, X_test, y_test, target_ratio=0.5, kernel="linear", C=1.0, seed=42
    )
    print(f"Random Selection Accuracy: {random_res['accuracy']:.4f} ({random_res['n_features']} features)")


if __name__ == "__main__":
    main()
