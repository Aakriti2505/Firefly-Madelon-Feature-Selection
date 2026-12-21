"""Firefly Algorithm for Multi-Objective Feature Selection on UCI Madelon Dataset."""

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def resolve_data_dir(data_dir: Optional[str] = None) -> Path:
    """Locate the directory containing the Madelon dataset files."""
    if data_dir is not None:
        return Path(data_dir)
    base = Path(__file__).resolve().parent
    if (base / "data" / "madelon_train.data").exists():
        return base / "data"
    return base


def load_data(data_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and standardize the UCI Madelon train and validation datasets."""
    dpath = resolve_data_dir(data_dir)
    X_train = pd.read_csv(dpath / "madelon_train.data", sep=" ", header=None)
    y_train = pd.read_csv(dpath / "madelon_train.labels", header=None)

    X_test = pd.read_csv(dpath / "madelon_valid.data", sep=" ", header=None)
    y_test = pd.read_csv(dpath / "madelon_valid.labels", header=None)

    # Remove trailing empty columns caused by space-separated format
    X_train = X_train.dropna(axis=1)
    X_test = X_test.dropna(axis=1)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        y_train.values.ravel(),
        X_test_scaled,
        y_test.values.ravel(),
    )


def build_svc(kernel: str = "rbf", C: float = 10.0, gamma_svc: float = 0.01) -> SVC:
    """Create an SVC classifier with consistent hyperparameters."""
    if kernel == "linear":
        return SVC(kernel="linear", C=C, cache_size=500)
    return SVC(kernel="rbf", C=C, gamma=gamma_svc, cache_size=500)


def evaluate_subset(
    solution: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lambda_penalty: float = 0.05,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma_svc: float = 0.01,
    cv: int = 3,
) -> Tuple[float, float, int]:
    """Evaluate a binary feature mask returning (fitness, cv_accuracy, n_selected)."""
    selected = np.where(solution == 1)[0]
    n_selected = int(len(selected))

    if n_selected == 0:
        return 0.0, 0.0, 0

    X_subset = X[:, selected]
    model = build_svc(kernel=kernel, C=C, gamma_svc=gamma_svc)
    cv_acc = float(cross_val_score(model, X_subset, y, cv=cv, n_jobs=1).mean())
    fitness_val = cv_acc - lambda_penalty * (n_selected / X.shape[1])
    return float(fitness_val), cv_acc, n_selected


class FireflyAlgorithm:
    """Binary Firefly Algorithm for multi-objective feature selection."""

    def __init__(
        self,
        n_fireflies: int = 12,
        max_iter: int = 20,
        alpha: float = 0.4,
        beta0: float = 1.0,
        gamma: float = 2.0,
        lambda_penalty: float = 0.05,
        kernel: str = "rbf",
        C: float = 10.0,
        gamma_svc: float = 0.01,
        cv: int = 3,
        init_prob: float = 0.3,
        seed: Optional[int] = 42,
    ):
        self.n_fireflies = n_fireflies
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta0 = beta0
        self.gamma = gamma
        self.lambda_penalty = lambda_penalty
        self.kernel = kernel
        self.C = C
        self.gamma_svc = gamma_svc
        self.cv = cv
        self.init_prob = init_prob
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def initialize(self, dim: int) -> np.ndarray:
        """Initialize binary firefly positions with controlled sparsity."""
        return (self.rng.random((self.n_fireflies, dim)) < self.init_prob).astype(int)

    def move_firefly(self, xi: np.ndarray, xj: np.ndarray, beta: float) -> np.ndarray:
        """Move firefly xi toward brighter firefly xj and binarize via sigmoid."""
        rand_step = self.alpha * (self.rng.random(len(xi)) - 0.5)
        continuous = xi + beta * (xj - xi) + rand_step
        prob = 1.0 / (1.0 + np.exp(-np.clip(continuous, -20.0, 20.0)))
        return (prob > 0.5).astype(int)

    def _eval(self, mask: np.ndarray, X: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
        return evaluate_subset(
            mask,
            X,
            y,
            lambda_penalty=self.lambda_penalty,
            kernel=self.kernel,
            C=self.C,
            gamma_svc=self.gamma_svc,
            cv=self.cv,
        )

    def optimize(
        self,
        X: np.ndarray,
        y: np.ndarray,
        progress_callback: Optional[Callable[[Dict], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Dict:
        """Run the Firefly optimization loop and return solution + full telemetry."""
        dim = X.shape[1]
        fireflies = self.initialize(dim)

        # Cache initial fitness evaluations
        evals = [self._eval(f, X, y) for f in fireflies]
        fitness_vals = np.array([e[0] for e in evals], dtype=float)
        acc_vals = np.array([e[1] for e in evals], dtype=float)
        feat_counts = np.array([e[2] for e in evals], dtype=int)

        best_idx = int(np.argmax(fitness_vals))
        best_solution = fireflies[best_idx].copy()
        best_fitness = float(fitness_vals[best_idx])
        best_acc = float(acc_vals[best_idx])
        best_n_features = int(feat_counts[best_idx])

        fitness_history: List[float] = []
        accuracy_history: List[float] = []
        feature_history: List[int] = []
        avg_fitness_history: List[float] = []
        iterations_telemetry: List[Dict] = []
        pareto_points: List[Dict] = [
            {
                "n_features": int(feat_counts[k]),
                "accuracy": round(float(acc_vals[k]), 4),
                "fitness": round(float(fitness_vals[k]), 4),
                "iteration": 0,
            }
            for k in range(self.n_fireflies)
        ]

        for t in range(self.max_iter):
            if should_stop and should_stop():
                break

            for i in range(self.n_fireflies):
                moved = False
                candidate = fireflies[i]
                for j in range(self.n_fireflies):
                    if fitness_vals[j] > fitness_vals[i]:
                        # Normalize Euclidean distance by sqrt(dim) so r in [0, 1]
                        r = float(np.linalg.norm(candidate - fireflies[j]) / np.sqrt(dim))
                        beta = self.beta0 * float(np.exp(-self.gamma * (r ** 2)))
                        candidate = self.move_firefly(candidate, fireflies[j], beta)
                        moved = True

                if moved:
                    cand_fit, cand_acc, cand_feats = self._eval(candidate, X, y)
                    fireflies[i] = candidate
                    fitness_vals[i] = cand_fit
                    acc_vals[i] = cand_acc
                    feat_counts[i] = cand_feats

                    pareto_points.append(
                        {
                            "n_features": cand_feats,
                            "accuracy": round(cand_acc, 4),
                            "fitness": round(cand_fit, 4),
                            "iteration": t + 1,
                        }
                    )

            iter_best_idx = int(np.argmax(fitness_vals))
            if fitness_vals[iter_best_idx] > best_fitness:
                best_fitness = float(fitness_vals[iter_best_idx])
                best_acc = float(acc_vals[iter_best_idx])
                best_n_features = int(feat_counts[iter_best_idx])
                best_solution = fireflies[iter_best_idx].copy()

            fitness_history.append(round(best_fitness, 4))
            accuracy_history.append(round(best_acc, 4))
            feature_history.append(best_n_features)
            avg_fitness_history.append(round(float(np.mean(fitness_vals)), 4))

            # Compress 500 features into 50 blocks of 10 features for lightweight UI heatmap
            swarm_state = []
            for k in range(self.n_fireflies):
                blocks = [
                    round(float(np.mean(fireflies[k, b * 10 : (b + 1) * 10])), 2)
                    for b in range(dim // 10)
                ]
                swarm_state.append(
                    {
                        "id": k,
                        "fitness": round(float(fitness_vals[k]), 4),
                        "accuracy": round(float(acc_vals[k]), 4),
                        "n_features": int(feat_counts[k]),
                        "blocks": blocks,
                        "is_best": k == iter_best_idx,
                    }
                )

            iter_data = {
                "iteration": t + 1,
                "best_fitness": round(best_fitness, 4),
                "best_accuracy": round(best_acc, 4),
                "best_n_features": best_n_features,
                "avg_fitness": round(float(np.mean(fitness_vals)), 4),
                "avg_n_features": round(float(np.mean(feat_counts)), 1),
                "swarm": swarm_state,
            }
            iterations_telemetry.append(iter_data)

            if progress_callback:
                progress_callback(iter_data)
            else:
                print(
                    f"Iteration {t + 1:02d}/{self.max_iter}: "
                    f"Best Fitness = {best_fitness:.4f} | "
                    f"CV Acc = {best_acc:.4f} | "
                    f"Features = {best_n_features}/{dim}",
                    flush=True,
                )

        return {
            "best_solution": best_solution,
            "best_fitness": best_fitness,
            "best_cv_accuracy": best_acc,
            "best_n_features": best_n_features,
            "fitness_history": fitness_history,
            "accuracy_history": accuracy_history,
            "feature_history": feature_history,
            "avg_fitness_history": avg_fitness_history,
            "iterations": iterations_telemetry,
            "pareto_points": pareto_points,
        }


def evaluate_model_on_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_indices: Optional[np.ndarray] = None,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma_svc: float = 0.01,
) -> Dict:
    """Fit SVC on training data (all or selected features) and compute test metrics."""
    if selected_indices is not None:
        X_tr = X_train[:, selected_indices]
        X_te = X_test[:, selected_indices]
        n_features = int(len(selected_indices))
    else:
        X_tr = X_train
        X_te = X_test
        n_features = int(X_train.shape[1])

    model = build_svc(kernel=kernel, C=C, gamma_svc=gamma_svc)
    model.fit(X_tr, y_train)
    preds = model.predict(X_te)

    cm = confusion_matrix(y_test, preds, labels=[-1, 1])
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "n_features": n_features,
        "confusion_matrix": cm.tolist(),
    }


def random_selection_benchmark(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_ratio: float = 0.5,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma_svc: float = 0.01,
    seed: int = 42,
) -> Dict:
    """Evaluate random feature selection on the test set."""
    rng = np.random.default_rng(seed)
    mask = (rng.random(X_train.shape[1]) < target_ratio).astype(int)
    selected = np.where(mask == 1)[0]
    if len(selected) == 0:
        selected = np.array([0])
    return evaluate_model_on_test(
        X_train, y_train, X_test, y_test, selected, kernel=kernel, C=C, gamma_svc=gamma_svc
    )


def save_plots(results: Dict, out_dir: Path) -> None:
    """Generate and save publication-quality convergence and comparison plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    iters = list(range(1, len(results["fitness_history"]) + 1))

    # 1. Fitness & CV Accuracy vs Iterations
    plt.figure(figsize=(8, 4.5))
    plt.plot(iters, results["fitness_history"], marker="o", label="Best Fitness", linewidth=2)
    plt.plot(iters, results["accuracy_history"], marker="s", linestyle="--", label="Best CV Accuracy", linewidth=2)
    plt.plot(iters, results["avg_fitness_history"], linestyle=":", label="Swarm Avg Fitness", linewidth=1.5)
    plt.title("Firefly Algorithm Convergence (Fitness & CV Accuracy)")
    plt.xlabel("Iteration")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "convergence_fitness_accuracy.png", dpi=150)
    plt.close()

    # 2. Selected Feature Count vs Iterations
    plt.figure(figsize=(8, 4.5))
    plt.plot(iters, results["feature_history"], marker="o", color="#f59e0b", linewidth=2)
    plt.title("Selected Features vs Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Number of Selected Features")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "convergence_features.png", dpi=150)
    plt.close()

    # 3. Method Comparison Bar Chart
    methods = ["Baseline\n(All 500)", "Random\nSelection", "Firefly\nSelection"]
    accs = [
        results["baseline"]["accuracy"],
        results["random"]["accuracy"],
        results["firefly_test"]["accuracy"],
    ]
    colors = ["#64748b", "#3b82f6", "#10b981"]

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(methods, accs, color=colors, width=0.5)
    plt.ylim(0, max(accs) * 1.2)
    plt.title("Test Accuracy Comparison of Methods (UCI Madelon)")
    plt.ylabel("Accuracy")
    for bar, val in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.4f}", ha="center", fontweight="bold")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "method_comparison.png", dpi=150)
    plt.close()


def run_full_pipeline(
    n_fireflies: int = 8,
    max_iter: int = 10,
    alpha: float = 0.4,
    beta0: float = 1.0,
    gamma: float = 2.0,
    lambda_penalty: float = 0.05,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma_svc: float = 0.01,
    cv: int = 3,
    init_prob: float = 0.3,
    seed: int = 42,
    save_outputs: bool = True,
) -> Dict:
    """Run baseline, Firefly optimization, random benchmark, and final test evaluation."""
    t0 = time.time()
    X_train, y_train, X_test, y_test = load_data()

    baseline_metrics = evaluate_model_on_test(
        X_train, y_train, X_test, y_test, None, kernel=kernel, C=C, gamma_svc=gamma_svc
    )
    random_metrics = random_selection_benchmark(
        X_train, y_train, X_test, y_test, target_ratio=init_prob, kernel=kernel, C=C, gamma_svc=gamma_svc, seed=seed
    )

    fa = FireflyAlgorithm(
        n_fireflies=n_fireflies,
        max_iter=max_iter,
        alpha=alpha,
        beta0=beta0,
        gamma=gamma,
        lambda_penalty=lambda_penalty,
        kernel=kernel,
        C=C,
        gamma_svc=gamma_svc,
        cv=cv,
        init_prob=init_prob,
        seed=seed,
    )
    opt_out = fa.optimize(X_train, y_train)
    selected_indices = np.where(opt_out["best_solution"] == 1)[0]

    firefly_test_metrics = evaluate_model_on_test(
        X_train, y_train, X_test, y_test, selected_indices, kernel=kernel, C=C, gamma_svc=gamma_svc
    )

    elapsed = round(time.time() - t0, 2)
    total_features = int(X_train.shape[1])
    reduction_pct = round((1.0 - len(selected_indices) / total_features) * 100.0, 2)

    results = {
        "config": {
            "n_fireflies": n_fireflies,
            "max_iter": max_iter,
            "alpha": alpha,
            "beta0": beta0,
            "gamma": gamma,
            "lambda_penalty": lambda_penalty,
            "kernel": kernel,
            "C": C,
            "gamma_svc": gamma_svc,
            "cv": cv,
            "init_prob": init_prob,
            "seed": seed,
        },
        "dataset": {
            "name": "UCI Madelon",
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "total_features": total_features,
        },
        "baseline": baseline_metrics,
        "random": random_metrics,
        "firefly_test": firefly_test_metrics,
        "selected_features": selected_indices.tolist(),
        "feature_reduction_pct": reduction_pct,
        "best_fitness": round(opt_out["best_fitness"], 4),
        "best_cv_accuracy": round(opt_out["best_cv_accuracy"], 4),
        "fitness_history": opt_out["fitness_history"],
        "accuracy_history": opt_out["accuracy_history"],
        "feature_history": opt_out["feature_history"],
        "avg_fitness_history": opt_out["avg_fitness_history"],
        "iterations": opt_out["iterations"],
        "pareto_points": opt_out["pareto_points"],
        "elapsed_seconds": elapsed,
    }

    if save_outputs:
        out_dir = Path(__file__).resolve().parent / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "run_results.json", "w") as f:
            json.dump(results, f, indent=2)
        save_plots(results, out_dir)

    return results


def main():
    print("Running Firefly Multi-Objective Feature Selection on UCI Madelon...")
    results = run_full_pipeline()
    print("\n--- Summary ---")
    print(f"Baseline (500 features) Test Acc : {results['baseline']['accuracy']:.4f}")
    print(
        f"Random ({results['random']['n_features']} features) Test Acc   : {results['random']['accuracy']:.4f}"
    )
    print(
        f"Firefly ({results['firefly_test']['n_features']} features, -{results['feature_reduction_pct']}%) Test Acc : "
        f"{results['firefly_test']['accuracy']:.4f}"
    )
    print(f"Elapsed: {results['elapsed_seconds']}s | Saved outputs to ./outputs/")


if __name__ == "__main__":
    main()
