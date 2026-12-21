"""FastAPI server for the Firefly Algorithm Multi-Objective Feature Selection UI."""

import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from firefly_project import (
    FireflyAlgorithm,
    evaluate_model_on_test,
    load_data,
    random_selection_benchmark,
    save_plots,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
OUT_DIR = BASE_DIR / "outputs"
RESULTS_FILE = OUT_DIR / "run_results.json"

app = FastAPI(title="Firefly Feature Selection Studio")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_state_lock = threading.Lock()
_stop_flag = False
_run_state: Dict = {
    "status": "idle",
    "current_iteration": 0,
    "max_iter": 0,
    "iterations": [],
    "pareto_points": [],
    "baseline": None,
    "random": None,
    "results": None,
    "error": None,
}


class RunConfig(BaseModel):
    n_fireflies: int = Field(default=10, ge=3, le=30)
    max_iter: int = Field(default=15, ge=1, le=50)
    alpha: float = Field(default=0.4, ge=0.05, le=1.0)
    beta0: float = Field(default=1.0, ge=0.1, le=2.0)
    gamma: float = Field(default=2.0, ge=0.1, le=10.0)
    lambda_penalty: float = Field(default=0.05, ge=0.0, le=0.5)
    kernel: str = Field(default="rbf", pattern="^(rbf|linear)$")
    C: float = Field(default=10.0, ge=0.1, le=100.0)
    gamma_svc: float = Field(default=0.01, ge=0.0001, le=1.0)
    cv: int = Field(default=3, ge=2, le=5)
    init_prob: float = Field(default=0.3, ge=0.05, le=0.9)
    seed: int = Field(default=42, ge=0, le=99999)


def _background_worker(cfg: RunConfig) -> None:
    global _stop_flag
    t0 = time.time()
    try:
        X_train, y_train, X_test, y_test = load_data()
        baseline_metrics = evaluate_model_on_test(
            X_train, y_train, X_test, y_test, None, kernel=cfg.kernel, C=cfg.C, gamma_svc=cfg.gamma_svc
        )
        random_metrics = random_selection_benchmark(
            X_train,
            y_train,
            X_test,
            y_test,
            target_ratio=cfg.init_prob,
            kernel=cfg.kernel,
            C=cfg.C,
            gamma_svc=cfg.gamma_svc,
            seed=cfg.seed,
        )

        with _state_lock:
            _run_state["baseline"] = baseline_metrics
            _run_state["random"] = random_metrics

        fa = FireflyAlgorithm(
            n_fireflies=cfg.n_fireflies,
            max_iter=cfg.max_iter,
            alpha=cfg.alpha,
            beta0=cfg.beta0,
            gamma=cfg.gamma,
            lambda_penalty=cfg.lambda_penalty,
            kernel=cfg.kernel,
            C=cfg.C,
            gamma_svc=cfg.gamma_svc,
            cv=cfg.cv,
            init_prob=cfg.init_prob,
            seed=cfg.seed,
        )

        def on_progress(iter_data: Dict) -> None:
            with _state_lock:
                _run_state["current_iteration"] = iter_data["iteration"]
                _run_state["iterations"].append(iter_data)

        opt_out = fa.optimize(
            X_train,
            y_train,
            progress_callback=on_progress,
            should_stop=lambda: _stop_flag,
        )
        selected_indices = np.where(opt_out["best_solution"] == 1)[0]
        firefly_test_metrics = evaluate_model_on_test(
            X_train,
            y_train,
            X_test,
            y_test,
            selected_indices,
            kernel=cfg.kernel,
            C=cfg.C,
            gamma_svc=cfg.gamma_svc,
        )

        total_features = int(X_train.shape[1])
        reduction_pct = round((1.0 - len(selected_indices) / total_features) * 100.0, 2)
        results = {
            "config": cfg.model_dump(),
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
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)
        save_plots(results, OUT_DIR)

        with _state_lock:
            _run_state["results"] = results
            _run_state["pareto_points"] = opt_out["pareto_points"]
            _run_state["status"] = "completed"
    except Exception as exc:
        with _state_lock:
            _run_state["status"] = "error"
            _run_state["error"] = str(exc)


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/results")
def get_saved_results():
    with _state_lock:
        if _run_state["results"] is not None:
            return JSONResponse(_run_state["results"])
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            return JSONResponse(json.load(f))
    return JSONResponse({"status": "empty"}, status_code=404)


@app.get("/api/status")
def get_status():
    with _state_lock:
        return JSONResponse(_run_state)


@app.post("/api/run")
def start_run(cfg: RunConfig):
    global _stop_flag
    with _state_lock:
        if _run_state["status"] == "running":
            return JSONResponse({"error": "Optimization is already running"}, status_code=409)
        _stop_flag = False
        _run_state.update(
            {
                "status": "running",
                "current_iteration": 0,
                "max_iter": cfg.max_iter,
                "iterations": [],
                "pareto_points": [],
                "baseline": None,
                "random": None,
                "results": None,
                "error": None,
            }
        )

    thread = threading.Thread(target=_background_worker, args=(cfg,), daemon=True)
    thread.start()
    return JSONResponse({"status": "started", "config": cfg.model_dump()})


@app.post("/api/stop")
def stop_run():
    global _stop_flag
    _stop_flag = True
    return JSONResponse({"status": "stopping"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
