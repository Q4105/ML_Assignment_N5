"""Training and evaluation utilities for the HMDA tabular models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from modules.pipeline import build_preprocessor


METRIC_NAMES = (
    "accuracy", "precision", "recall", "f1",
    "roc_auc", "average_precision", "brier",
)


def build_model_pipeline(
    model_name: str,
    pre_cfg: dict[str, Any] | None = None,
    pca_variance: float | None = None,
    model_params: dict[str, Any] | None = None,
) -> Pipeline:
    """Build preprocessing + optional PCA + classifier pipeline."""
    pre_cfg = pre_cfg or {}
    model_params = model_params or {}

    if model_name in ("logistic", "pca_logistic"):
        params = {
            "max_iter": 3000,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": 42,
            **model_params,
        }
        classifier = LogisticRegression(**params)
    elif model_name == "random_forest":
        params = {
            "n_estimators": 300,
            "class_weight": "balanced_subsample",
            "n_jobs": -1,
            "random_state": 42,
            **model_params,
        }
        classifier = RandomForestClassifier(**params)
    elif model_name == "gradient_boosting":
        params = {
            "class_weight": "balanced",
            "learning_rate": 0.08,
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
            "random_state": 42,
            **model_params,
        }
        classifier = HistGradientBoostingClassifier(**params)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    steps: list[tuple[str, Any]] = [("pre", build_preprocessor(pre_cfg))]
    if model_name == "pca_logistic":
        if pca_variance is None:
            pca_variance = 0.95
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
    steps.append(("clf", classifier))
    return Pipeline(steps)


def default_parameter_grid(model_name: str) -> dict[str, list[Any]]:
    """Small, reproducible parameter grids intended for Colab training."""
    if model_name == "logistic":
        return {"clf__C": [0.1, 1.0]}
    if model_name == "pca_logistic":
        return {
            "pca__n_components": [0.90, 0.95],
            "clf__C": [0.1, 1.0],
        }
    if model_name == "random_forest":
        return {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 12],
            "clf__min_samples_leaf": [1, 2],
        }
    if model_name == "gradient_boosting":
        return {
            "clf__learning_rate": [0.05, 0.10],
            "clf__max_iter": [100, 200],
            "clf__l2_regularization": [0.0, 1.0],
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def prepare_training_subset(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int | None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Use a stratified subset for a faster GridSearchCV run."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    X_subset, _, y_subset, _ = train_test_split(
        X,
        y,
        train_size=max_rows,
        stratify=y,
        random_state=random_state,
    )
    return X_subset, y_subset


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute binary classification metrics for the positive class (`denied = 1`)."""
    y_true_arr = np.asarray(y_true)
    return {
        "accuracy": float((y_pred == y_true_arr).mean()),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score)),
        "average_precision": float(average_precision_score(y_true_arr, y_score)),
        "brier": float(brier_score_loss(y_true_arr, y_score)),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred).tolist(),
        "y_pred": y_pred,
        "y_score": y_score,
    }


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate the positive class (`denied = 1`) on the untouched test set."""
    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_score = pipeline.decision_function(X_test)

    return compute_binary_metrics(y_test, y_pred, y_score)


def train_one_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    param_grid: dict[str, list[Any]] | None = None,
    cv_splits: int = 3,
    max_cv_rows: int | None = 20_000,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run GridSearchCV, select the best model, and evaluate it on test data."""
    X_cv, y_cv = prepare_training_subset(X_train, y_train, max_cv_rows)
    pipeline = build_model_pipeline(model_name, pre_cfg=pre_cfg)
    grid = param_grid or default_parameter_grid(model_name)

    search = GridSearchCV(
        pipeline,
        grid,
        scoring={
            "average_precision": "average_precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "recall": "recall",
        },
        refit="average_precision",
        cv=StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42),
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    search.fit(X_cv, y_cv)

    # Refit the chosen configuration on the complete train set.
    best_pipeline = build_model_pipeline(model_name, pre_cfg=pre_cfg)
    best_pipeline.set_params(**search.best_params_)
    best_pipeline.fit(X_train, y_train)

    test_metrics = evaluate_model(best_pipeline, X_test, y_test)
    cv_results = pd.DataFrame(search.cv_results_)

    return {
        "model_name": model_name,
        "best_params": search.best_params_,
        "best_cv_average_precision": float(search.best_score_),
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "pipeline": best_pipeline,
    }


def train_models(
    model_names: Iterable[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    param_grids: dict[str, dict[str, list[Any]]] | None = None,
    cv_splits: int = 3,
    max_cv_rows: int | None = 20_000,
    n_jobs: int = -1,
) -> dict[str, dict[str, Any]]:
    """Train and compare several named models."""
    param_grids = param_grids or {}
    results: dict[str, dict[str, Any]] = {}
    for model_name in model_names:
        results[model_name] = train_one_model(
            model_name,
            X_train,
            y_train,
            X_test,
            y_test,
            pre_cfg=pre_cfg,
            param_grid=param_grids.get(model_name),
            cv_splits=cv_splits,
            max_cv_rows=max_cv_rows,
            n_jobs=n_jobs,
        )
    return results


def result_summary(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Convert test metrics and CV scores into a report table."""
    rows = []
    for model_name, result in results.items():
        metrics = result["test_metrics"]
        row = {
            "model": model_name,
            "best_cv_average_precision": result["best_cv_average_precision"],
            "test_accuracy": metrics["accuracy"],
            "test_precision": metrics["precision"],
            "test_recall": metrics["recall"],
            "test_f1": metrics["f1"],
            "test_roc_auc": metrics["roc_auc"],
            "test_average_precision": metrics["average_precision"],
            "test_brier": metrics["brier"],
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values("test_average_precision", ascending=False)


DEFAULT_BASELINE_CONFIGS: dict[str, dict[str, Any]] = {
    "logistic": {"model_params": {"C": 1.0}},
    "pca_logistic": {"pca_variance": 0.95, "model_params": {"C": 0.1}},
    "random_forest": {"model_params": {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1}},
    "gradient_boosting": {"model_params": {"learning_rate": 0.05, "max_iter": 200, "l2_regularization": 1.0}},
}


def evaluate_traditional_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    configs: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Fit configured traditional models once on train and return test metrics in memory."""
    selected = configs if configs is not None else DEFAULT_BASELINE_CONFIGS
    rows = []
    for model_name, cfg in selected.items():
        pipe = build_model_pipeline(
            model_name,
            pre_cfg=pre_cfg,
            pca_variance=cfg.get("pca_variance"),
            model_params=cfg.get("model_params"),
        )
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test)
        rows.append({
            "model": model_name,
            "test_accuracy": metrics["accuracy"],
            "test_precision": metrics["precision"],
            "test_recall": metrics["recall"],
            "test_f1": metrics["f1"],
            "test_roc_auc": metrics["roc_auc"],
            "test_average_precision": metrics["average_precision"],
            "test_brier": metrics["brier"],
        })
    return pd.DataFrame(rows).sort_values("test_average_precision", ascending=False).reset_index(drop=True)


def _format_pca_suffix(n_components: float | int) -> str:
    if isinstance(n_components, float) and 0 < n_components < 1:
        return f"pca{int(round(n_components * 100))}"
    return f"pca{n_components}"


def save_training_artifacts(
    results: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    pca_variances: Iterable[float | int] | None = None,
    features_dir: str | Path = "features",
) -> dict[str, str]:
    """Save extracted .npy feature matrices and labels into features/."""
    features_path = Path(features_dir)
    features_path.mkdir(parents=True, exist_ok=True)

    pre = build_preprocessor(pre_cfg)
    X_train_transformed = pre.fit_transform(X_train)
    X_test_transformed = pre.transform(X_test)
    feature_names = pre.get_feature_names_out()

    saved: dict[str, str] = {}
    np.save(features_path / "X_train.npy", X_train_transformed)
    np.save(features_path / "X_test.npy", X_test_transformed)
    np.save(features_path / "y_train.npy", y_train.to_numpy())
    np.save(features_path / "y_test.npy", y_test.to_numpy())
    np.save(features_path / "feature_names.npy", feature_names)
    saved["X_train"] = str(features_path / "X_train.npy")
    saved["X_test"] = str(features_path / "X_test.npy")
    saved["y_train"] = str(features_path / "y_train.npy")
    saved["y_test"] = str(features_path / "y_test.npy")
    saved["feature_names"] = str(features_path / "feature_names.npy")

    if pca_variances is None and "pca_logistic" in results:
        pca_variances = default_parameter_grid("pca_logistic").get("pca__n_components", ())

    for n_comp in pca_variances or ():
        tag = _format_pca_suffix(n_comp)
        pca = PCA(n_components=n_comp, random_state=42)
        X_train_pca = pca.fit_transform(X_train_transformed)
        X_test_pca = pca.transform(X_test_transformed)
        train_file = features_path / f"X_train_{tag}.npy"
        test_file = features_path / f"X_test_{tag}.npy"
        np.save(train_file, X_train_pca)
        np.save(test_file, X_test_pca)
        saved[f"X_train_{tag}"] = str(train_file)
        saved[f"X_test_{tag}"] = str(test_file)

    return saved