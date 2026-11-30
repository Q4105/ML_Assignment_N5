"""PyTorch MLP pipeline for tabular HMDA classification and comparison with ML baselines."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from modules.modeling import compute_binary_metrics
from modules.pipeline import build_preprocessor


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible PyTorch training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve compute device, preferring CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TabularMLP(nn.Module):
    """Feed-forward neural network for preprocessed tabular features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int] = (256, 128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def prepare_mlp_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Split train into train/val and fit the preprocessor on train_sub only."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=val_size,
        stratify=y_train,
        random_state=random_state,
    )
    pre = build_preprocessor(pre_cfg)
    X_tr_arr = np.asarray(pre.fit_transform(X_tr), dtype=np.float32)
    X_val_arr = np.asarray(pre.transform(X_val), dtype=np.float32)
    X_test_arr = np.asarray(pre.transform(X_test), dtype=np.float32)

    y_tr_arr = np.asarray(y_tr, dtype=np.float32)
    y_val_arr = np.asarray(y_val, dtype=np.float32)
    y_test_arr = np.asarray(y_test, dtype=np.int64)
    return X_tr_arr, y_tr_arr, X_val_arr, y_val_arr, X_test_arr, y_test_arr, pre


@torch.no_grad()
def predict_proba_mlp(
    model: nn.Module,
    X_arr: np.ndarray,
    *,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Compute positive-class probabilities for a numpy feature matrix."""
    dev = get_device(device)
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(np.asarray(X_arr, dtype=np.float32))), batch_size=batch_size)
    probs: list[np.ndarray] = []
    for (xb,) in loader:
        logits = model(xb.to(dev))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs).astype(np.float64)


def evaluate_mlp(
    model: nn.Module,
    X_arr: np.ndarray,
    y_true: np.ndarray | pd.Series,
    *,
    threshold: float = 0.5,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a trained MLP with the same binary metrics used for traditional models."""
    y_score = predict_proba_mlp(model, X_arr, batch_size=batch_size, device=device)
    y_pred = (y_score >= threshold).astype(np.int64)
    return compute_binary_metrics(y_true, y_pred, y_score)


def _eval_loss_and_metrics(
    model: nn.Module,
    criterion: nn.Module,
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Compute validation loss and binary metrics in a single pass."""
    model.eval()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.asarray(X_arr, dtype=np.float32)),
            torch.from_numpy(np.asarray(y_arr, dtype=np.float32)),
        ),
        batch_size=batch_size,
    )
    total_loss = 0.0
    total_n = 0
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)
            scores.append(torch.sigmoid(logits).cpu().numpy())

    y_score = np.concatenate(scores).astype(np.float64)
    y_true_int = np.asarray(y_arr, dtype=np.int64)
    y_pred = (y_score >= 0.5).astype(np.int64)
    metrics = compute_binary_metrics(y_true_int, y_pred, y_score)
    return total_loss / max(total_n, 1), metrics


def train_mlp_arrays(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    hidden_dims: tuple[int, ...] = (256, 128, 64),
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    epochs: int = 40,
    patience: int = 8,
    use_pos_weight: bool = True,
    threshold: float = 0.5,
    random_state: int = 42,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train a TabularMLP with AdamW, class weighting, LR scheduling, and early stopping."""
    set_seed(random_state)
    dev = get_device(device)

    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = TabularMLP(X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(dev)
    if use_pos_weight:
        pos_count = float((y_tr == 1).sum())
        neg_count = float((y_tr == 0).sum())
        pos_weight_val = neg_count / max(pos_count, 1.0)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=dev)
        )
    else:
        pos_weight_val = 1.0
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_ap = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
            seen += len(xb)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_metrics = _eval_loss_and_metrics(
            model, criterion, X_val, y_val, batch_size=1024, device=dev
        )
        val_ap = val_metrics["average_precision"]
        val_roc = val_metrics["roc_auc"]
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_ap)

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_roc_auc": val_roc,
            "val_average_precision": val_ap,
            "lr": current_lr,
        })

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or no_improve == 0):
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_PR-AUC={val_ap:.4f} | val_ROC-AUC={val_roc:.4f}"
            )

        if no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, val_PR-AUC={best_val_ap:.4f})")
            break

    model.load_state_dict(best_state)
    test_metrics = evaluate_mlp(model, X_test, y_test, threshold=threshold, device=dev)

    return {
        "model_name": "mlp",
        "device": str(dev),
        "config": {
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "epochs": epochs,
            "patience": patience,
            "pos_weight": round(pos_weight_val, 3),
        },
        "best_epoch": best_epoch,
        "best_val_average_precision": float(best_val_ap),
        "history": pd.DataFrame(history_rows),
        "test_metrics": test_metrics,
        "model": model,
    }


def train_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    pre_cfg: dict[str, Any] | None = None,
    val_size: float = 0.15,
    random_state: int = 42,
    **kwargs: Any,
) -> dict[str, Any]:
    """Preprocess train/test DataFrames without leakage and train a TabularMLP."""
    X_tr, y_tr, X_val, y_val, X_test_arr, y_test_arr, pre = prepare_mlp_data(
        X_train,
        y_train,
        X_test,
        y_test,
        pre_cfg=pre_cfg,
        val_size=val_size,
        random_state=random_state,
    )
    result = train_mlp_arrays(
        X_tr,
        y_tr,
        X_val,
        y_val,
        X_test_arr,
        y_test_arr,
        random_state=random_state,
        **kwargs,
    )
    result["preprocessor"] = pre
    return result


def compare_with_traditional(
    mlp_results: dict[str, dict[str, Any]] | dict[str, Any],
    traditional_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Summarize MLP evaluation metrics and optionally combine with a traditional ML table."""
    if "test_metrics" in mlp_results:
        dl_dict = {mlp_results.get("model_name", "mlp"): mlp_results}
    else:
        dl_dict = mlp_results

    dl_rows = []
    for name, res in dl_dict.items():
        m = res["test_metrics"]
        dl_rows.append({
            "model": name,
            "pipeline": "Deep Learning",
            "val_or_cv_average_precision": res["best_val_average_precision"],
            "test_accuracy": m["accuracy"],
            "test_precision": m["precision"],
            "test_recall": m["recall"],
            "test_f1": m["f1"],
            "test_roc_auc": m["roc_auc"],
            "test_average_precision": m["average_precision"],
            "test_brier": m["brier"],
        })
    dl_df = pd.DataFrame(dl_rows)

    if traditional_summary is not None and not traditional_summary.empty:
        trad_df = traditional_summary.copy()
        if "best_cv_average_precision" in trad_df.columns:
            trad_df = trad_df.rename(
                columns={"best_cv_average_precision": "val_or_cv_average_precision"}
            )
        if "pipeline" not in trad_df.columns:
            trad_df.insert(1, "pipeline", "Traditional ML")
        if "val_or_cv_average_precision" not in trad_df.columns:
            dl_df = dl_df.drop(columns=["val_or_cv_average_precision"])
        combined = pd.concat([trad_df, dl_df], ignore_index=True)
    else:
        combined = dl_df

    return combined.sort_values("test_average_precision", ascending=False).reset_index(drop=True)
