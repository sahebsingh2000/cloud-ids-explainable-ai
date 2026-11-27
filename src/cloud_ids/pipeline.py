"""Leak-free XGBoost IDS training, feature selection, and evaluation pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the leak-free XGBoost IDS pipeline."""

    device: str = "auto"
    top_k: int = 20
    test_size: float = 0.2
    random_state: int = 42
    output_dir: Path = Path("artifacts")
    n_estimators: int = 120
    max_depth: int = 6
    learning_rate: float = 0.1


@dataclass
class PipelineResult:
    """Artifacts, fitted train-only components, and evaluation metrics."""

    train_indices: np.ndarray
    test_indices: np.ndarray
    undersampler: RandomUnderSampler
    scaler: StandardScaler
    selector_model: xgb.XGBClassifier
    final_model: xgb.XGBClassifier
    label_encoder: LabelEncoder
    feature_names_all: list[str]
    selected_indices: np.ndarray
    selected_feature_names: list[str]
    selected_importances: np.ndarray
    X_train_selected: np.ndarray
    y_train_resampled: np.ndarray
    X_test_selected: np.ndarray
    y_test: np.ndarray
    y_pred: np.ndarray
    device_used: str
    metrics: dict[str, Any]
    artifact_paths: dict[str, Path] = field(default_factory=dict)


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve XGBoost device setting (``auto``, ``cpu``, or ``cuda``)."""
    normalized = requested_device.strip().lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError(
            f"Invalid device '{requested_device}'. Expected one of: 'auto', 'cpu', 'cuda'."
        )
    if normalized == "cpu":
        return "cpu"

    if _is_cuda_available():
        return "cuda"

    if normalized == "cuda":
        raise RuntimeError(
            "Requested device 'cuda', but CUDA acceleration is unavailable for XGBoost on this host."
        )
    return "cpu"


def _is_cuda_available() -> bool:
    """Probe whether XGBoost can initialize and fit a tiny tree on CUDA."""
    try:
        probe_x = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
        probe_y = np.array([0, 1, 0, 1], dtype=np.int32)
        probe = xgb.XGBClassifier(
            n_estimators=1,
            max_depth=1,
            tree_method="hist",
            device="cuda",
            objective="binary:logistic",
        )
        probe.fit(probe_x, probe_y)
        return True
    except Exception:
        return False


def build_xgb_classifier(
    num_classes: int,
    device: str,
    random_state: int = 42,
    n_estimators: int = 120,
    max_depth: int = 6,
    learning_rate: float = 0.1,
) -> xgb.XGBClassifier:
    """Build a configured XGBoost classifier for binary or multi-class detection."""
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 classes, got {num_classes}.")

    common_params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "random_state": random_state,
        "tree_method": "hist",
        "device": device,
    }
    if num_classes == 2:
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            **common_params,
        )

    return xgb.XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        num_class=num_classes,
        **common_params,
    )


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("XGBoost IDS Confusion Matrix (Test Split)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _save_feature_importance_plot(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
) -> Path:
    order = np.argsort(importances)[::-1]
    ordered_names = [feature_names[i] for i in order]
    ordered_scores = importances[order]

    fig_height = max(4.5, 0.35 * len(ordered_names) + 1.2)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    ax.barh(range(len(ordered_names)), ordered_scores, color="#1f77b4", align="center")
    ax.set_yticks(range(len(ordered_names)))
    ax.set_yticklabels(ordered_names)
    ax.invert_yaxis()
    ax.set_xlabel("XGBoost Gain Importance")
    ax.set_title(f"Top {len(ordered_names)} Selected Features (Train Split Only)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _class_counts_map(y_values: np.ndarray, class_names: list[str]) -> dict[str, int]:
    unique, counts = np.unique(y_values, return_counts=True)
    return {class_names[int(cls_idx)]: int(cnt) for cls_idx, cnt in zip(unique, counts)}


def fit_and_evaluate_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    label_encoder: LabelEncoder,
    config: PipelineConfig,
) -> PipelineResult:
    """Fit undersampler, scaler, top-K selector, and XGBoost strictly on ``X_train``.

    ``X_test`` is never undersampled, never used to fit ``StandardScaler``, and never
    used to rank feature importances; it is only scaled via ``scaler.transform`` and
    sliced by the train-selected feature indices.
    """
    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_train and X_test must be pandas DataFrames to preserve column names.")

    train_idx_set = set(X_train.index.tolist())
    test_idx_set = set(X_test.index.tolist())
    if not train_idx_set.isdisjoint(test_idx_set):
        overlap = len(train_idx_set & test_idx_set)
        raise ValueError(f"Data leakage detected: {overlap} overlapping indices between train and test.")

    feature_names_all = list(X_train.columns)
    if list(X_test.columns) != feature_names_all:
        raise ValueError("Column mismatch between X_train and X_test.")
    if config.top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {config.top_k}.")

    device_used = resolve_device(config.device)
    class_names = [str(c) for c in label_encoder.classes_]
    num_classes = len(class_names)

    # 1. Fit RandomUnderSampler strictly on the training split (float32 halves memory).
    undersampler = RandomUnderSampler(random_state=config.random_state)
    X_train_arr = X_train.to_numpy(dtype=np.float32, copy=False)
    X_train_res, y_train_res = undersampler.fit_resample(
        X_train_arr,
        y_train.to_numpy(dtype=np.int64, copy=False),
    )
    del X_train_arr

    # 2. Fit StandardScaler strictly on resampled training data; only .transform() X_test.
    scaler = StandardScaler(copy=False)
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test.to_numpy(dtype=np.float32, copy=True))

    # 3. Fit feature-selection XGBoost strictly on training data; map via X.columns.
    selector_model = build_xgb_classifier(
        num_classes=num_classes,
        device=device_used,
        random_state=config.random_state,
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
    )
    selector_model.fit(X_train_scaled, y_train_res)

    all_importances = np.asarray(selector_model.feature_importances_, dtype=np.float64)
    k = min(config.top_k, len(feature_names_all))
    selected_indices = np.argsort(all_importances)[::-1][:k]

    # Critical fix: map indices through X_train.columns (NOT raw df.columns).
    selected_feature_names = list(X_train.columns[selected_indices])
    selected_importances = all_importances[selected_indices]

    X_train_selected = np.ascontiguousarray(X_train_scaled[:, selected_indices], dtype=np.float32)
    X_test_selected = np.ascontiguousarray(X_test_scaled[:, selected_indices], dtype=np.float32)
    del X_train_scaled, X_train_res, X_test_scaled

    # 4. Train final XGBoost model strictly on selected training features.
    final_model = build_xgb_classifier(
        num_classes=num_classes,
        device=device_used,
        random_state=config.random_state,
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
    )
    final_model.fit(X_train_selected, y_train_res)

    # Switch inference device to CPU for NumPy evaluation, SHAP, and LIME batches
    # to avoid host-to-GPU DMatrix fallback warnings on CPU arrays.
    if device_used == "cuda":
        final_model.set_params(device="cpu")
        final_model.get_booster().set_param({"device": "cpu"})

    # 5. Evaluate on untouched, non-undersampled test split.
    y_test_arr = y_test.to_numpy(dtype=np.int64)
    y_pred = final_model.predict(X_test_selected).astype(np.int64)

    accuracy = float(accuracy_score(y_test_arr, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test_arr, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test_arr, y_pred, average="weighted", zero_division=0
    )
    cls_report = classification_report(
        y_test_arr,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test_arr, y_pred, labels=list(range(num_classes)))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cm_path = _save_confusion_matrix_plot(cm, class_names, output_dir / "confusion_matrix.png")
    fi_path = _save_feature_importance_plot(
        selected_feature_names, selected_importances, output_dir / "feature_importances.png"
    )

    metrics: dict[str, Any] = {
        "accuracy": accuracy,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "classes": class_names,
        "selected_features": [
            {"feature": name, "importance": float(score)}
            for name, score in zip(selected_feature_names, selected_importances)
        ],
        "split": {
            "test_size": config.test_size,
            "random_state": config.random_state,
            "train_samples_before_undersampling": int(len(y_train)),
            "train_samples_after_undersampling": int(len(y_train_res)),
            "test_samples": int(len(y_test_arr)),
            "n_features_total": len(feature_names_all),
            "n_features_selected": len(selected_feature_names),
        },
        "class_distribution": {
            "train_before_undersampling": _class_counts_map(y_train.to_numpy(), class_names),
            "train_after_undersampling": _class_counts_map(y_train_res, class_names),
            "test": _class_counts_map(y_test_arr, class_names),
        },
        "device": device_used,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return PipelineResult(
        train_indices=X_train.index.to_numpy(),
        test_indices=X_test.index.to_numpy(),
        undersampler=undersampler,
        scaler=scaler,
        selector_model=selector_model,
        final_model=final_model,
        label_encoder=label_encoder,
        feature_names_all=feature_names_all,
        selected_indices=selected_indices,
        selected_feature_names=selected_feature_names,
        selected_importances=selected_importances,
        X_train_selected=X_train_selected,
        y_train_resampled=np.asarray(y_train_res, dtype=np.int64),
        X_test_selected=X_test_selected,
        y_test=y_test_arr,
        y_pred=y_pred,
        device_used=device_used,
        metrics=metrics,
        artifact_paths={
            "metrics_json": metrics_path,
            "confusion_matrix_png": cm_path,
            "feature_importances_png": fi_path,
        },
    )


def run_training_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    label_encoder: LabelEncoder,
    config: PipelineConfig,
) -> PipelineResult:
    """Split raw cleaned features FIRST, then execute the leak-free training pipeline."""
    if not (0.0 < config.test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {config.test_size}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_state,
    )
    return fit_and_evaluate_split(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=label_encoder,
        config=config,
    )
