"""SHAP and LIME explainability generation with verified feature names."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import shap

from cloud_ids.pipeline import PipelineResult


@dataclass
class ExplainabilityResult:
    """Generated SHAP and LIME visualization artifacts and feature attributions."""

    shap_bar_plot: Path
    shap_summary_plots: dict[str, Path] = field(default_factory=dict)
    shap_mean_abs: dict[str, float] = field(default_factory=dict)
    lime_html_paths: dict[str, Path] = field(default_factory=dict)
    lime_png_paths: dict[str, Path] = field(default_factory=dict)
    lime_top_features: dict[str, list[tuple[str, float]]] = field(default_factory=dict)


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "class"


def _normalize_shap_values(raw_shap: Any, n_classes: int) -> np.ndarray:
    """Normalize SHAP values across SHAP versions to shape ``(n_samples, n_features, n_classes)``."""
    if isinstance(raw_shap, list):
        return np.stack([np.asarray(arr, dtype=np.float64) for arr in raw_shap], axis=-1)

    arr = np.asarray(raw_shap, dtype=np.float64)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2 and n_classes == 2:
        return np.stack([-arr, arr], axis=-1)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    raise ValueError(f"Unsupported SHAP output array shape: {arr.shape}")


def generate_shap_explanations(
    model: Any,
    X_eval: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
    output_dir: str | Path,
    max_samples: int = 200,
    random_state: int = 42,
) -> tuple[Path, dict[str, Path], dict[str, float]]:
    """Compute SHAP TreeExplainer values and export global bar + per-class summary plots."""
    if X_eval.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X_eval has {X_eval.shape[1]} columns, "
            f"but feature_names has {len(feature_names)}."
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if len(X_eval) > max_samples:
        rng = np.random.default_rng(random_state)
        sample_idx = np.sort(rng.choice(len(X_eval), size=max_samples, replace=False))
        X_sample = X_eval[sample_idx]
    else:
        X_sample = X_eval

    explainer = shap.TreeExplainer(model, model_output="raw")
    raw_shap = explainer.shap_values(X_sample)
    shap_3d = _normalize_shap_values(raw_shap, n_classes=len(class_names))

    if shap_3d.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP feature axis ({shap_3d.shape[1]}) does not match feature_names ({len(feature_names)})."
        )

    # Mean |SHAP| aggregated across samples and classes.
    mean_abs_scores = np.mean(np.abs(shap_3d), axis=(0, 2))
    order = np.argsort(mean_abs_scores)[::-1]
    shap_mean_abs = {feature_names[i]: float(mean_abs_scores[i]) for i in order}

    # Global multi-class bar plot.
    plt.figure(figsize=(10, max(5.0, 0.35 * len(feature_names))))
    shap.summary_plot(
        [shap_3d[:, :, i] for i in range(shap_3d.shape[2])],
        X_sample,
        feature_names=feature_names,
        class_names=class_names,
        plot_type="bar",
        show=False,
    )
    bar_path = out_path / "shap_summary_bar.png"
    plt.title("Global SHAP Feature Importance (All Classes)")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    # Per-class SHAP beeswarm summary plots.
    per_class_paths: dict[str, Path] = {}
    for cls_idx in range(shap_3d.shape[2]):
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f"class_{cls_idx}"
        plt.figure(figsize=(10, max(5.0, 0.35 * len(feature_names))))
        shap.summary_plot(
            shap_3d[:, :, cls_idx],
            X_sample,
            feature_names=feature_names,
            show=False,
        )
        plt.title(f"SHAP Summary Plot — {cls_name}")
        plt.tight_layout()
        cls_path = out_path / f"shap_summary_{_slugify(cls_name)}.png"
        plt.savefig(cls_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        per_class_paths[cls_name] = cls_path

    return bar_path, per_class_paths, shap_mean_abs


def generate_lime_explanations(
    model: Any,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
    output_dir: str | Path,
    num_features: int = 10,
    random_state: int = 42,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, list[tuple[str, float]]]]:
    """Generate per-class LIME TabularExplainer HTML and PNG outputs using verified feature names."""
    if X_train.shape[1] != len(feature_names) or X_test.shape[1] != len(feature_names):
        raise ValueError("Feature count mismatch between feature matrices and feature_names.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    explainer_lime = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=random_state,
    )

    html_paths: dict[str, Path] = {}
    png_paths: dict[str, Path] = {}
    top_features_map: dict[str, list[tuple[str, float]]] = {}

    effective_num_features = min(num_features, len(feature_names))

    for cls_idx, cls_name in enumerate(class_names):
        matching = np.where(y_test == cls_idx)[0]
        if len(matching) == 0:
            continue

        instance_idx = int(matching[0])
        exp = explainer_lime.explain_instance(
            data_row=X_test[instance_idx],
            predict_fn=model.predict_proba,
            num_features=effective_num_features,
            labels=(cls_idx,),
        )

        slug = _slugify(cls_name)
        html_path = out_path / f"lime_{slug}_instance_{instance_idx}.html"
        png_path = out_path / f"lime_{slug}_instance_{instance_idx}.png"

        exp.save_to_file(str(html_path))

        fig = exp.as_pyplot_figure(label=cls_idx)
        fig.suptitle(f"LIME Explanation — {cls_name} (Test Instance {instance_idx})")
        fig.tight_layout()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        html_paths[cls_name] = html_path
        png_paths[cls_name] = png_path
        top_features_map[cls_name] = [
            (str(desc), float(weight)) for desc, weight in exp.as_list(label=cls_idx)
        ]

    return html_paths, png_paths, top_features_map


def generate_explanations(
    result: PipelineResult,
    output_dir: str | Path,
    shap_max_samples: int = 200,
    lime_num_features: int = 10,
    random_state: int = 42,
) -> ExplainabilityResult:
    """Generate both SHAP and LIME explanations from a completed ``PipelineResult``."""
    class_names = [str(c) for c in result.label_encoder.classes_]
    feature_names = list(result.selected_feature_names)

    shap_bar, shap_per_class, shap_mean_abs = generate_shap_explanations(
        model=result.final_model,
        X_eval=result.X_test_selected,
        feature_names=feature_names,
        class_names=class_names,
        output_dir=output_dir,
        max_samples=shap_max_samples,
        random_state=random_state,
    )

    lime_html, lime_png, lime_features = generate_lime_explanations(
        model=result.final_model,
        X_train=result.X_train_selected,
        X_test=result.X_test_selected,
        y_test=result.y_test,
        feature_names=feature_names,
        class_names=class_names,
        output_dir=output_dir,
        num_features=lime_num_features,
        random_state=random_state,
    )

    return ExplainabilityResult(
        shap_bar_plot=shap_bar,
        shap_summary_plots=shap_per_class,
        shap_mean_abs=shap_mean_abs,
        lime_html_paths=lime_html,
        lime_png_paths=lime_png,
        lime_top_features=lime_features,
    )
