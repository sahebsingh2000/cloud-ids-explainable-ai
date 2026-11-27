"""Explainable Cloud Intrusion Detection System (XGBoost + SHAP + LIME)."""

from cloud_ids.explainability import (
    ExplainabilityResult,
    generate_explanations,
    generate_lime_explanations,
    generate_shap_explanations,
)
from cloud_ids.pipeline import (
    PipelineConfig,
    PipelineResult,
    build_xgb_classifier,
    fit_and_evaluate_split,
    resolve_device,
    run_training_pipeline,
)
from cloud_ids.preprocessing import (
    CICFLOWMETER_FEATURES,
    clean_and_coerce_dataframe,
    generate_synthetic_cicflowmeter_data,
    load_csv_dataset,
    prepare_features_and_labels,
)

__all__ = [
    "CICFLOWMETER_FEATURES",
    "ExplainabilityResult",
    "PipelineConfig",
    "PipelineResult",
    "build_xgb_classifier",
    "clean_and_coerce_dataframe",
    "fit_and_evaluate_split",
    "generate_explanations",
    "generate_lime_explanations",
    "generate_shap_explanations",
    "generate_synthetic_cicflowmeter_data",
    "load_csv_dataset",
    "prepare_features_and_labels",
    "resolve_device",
    "run_training_pipeline",
]

__version__ = "0.1.0"
