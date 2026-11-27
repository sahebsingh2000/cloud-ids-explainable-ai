"""CLI entry point for the Explainable AI Cloud Intrusion Detection pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from cloud_ids.explainability import generate_explanations
from cloud_ids.pipeline import PipelineConfig, run_training_pipeline
from cloud_ids.preprocessing import (
    generate_synthetic_cicflowmeter_data,
    load_csv_dataset,
    prepare_features_and_labels,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m cloud_ids.cli``."""
    parser = argparse.ArgumentParser(
        prog="cloud-ids",
        description=(
            "Leak-free XGBoost + SHAP + LIME Cloud Intrusion Detection System "
            "for CSE-CIC-IDS2018 flow datasets."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to a CSE-CIC-IDS2018 CICFlowMeter CSV file.",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help=(
            "Generate a realistic synthetic CICFlowMeter multi-class dataset "
            "(Benign, BruteForce, DoS, Bot) and run end-to-end without downloading CSVs."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="XGBoost compute device (default: auto).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top features selected strictly on the training split (default: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where metrics JSON, plots, and XAI artifacts are saved (default: artifacts).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Holdout test fraction for stratified split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for split, undersampling, XGBoost, and XAI (default: 42).",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=2400,
        help="Number of rows to generate in --synthetic-demo mode (default: 2400).",
    )
    parser.add_argument(
        "--shap-max-samples",
        type=int,
        default=200,
        help="Maximum test samples evaluated by SHAP TreeExplainer (default: 200).",
    )
    parser.add_argument(
        "--lime-num-features",
        type=int,
        default=10,
        help="Number of top features displayed in per-class LIME explanations (default: 10).",
    )
    parser.add_argument(
        "--skip-explain",
        action="store_true",
        help="Skip SHAP and LIME generation (runs training & evaluation only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Cloud IDS CLI workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.synthetic_demo and args.data_path is not None:
        parser.error("Specify either --data-path or --synthetic-demo, not both.")
    if not args.synthetic_demo and args.data_path is None:
        parser.error("Provide --data-path <csv_file> or pass --synthetic-demo.")

    if args.synthetic_demo:
        print(
            f"[cloud-ids] Generating synthetic CICFlowMeter dataset "
            f"({args.synthetic_samples} flows)..."
        )
        raw_df = generate_synthetic_cicflowmeter_data(
            n_samples=args.synthetic_samples,
            random_state=args.random_state,
        )
    else:
        print(f"[cloud-ids] Loading dataset from {args.data_path}...")
        raw_df = load_csv_dataset(args.data_path)

    X, y, label_encoder = prepare_features_and_labels(raw_df, inplace=True)
    del raw_df

    config = PipelineConfig(
        device=args.device,
        top_k=args.top_k,
        test_size=args.test_size,
        random_state=args.random_state,
        output_dir=args.output_dir,
    )
    result = run_training_pipeline(X=X, y=y, label_encoder=label_encoder, config=config)

    print(
        f"[cloud-ids] Device: {result.device_used} | "
        f"Train (before/after RUS): {result.metrics['split']['train_samples_before_undersampling']}"
        f"/{result.metrics['split']['train_samples_after_undersampling']} | "
        f"Test: {result.metrics['split']['test_samples']}"
    )
    print(
        f"[cloud-ids] Accuracy: {result.metrics['accuracy']:.4f} | "
        f"Macro F1: {result.metrics['f1_macro']:.4f}"
    )
    print(f"[cloud-ids] Top-{len(result.selected_feature_names)} features: {result.selected_feature_names}")

    if not args.skip_explain:
        print("[cloud-ids] Generating SHAP and LIME explainability artifacts...")
        xai = generate_explanations(
            result=result,
            output_dir=args.output_dir,
            shap_max_samples=args.shap_max_samples,
            lime_num_features=args.lime_num_features,
            random_state=args.random_state,
        )
        print(
            f"[cloud-ids] Saved SHAP bar plot ({xai.shap_bar_plot.name}), "
            f"{len(xai.shap_summary_plots)} SHAP summary plots, and "
            f"{len(xai.lime_html_paths)} LIME HTML/PNG pairs to {args.output_dir}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
