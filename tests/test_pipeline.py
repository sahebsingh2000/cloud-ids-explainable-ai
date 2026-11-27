"""PyTest suite verifying leak-free splits, X.columns alignment, and end-to-end XAI outputs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from imblearn.under_sampling import RandomUnderSampler

from cloud_ids.cli import main as cli_main
from cloud_ids.explainability import generate_explanations
from cloud_ids.pipeline import (
    PipelineConfig,
    fit_and_evaluate_split,
    resolve_device,
    run_training_pipeline,
)
from cloud_ids.preprocessing import (
    generate_synthetic_cicflowmeter_data,
    load_csv_dataset,
    prepare_features_and_labels,
)


def test_zero_train_test_index_overlap_and_stratified_split(tmp_path: Path) -> None:
    """Verify train/test split happens first with zero index overlap and intact test balance."""
    df = generate_synthetic_cicflowmeter_data(n_samples=600, random_state=42)
    X, y, encoder = prepare_features_and_labels(df)

    config = PipelineConfig(
        device="cpu",
        top_k=12,
        test_size=0.2,
        random_state=42,
        output_dir=tmp_path,
        n_estimators=40,
    )
    result = run_training_pipeline(X=X, y=y, label_encoder=encoder, config=config)

    train_set = set(result.train_indices.tolist())
    test_set = set(result.test_indices.tolist())

    assert train_set.isdisjoint(test_set)
    assert len(train_set) + len(test_set) == len(X)
    assert len(test_set) == 120

    # Train split is balanced after RandomUnderSampler; test split keeps original imbalance.
    train_res_counts = Counter(result.y_train_resampled.tolist())
    assert len(set(train_res_counts.values())) == 1

    test_counts = Counter(result.y_test.tolist())
    benign_idx = int(np.where(encoder.classes_ == "Benign")[0][0])
    assert test_counts[benign_idx] > min(test_counts.values())


def test_scaler_and_undersampler_fit_strictly_on_train_split(tmp_path: Path) -> None:
    """Verify scaler statistics match train-resampled data only and ignore X_test values."""
    df = generate_synthetic_cicflowmeter_data(n_samples=500, random_state=7)
    X, y, encoder = prepare_features_and_labels(df)

    config_a = PipelineConfig(
        device="cpu",
        top_k=10,
        test_size=0.2,
        random_state=7,
        output_dir=tmp_path / "run_a",
        n_estimators=30,
    )
    result_a = run_training_pipeline(X=X, y=y, label_encoder=encoder, config=config_a)

    # Reconstruct exact train-resampled subset independently and verify scaler parameters.
    X_train_only = X.loc[result_a.train_indices]
    y_train_only = y.loc[result_a.train_indices]
    rus = RandomUnderSampler(random_state=7)
    X_train_res_expected, y_train_res_expected = rus.fit_resample(
        X_train_only.to_numpy(dtype=np.float32),
        y_train_only.to_numpy(dtype=np.int64),
    )

    assert int(result_a.scaler.n_samples_seen_) == len(y_train_res_expected)
    assert np.allclose(
        result_a.scaler.mean_,
        X_train_res_expected.mean(axis=0, dtype=np.float64),
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.allclose(
        result_a.scaler.scale_,
        X_train_res_expected.std(axis=0, ddof=0, dtype=np.float64),
        rtol=1e-5,
        atol=1e-5,
    )

    # Adversarial check: corrupt X_test massively; fitted scaler/selector/model must be identical.
    X_test_orig = X.loc[result_a.test_indices]
    X_test_poisoned = X_test_orig + 100_000.0
    y_test_orig = y.loc[result_a.test_indices]

    config_b = PipelineConfig(
        device="cpu",
        top_k=10,
        test_size=0.2,
        random_state=7,
        output_dir=tmp_path / "run_b",
        n_estimators=30,
    )
    result_b = fit_and_evaluate_split(
        X_train=X_train_only,
        X_test=X_test_poisoned,
        y_train=y_train_only,
        y_test=y_test_orig,
        label_encoder=encoder,
        config=config_b,
    )

    assert np.allclose(result_a.scaler.mean_, result_b.scaler.mean_)
    assert np.allclose(result_a.scaler.scale_, result_b.scaler.scale_)
    assert result_a.selected_feature_names == result_b.selected_feature_names
    assert np.array_equal(result_a.selected_indices, result_b.selected_indices)
    assert np.array_equal(
        result_a.final_model.predict(result_a.X_train_selected),
        result_b.final_model.predict(result_b.X_train_selected),
    )


def test_feature_name_alignment_uses_x_columns_not_df_columns(tmp_path: Path) -> None:
    """Prove Timestamp before predictive features does not shift selected feature names."""
    rng = np.random.default_rng(123)
    n_rows = 300
    labels = np.array(["Benign"] * 100 + ["DoS"] * 100 + ["Bot"] * 100)
    signal = np.concatenate(
        [
            rng.normal(0.0, 0.2, size=100),
            rng.normal(10.0, 0.2, size=100),
            rng.normal(20.0, 0.2, size=100),
        ]
    )

    # Put Timestamp at index 1 so df.columns[2:] shifts relative to X.columns[1:].
    df = pd.DataFrame(
        {
            "Noise Pre Timestamp": rng.normal(0.0, 1.0, size=n_rows),
            "Timestamp": ["02/03/2018 09:00:00"] * n_rows,
            "Noise Post Timestamp": rng.normal(0.0, 1.0, size=n_rows),
            "True Signal Feature": signal,
            "Label": labels,
            "Trailing Noise": rng.normal(0.0, 1.0, size=n_rows),
        }
    )

    X, y, encoder = prepare_features_and_labels(df)
    assert list(X.columns) == [
        "Noise Pre Timestamp",
        "Noise Post Timestamp",
        "True Signal Feature",
        "Trailing Noise",
    ]
    assert "Timestamp" not in X.columns
    assert "Label" not in X.columns

    config = PipelineConfig(
        device="cpu",
        top_k=2,
        test_size=0.2,
        random_state=42,
        output_dir=tmp_path,
        n_estimators=25,
    )
    result = run_training_pipeline(X=X, y=y, label_encoder=encoder, config=config)

    assert result.selected_feature_names[0] == "True Signal Feature"
    assert "Timestamp" not in result.selected_feature_names
    assert "Label" not in result.selected_feature_names

    xai = generate_explanations(
        result=result,
        output_dir=tmp_path,
        shap_max_samples=40,
        lime_num_features=2,
        random_state=42,
    )
    assert list(xai.shap_mean_abs.keys())[0] == "True Signal Feature"
    for html_path in xai.lime_html_paths.values():
        html_text = html_path.read_text(encoding="utf-8")
        assert "True Signal Feature" in html_text
        assert "Timestamp" not in html_text


def test_csv_loader_and_numeric_cleanup_handles_dirty_rows(tmp_path: Path) -> None:
    """Verify CSV loading strips column headers, drops repeated headers, and cleans inf/NaN."""
    csv_path = tmp_path / "dirty_cic.csv"
    csv_content = "\n".join(
        [
            " Dst Port , Timestamp , Flow Duration , Fwd Pkts/s , Label ",
            "80,02/03/2018 09:00:00,1200,50.5,Benign",
            "Dst Port,Timestamp,Flow Duration,Fwd Pkts/s,Label",
            "22,02/03/2018 09:01:00,inf,120.0,BruteForce",
            "443,bad_timestamp,5000,bad_num,Bot",
            "8080,02/03/2018 09:03:00,3200,240.0,Bot",
            "21,02/03/2018 09:04:00,4100,190.0,BruteForce",
        ]
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    raw_df = load_csv_dataset(csv_path)
    X, y, encoder = prepare_features_and_labels(raw_df)

    assert len(X) == 3
    assert len(y) == 3
    assert list(X.columns) == ["Dst Port", "Flow Duration", "Fwd Pkts/s"]
    assert not np.isnan(X.to_numpy()).any()
    assert np.isfinite(X.to_numpy()).all()
    assert set(encoder.classes_) == {"Benign", "Bot", "BruteForce"}


def test_end_to_end_synthetic_cli_produces_metrics_and_xai_artifacts(tmp_path: Path) -> None:
    """Run full CLI --synthetic-demo end-to-end and verify metrics + SHAP + LIME outputs."""
    out_dir = tmp_path / "cli_artifacts"
    exit_code = cli_main(
        [
            "--synthetic-demo",
            "--synthetic-samples",
            "500",
            "--top-k",
            "10",
            "--device",
            "cpu",
            "--shap-max-samples",
            "40",
            "--lime-num-features",
            "6",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    metrics_path = out_dir / "metrics.json"
    cm_path = out_dir / "confusion_matrix.png"
    fi_path = out_dir / "feature_importances.png"
    shap_bar_path = out_dir / "shap_summary_bar.png"

    for required_file in (metrics_path, cm_path, fi_path, shap_bar_path):
        assert required_file.is_file()
        assert required_file.stat().st_size > 0

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.85
    assert metrics["split"]["test_samples"] == 100
    assert metrics["split"]["n_features_selected"] == 10
    assert metrics["device"] == "cpu"

    selected_names = [item["feature"] for item in metrics["selected_features"]]
    assert len(selected_names) == 10
    assert "Timestamp" not in selected_names
    assert "Label" not in selected_names

    for cls_slug in ("benign", "bot", "bruteforce", "dos"):
        shap_cls_png = out_dir / f"shap_summary_{cls_slug}.png"
        assert shap_cls_png.is_file() and shap_cls_png.stat().st_size > 0

        lime_htmls = list(out_dir.glob(f"lime_{cls_slug}_instance_*.html"))
        lime_pngs = list(out_dir.glob(f"lime_{cls_slug}_instance_*.png"))
        assert len(lime_htmls) == 1 and lime_htmls[0].stat().st_size > 0
        assert len(lime_pngs) == 1 and lime_pngs[0].stat().st_size > 0

        html_content = lime_htmls[0].read_text(encoding="utf-8")
        assert any(feat in html_content for feat in selected_names)
        assert "Timestamp" not in html_content


def test_binary_classification_pipeline_and_xai(tmp_path: Path) -> None:
    """Verify binary datasets (e.g., Benign vs Bot/Infiltration) train and explain cleanly."""
    df = generate_synthetic_cicflowmeter_data(n_samples=500, random_state=99)
    df_binary = df[df["Label"].isin(["Benign", "Bot"])].reset_index(drop=True)
    X, y, encoder = prepare_features_and_labels(df_binary)

    config = PipelineConfig(
        device="cpu",
        top_k=8,
        test_size=0.2,
        random_state=42,
        output_dir=tmp_path,
        n_estimators=30,
    )
    result = run_training_pipeline(X=X, y=y, label_encoder=encoder, config=config)

    assert result.y_pred.ndim == 1
    assert result.metrics["accuracy"] >= 0.90
    assert result.metrics["classes"] == ["Benign", "Bot"]

    xai = generate_explanations(
        result=result,
        output_dir=tmp_path,
        shap_max_samples=40,
        lime_num_features=5,
        random_state=42,
    )
    assert xai.shap_bar_plot.is_file()
    assert set(xai.shap_summary_plots.keys()) == {"Benign", "Bot"}
    assert set(xai.lime_html_paths.keys()) == {"Benign", "Bot"}
    assert set(xai.lime_png_paths.keys()) == {"Benign", "Bot"}


def test_resolve_device_validation() -> None:
    """Verify device resolution handles cpu, auto, and invalid strings cleanly."""
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_device("tpu")
