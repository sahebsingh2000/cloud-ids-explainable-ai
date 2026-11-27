"""Data loading, cleaning, encoding, and synthetic CICFlowMeter data generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DEFAULT_DROP_COLUMNS: tuple[str, ...] = ("Label", "Timestamp")

# Subset of authentic CSE-CIC-IDS2018 CICFlowMeter-V3 flow features.
CICFLOWMETER_FEATURES: tuple[str, ...] = (
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Pkt Len Max",
    "Fwd Pkt Len Min",
    "Fwd Pkt Len Mean",
    "Fwd Pkt Len Std",
    "Bwd Pkt Len Max",
    "Bwd Pkt Len Min",
    "Bwd Pkt Len Mean",
    "Bwd Pkt Len Std",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Tot",
    "Fwd IAT Mean",
    "Fwd IAT Max",
    "Bwd IAT Tot",
    "Bwd IAT Mean",
    "Bwd IAT Min",
    "Fwd Header Len",
    "Bwd Header Len",
    "Fwd Pkts/s",
    "Bwd Pkts/s",
    "Pkt Len Min",
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "PSH Flag Cnt",
    "ACK Flag Cnt",
    "ECE Flag Cnt",
    "Down/Up Ratio",
    "Subflow Fwd Byts",
    "Subflow Bwd Byts",
    "Init Fwd Win Byts",
    "Init Bwd Win Byts",
    "Fwd Act Data Pkts",
    "Active Mean",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
)


def load_csv_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load a CSE-CIC-IDS2018 CICFlowMeter CSV file with basic validation.

    Args:
        data_path: Path to a CICFlowMeter CSV dataset.

    Returns:
        Loaded DataFrame with stripped column headers.
    """
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
    if df.empty:
        raise ValueError(f"Dataset CSV is empty: {path}")
    if "Label" not in df.columns:
        raise ValueError(f"Expected 'Label' column in {path}, found: {list(df.columns)}")
    return df


def clean_and_coerce_dataframe(
    df: pd.DataFrame,
    label_col: str = "Label",
    timestamp_col: str = "Timestamp",
    inplace: bool = False,
) -> pd.DataFrame:
    """Clean repeated headers, coerce numeric flow columns to float32, and drop inf/NaN rows.

    Args:
        df: Raw traffic DataFrame containing flow features and ``label_col``.
        label_col: Name of the target label column.
        timestamp_col: Optional timestamp metadata column name.
        inplace: When True, reuse ``df`` directly where possible to minimize peak RAM
            on large (>1M row) CSE-CIC-IDS2018 CSV files.

    Returns:
        Cleaned DataFrame with float32 numeric features and clean string labels.
    """
    cleaned = df if inplace else df.copy()
    cleaned.columns = cleaned.columns.astype(str).str.strip()

    if label_col not in cleaned.columns:
        raise ValueError(f"Missing required label column '{label_col}'.")

    # CSE-CIC-IDS2018 CSVs occasionally embed repeated header rows mid-file.
    labels = cleaned[label_col]
    valid_label_mask = labels.notna()
    labels_str = labels.astype(str).str.strip()
    valid_label_mask &= (labels_str != label_col) & (labels_str != "")
    if not valid_label_mask.all():
        cleaned = cleaned.loc[valid_label_mask].copy()
        cleaned[label_col] = labels_str.loc[valid_label_mask]
    else:
        cleaned[label_col] = labels_str

    feature_cols = [col for col in cleaned.columns if col not in {label_col, timestamp_col}]
    if not feature_cols:
        raise ValueError("No numeric feature columns remain after excluding metadata columns.")

    # Coerce column-by-column to float32 to avoid multi-hundred-MB block copies.
    for col in feature_cols:
        numeric_col = pd.to_numeric(cleaned[col], errors="coerce").to_numpy(dtype=np.float32)
        invalid_mask = ~np.isfinite(numeric_col)
        if invalid_mask.any():
            numeric_col = numeric_col.copy()
            numeric_col[invalid_mask] = np.nan
        cleaned[col] = numeric_col

    cleaned = cleaned.dropna(subset=feature_cols)
    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid rows remain after numeric coercion and inf/NaN cleanup.")
    return cleaned


def prepare_features_and_labels(
    df: pd.DataFrame,
    label_col: str = "Label",
    drop_cols: Sequence[str] = DEFAULT_DROP_COLUMNS,
    inplace: bool = False,
) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """Clean data, drop metadata columns into ``X``, and encode target labels.

    Feature names must subsequently be indexed via ``X.columns[indices]`` (never
    ``df.columns[indices]``) because dropping ``Timestamp`` shifts column positions.
    """
    cleaned = clean_and_coerce_dataframe(df, label_col=label_col, inplace=inplace)

    cols_to_drop = [col for col in drop_cols if col in cleaned.columns]
    if label_col not in cols_to_drop:
        cols_to_drop.append(label_col)

    label_encoder = LabelEncoder()
    encoded_y = label_encoder.fit_transform(cleaned[label_col].astype(str))
    if len(label_encoder.classes_) < 2:
        raise ValueError(
            f"At least 2 distinct label classes are required, found: {list(label_encoder.classes_)}"
        )

    X = cleaned.drop(columns=cols_to_drop)
    if X.shape[1] == 0:
        raise ValueError("Feature matrix X has zero columns after dropping metadata.")

    y = pd.Series(encoded_y, index=X.index, name=label_col)
    return X, y, label_encoder


def generate_synthetic_cicflowmeter_data(
    n_samples: int = 2400,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate an imbalanced multi-class synthetic CICFlowMeter-style dataset.

    Classes mirror key CSE-CIC-IDS2018 profiles: ``Benign``, ``BruteForce``,
    ``DoS``, and ``Bot``. Includes ``Timestamp`` at column index 2 (matching
    CSE-CIC-IDS2018 CSV ordering) so column-alignment invariants are exercised.
    """
    if n_samples < 40:
        raise ValueError("n_samples must be at least 40 to support stratified splitting.")

    rng = np.random.default_rng(random_state)

    # Imbalanced class counts: Benign majority + 3 attack categories.
    n_bruteforce = max(10, int(round(n_samples * 0.12)))
    n_dos = max(10, int(round(n_samples * 0.13)))
    n_bot = max(10, int(round(n_samples * 0.11)))
    n_benign = n_samples - (n_bruteforce + n_dos + n_bot)
    if n_benign < 10:
        raise ValueError("n_samples is too small to allocate balanced minimum class counts.")

    class_counts = {
        "Benign": n_benign,
        "BruteForce": n_bruteforce,
        "DoS": n_dos,
        "Bot": n_bot,
    }

    frames: list[pd.DataFrame] = []
    for label, count in class_counts.items():
        data: dict[str, np.ndarray] = {}
        for feat in CICFLOWMETER_FEATURES:
            # Default baseline background distribution for secondary features.
            data[feat] = np.abs(rng.normal(loc=25.0, scale=8.0, size=count))

        if label == "Benign":
            data["Dst Port"] = rng.choice([80, 443, 53], size=count, p=[0.45, 0.45, 0.10]).astype(float)
            data["Protocol"] = rng.choice([6, 17], size=count, p=[0.85, 0.15]).astype(float)
            data["Flow Duration"] = rng.uniform(50_000, 400_000, size=count)
            data["Fwd Pkts/s"] = rng.normal(loc=45.0, scale=15.0, size=count).clip(min=1.0)
            data["Flow Pkts/s"] = data["Fwd Pkts/s"] * rng.uniform(1.5, 2.2, size=count)
            data["Fwd Act Data Pkts"] = rng.integers(2, 9, size=count).astype(float)
            data["Init Fwd Win Byts"] = rng.choice([8192, 16384, 65535], size=count).astype(float)
            data["SYN Flag Cnt"] = rng.binomial(1, 0.35, size=count).astype(float)
            data["PSH Flag Cnt"] = rng.binomial(2, 0.30, size=count).astype(float)
            data["ACK Flag Cnt"] = rng.integers(1, 6, size=count).astype(float)
            data["Bwd IAT Tot"] = rng.uniform(10_000, 120_000, size=count)
            data["Bwd Pkt Len Mean"] = rng.normal(loc=180.0, scale=45.0, size=count).clip(min=20.0)
            data["Bwd Pkt Len Min"] = rng.normal(loc=52.0, scale=10.0, size=count).clip(min=0.0)
            data["Flow IAT Max"] = rng.uniform(5_000, 80_000, size=count)
            data["Flow IAT Std"] = rng.uniform(1_000, 20_000, size=count)
            data["TotLen Bwd Pkts"] = data["Bwd Pkt Len Mean"] * rng.integers(2, 8, size=count)
        elif label == "BruteForce":
            data["Dst Port"] = rng.choice([21, 22], size=count, p=[0.5, 0.5]).astype(float)
            data["Protocol"] = np.full(count, 6.0)
            data["Flow Duration"] = rng.uniform(80_000, 250_000, size=count)
            data["Fwd Pkts/s"] = rng.normal(loc=110.0, scale=20.0, size=count).clip(min=5.0)
            data["Flow Pkts/s"] = data["Fwd Pkts/s"] * rng.uniform(1.6, 2.0, size=count)
            data["Fwd Act Data Pkts"] = rng.integers(18, 42, size=count).astype(float)
            data["Init Fwd Win Byts"] = rng.normal(loc=29200.0, scale=450.0, size=count).clip(min=1024.0)
            data["SYN Flag Cnt"] = rng.binomial(1, 0.85, size=count).astype(float)
            data["PSH Flag Cnt"] = rng.integers(6, 16, size=count).astype(float)
            data["ACK Flag Cnt"] = rng.integers(8, 20, size=count).astype(float)
            data["Bwd IAT Tot"] = rng.uniform(25_000, 90_000, size=count)
            data["Bwd Pkt Len Mean"] = rng.normal(loc=95.0, scale=20.0, size=count).clip(min=20.0)
            data["Bwd Pkt Len Min"] = rng.normal(loc=32.0, scale=8.0, size=count).clip(min=0.0)
            data["Flow IAT Max"] = rng.uniform(10_000, 45_000, size=count)
            data["Flow IAT Std"] = rng.uniform(2_000, 12_000, size=count)
            data["TotLen Bwd Pkts"] = data["Bwd Pkt Len Mean"] * rng.integers(6, 14, size=count)
        elif label == "DoS":
            data["Dst Port"] = np.full(count, 80.0)
            data["Protocol"] = np.full(count, 6.0)
            data["Flow Duration"] = rng.uniform(900_000, 5_000_000, size=count)
            data["Fwd Pkts/s"] = rng.normal(loc=1800.0, scale=350.0, size=count).clip(min=200.0)
            data["Flow Pkts/s"] = data["Fwd Pkts/s"] * rng.uniform(1.2, 1.8, size=count)
            data["Fwd Act Data Pkts"] = rng.integers(8, 22, size=count).astype(float)
            data["Init Fwd Win Byts"] = rng.choice([256, 512, 1024], size=count).astype(float)
            data["SYN Flag Cnt"] = rng.integers(1, 5, size=count).astype(float)
            data["PSH Flag Cnt"] = rng.integers(1, 4, size=count).astype(float)
            data["ACK Flag Cnt"] = rng.integers(2, 10, size=count).astype(float)
            data["Bwd IAT Tot"] = rng.uniform(400_000, 2_500_000, size=count)
            data["Bwd Pkt Len Mean"] = rng.normal(loc=680.0, scale=110.0, size=count).clip(min=60.0)
            data["Bwd Pkt Len Min"] = rng.normal(loc=120.0, scale=25.0, size=count).clip(min=0.0)
            data["Flow IAT Max"] = rng.uniform(200_000, 1_200_000, size=count)
            data["Flow IAT Std"] = rng.uniform(45_000, 250_000, size=count)
            data["TotLen Bwd Pkts"] = data["Bwd Pkt Len Mean"] * rng.integers(10, 35, size=count)
        else:  # Bot
            data["Dst Port"] = rng.choice([8080, 4444, 6667], size=count, p=[0.6, 0.25, 0.15]).astype(float)
            data["Protocol"] = np.full(count, 6.0)
            data["Flow Duration"] = rng.uniform(120_000, 650_000, size=count)
            data["Fwd Pkts/s"] = rng.normal(loc=240.0, scale=45.0, size=count).clip(min=20.0)
            data["Flow Pkts/s"] = data["Fwd Pkts/s"] * rng.uniform(1.4, 2.0, size=count)
            data["Fwd Act Data Pkts"] = rng.integers(3, 10, size=count).astype(float)
            data["Init Fwd Win Byts"] = rng.normal(loc=8192.0, scale=120.0, size=count).clip(min=256.0)
            data["SYN Flag Cnt"] = rng.integers(4, 10, size=count).astype(float)
            data["PSH Flag Cnt"] = rng.integers(2, 6, size=count).astype(float)
            data["ACK Flag Cnt"] = rng.integers(3, 9, size=count).astype(float)
            data["Bwd IAT Tot"] = rng.uniform(50_000, 190_000, size=count)
            data["Bwd Pkt Len Mean"] = rng.normal(loc=140.0, scale=30.0, size=count).clip(min=20.0)
            data["Bwd Pkt Len Min"] = rng.normal(loc=12.0, scale=4.0, size=count).clip(min=0.0)
            data["Flow IAT Max"] = rng.uniform(18_000, 75_000, size=count)
            data["Flow IAT Std"] = rng.uniform(6_000, 25_000, size=count)
            data["TotLen Bwd Pkts"] = data["Bwd Pkt Len Mean"] * rng.integers(3, 9, size=count)

        chunk = pd.DataFrame(data)
        chunk["Label"] = label
        frames.append(chunk)

    combined = pd.concat(frames, ignore_index=True)

    # Add realistic Timestamp column at index 2 (after Dst Port & Protocol) like CSE-CIC-IDS2018.
    base_ts = pd.Timestamp("2018-03-02 09:00:00")
    offsets = pd.to_timedelta(rng.integers(0, 28_800, size=len(combined)), unit="s")
    timestamps = (base_ts + offsets).strftime("%d/%m/%Y %H:%M:%S")
    combined.insert(2, "Timestamp", timestamps)

    # Shuffle deterministically.
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return combined
