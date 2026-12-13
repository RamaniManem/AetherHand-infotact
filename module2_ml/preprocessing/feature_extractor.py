
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "event_id",
    "signal_type",
    "sample_index",
    "signal_value",
    "label",
}


def extract_event_features(
    csv_path,
    sample_rate=200,
    expected_samples=200,
):
    """
    Convert Module 1 waveform events into FFT feature vectors.

    Each event:
        200 waveform samples
        -> 101 real FFT values
        -> remove DC component
        -> 100 frequency features

    Returns:
        features: NumPy array [events, 100]
        metadata: DataFrame containing event information
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    if sample_rate <= 0 or expected_samples < 2:
        raise ValueError("Invalid signal configuration")

    df = pd.read_csv(csv_path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Dataset is empty")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Dataset contains missing values")

    if not np.isfinite(
        df["signal_value"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Signal contains invalid values")

    feature_vectors = []
    event_metadata = []

    for event_id, event_data in df.groupby(
        "event_id",
        sort=True
    ):

        event_data = event_data.sort_values("sample_index")

        # Validate event length
        if len(event_data) != expected_samples:
            raise ValueError(
                f"{event_id} has {len(event_data)} samples; "
                f"expected {expected_samples}"
            )

        if event_data["sample_index"].duplicated().any():
            raise ValueError(
                f"{event_id} contains duplicate sample indices"
            )

        expected_indices = np.arange(expected_samples)

        actual_indices = event_data[
            "sample_index"
        ].to_numpy()

        if not np.array_equal(
            actual_indices,
            expected_indices
        ):
            raise ValueError(
                f"{event_id} has missing or unordered sample indices"
            )

        # Every event must have one signal type and one label
        if event_data["signal_type"].nunique() != 1:
            raise ValueError(
                f"{event_id} contains multiple signal types"
            )

        if event_data["label"].nunique() != 1:
            raise ValueError(
                f"{event_id} contains inconsistent labels"
            )

        signal_type = event_data[
            "signal_type"
        ].iloc[0]

        label = event_data["label"].iloc[0]

        if signal_type not in ("RF", "Acoustic"):
            raise ValueError(
                f"Unsupported signal type: {signal_type}"
            )

        if label not in ("NORMAL", "ANOMALY"):
            raise ValueError(
                f"Unsupported event label: {label}"
            )

        # Extract waveform
        waveform = event_data[
            "signal_value"
        ].to_numpy(dtype=np.float32)

        # Remove DC offset
        waveform = waveform - np.mean(waveform)

        # Apply Hann window to reduce spectral leakage
        window = np.hanning(expected_samples)

        windowed_signal = waveform * window

        # Calculate one-sided FFT magnitude
        fft_values = np.fft.rfft(windowed_signal)

        magnitude = np.abs(fft_values)

        # Normalize magnitude
        magnitude = (
            2.0 * magnitude / np.sum(window)
        )

        # Remove DC component.
        # 200 samples produce 101 rFFT bins.
        # Removing DC leaves exactly 100 features.
        features = magnitude[1:]

        if len(features) != 100:
            raise ValueError(
                f"Expected 100 FFT features, got {len(features)}"
            )

        feature_vectors.append(features)

        event_metadata.append({
            "event_id": event_id,
            "signal_type": signal_type,
            "label": label,
            "numeric_label": (
                1 if label == "ANOMALY" else 0
            ),
        })

    features = np.asarray(
        feature_vectors,
        dtype=np.float32
    )

    metadata = pd.DataFrame(event_metadata)

    return features, metadata
