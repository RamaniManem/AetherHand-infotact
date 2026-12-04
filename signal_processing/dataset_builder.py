
import numpy as np

from signal_processing.signal_generator import generate_signal
from signal_processing.feature_extraction import extract_features


def build_dataset(
    samples=1000,
    anomaly_ratio=0.20,
    sample_rate=1000,
    duration=1.0,
    random_state=42,
):
    """
    Build a synthetic RF and acoustic feature dataset.

    Labels:
        0 = Normal
        1 = Anomaly

    Returns:
        X: Feature matrix (samples, 100)
        y: Labels (samples,)
        signal_types: Signal type for each sample
    """

    if samples < 2:
        raise ValueError("Samples must be at least 2")

    if not 0 <= anomaly_ratio <= 1:
        raise ValueError("Anomaly ratio must be between 0 and 1")

    rng = np.random.default_rng(random_state)

    anomaly_count = int(samples * anomaly_ratio)
    labels = np.zeros(samples, dtype=np.int64)
    labels[:anomaly_count] = 1
    rng.shuffle(labels)

    signal_types = np.array(
        ["rf"] * (samples // 2)
        + ["acoustic"] * (samples - samples // 2)
    )
    rng.shuffle(signal_types)

    feature_rows = []

    for index in range(samples):
        signal_type = signal_types[index]
        is_anomaly = bool(labels[index])

        _, signal = generate_signal(
            signal_type=signal_type,
            anomaly=is_anomaly,
            sample_rate=sample_rate,
            duration=duration,
            random_state=int(rng.integers(0, 1_000_000_000)),
        )

        features = extract_features(
            signal,
            sample_rate=sample_rate,
            feature_count=100,
        )

        feature_rows.append(features)

    X = np.asarray(feature_rows, dtype=np.float32)

    return X, labels, signal_types
