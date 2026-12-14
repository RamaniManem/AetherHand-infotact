
import numpy as np


def generate_rf_signal(
    duration=1.0,
    sample_rate=200,
    anomaly=False,
    noise_level=0.12,
    random_state=None,
):
    """Generate synthetic RF signals matching the training dataset."""

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Duration and sample rate must be positive")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    rng = np.random.default_rng(random_state)

    time = np.arange(
        0,
        duration,
        1 / sample_rate
    )

    signal = (
        np.sin(2 * np.pi * 8 * time)
        + 0.25 * np.sin(2 * np.pi * 16 * time)
    )

    signal += rng.normal(
        0,
        noise_level,
        len(time)
    )

    # Match training anomaly injection
    if anomaly:
        signal[80:121] += rng.uniform(
            1.5,
            2.5,
            size=min(41, len(signal) - 80)
        )

    return time, signal.astype(np.float32)


def generate_acoustic_signal(
    duration=1.0,
    sample_rate=200,
    anomaly=False,
    noise_level=0.12,
    random_state=None,
):
    """Generate synthetic Acoustic signals matching training data."""

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Duration and sample rate must be positive")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    rng = np.random.default_rng(random_state)

    time = np.arange(
        0,
        duration,
        1 / sample_rate
    )

    signal = (
        np.sin(2 * np.pi * 4 * time)
        + 0.25 * np.sin(2 * np.pi * 8 * time)
    )

    signal += rng.normal(
        0,
        noise_level,
        len(time)
    )

    if anomaly:
        signal[80:121] += rng.uniform(
            1.5,
            2.5,
            size=min(41, len(signal) - 80)
        )

    return time, signal.astype(np.float32)


def generate_signal(signal_type, anomaly=False, **kwargs):
    """Generate RF or Acoustic signals."""

    signal_type = signal_type.strip().lower()

    if signal_type == "rf":
        return generate_rf_signal(
            anomaly=anomaly,
            **kwargs
        )

    if signal_type == "acoustic":
        return generate_acoustic_signal(
            anomaly=anomaly,
            **kwargs
        )

    raise ValueError(
        "Signal type must be 'rf' or 'acoustic'"
    )
