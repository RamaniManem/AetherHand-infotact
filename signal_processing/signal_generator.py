
import numpy as np


def generate_rf_signal(
    duration=1.0,
    sample_rate=1000,
    anomaly=False,
    noise_level=0.08,
    random_state=None,
):
    """Generate a synthetic RF waveform."""

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Duration and sample rate must be positive")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    rng = np.random.default_rng(random_state)
    time = np.arange(0, duration, 1 / sample_rate)

    signal = (
        np.sin(2 * np.pi * 50 * time)
        + 0.4 * np.sin(2 * np.pi * 120 * time)
    )

    if anomaly:
        signal += 0.8 * np.sin(2 * np.pi * 250 * time)

    signal += rng.normal(0, noise_level, len(time))

    return time, signal.astype(np.float32)


def generate_acoustic_signal(
    duration=1.0,
    sample_rate=1000,
    anomaly=False,
    noise_level=0.08,
    random_state=None,
):
    """Generate a synthetic acoustic waveform."""

    if duration <= 0 or sample_rate <= 0:
        raise ValueError("Duration and sample rate must be positive")

    if noise_level < 0:
        raise ValueError("Noise level cannot be negative")

    rng = np.random.default_rng(random_state)
    time = np.arange(0, duration, 1 / sample_rate)

    signal = (
        np.sin(2 * np.pi * 8 * time)
        + 0.3 * np.sin(2 * np.pi * 20 * time)
    )

    if anomaly:
        signal += 0.7 * np.sin(2 * np.pi * 100 * time)

    signal += rng.normal(0, noise_level, len(time))

    return time, signal.astype(np.float32)


def generate_signal(signal_type, anomaly=False, **kwargs):
    """Generate an RF or acoustic signal."""

    if signal_type.lower() == "rf":
        return generate_rf_signal(anomaly=anomaly, **kwargs)

    if signal_type.lower() == "acoustic":
        return generate_acoustic_signal(anomaly=anomaly, **kwargs)

    raise ValueError("Signal type must be 'rf' or 'acoustic'")
