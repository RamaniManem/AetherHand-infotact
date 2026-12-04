
import numpy as np
from scipy.signal import butter, sosfiltfilt


def apply_lowpass_filter(signal, cutoff=200, sample_rate=1000, order=4):
    """Remove frequencies above the selected cutoff."""

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    nyquist = sample_rate / 2

    if sample_rate <= 0 or not 0 < cutoff < nyquist:
        raise ValueError("Cutoff must be between 0 and Nyquist frequency")

    if order < 1:
        raise ValueError("Filter order must be positive")

    sos = butter(
        order,
        cutoff,
        btype="lowpass",
        fs=sample_rate,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered.astype(np.float32)


def apply_highpass_filter(signal, cutoff=10, sample_rate=1000, order=4):
    """Remove frequencies below the selected cutoff."""

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    nyquist = sample_rate / 2

    if sample_rate <= 0 or not 0 < cutoff < nyquist:
        raise ValueError("Cutoff must be between 0 and Nyquist frequency")

    if order < 1:
        raise ValueError("Filter order must be positive")

    sos = butter(
        order,
        cutoff,
        btype="highpass",
        fs=sample_rate,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered.astype(np.float32)


def apply_bandpass_filter(
    signal,
    low_cutoff=10,
    high_cutoff=200,
    sample_rate=1000,
    order=4,
):
    """Keep frequencies within the selected range."""

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    nyquist = sample_rate / 2

    if not 0 < low_cutoff < high_cutoff < nyquist:
        raise ValueError("Cutoffs must satisfy 0 < low < high < Nyquist")

    sos = butter(
        order,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal)

    return filtered.astype(np.float32)
