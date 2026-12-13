
import numpy as np
from scipy.signal import spectrogram as scipy_spectrogram


def generate_spectrogram(signal, sample_rate=1000):
    """Generate a spectrogram from a one-dimensional signal."""

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    frequencies, times, power = scipy_spectrogram(
        signal,
        fs=sample_rate,
        nperseg=min(256, len(signal)),
        noverlap=None,
        scaling="density",
        mode="psd"
    )

    return frequencies, times, power
