
import numpy as np


def perform_fft(signal, sample_rate=1000):
    """Calculate the single-sided frequency spectrum of a signal."""

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    sample_count = len(signal)

    # Remove DC offset
    centered_signal = signal - np.mean(signal)

    # Apply FFT
    fft_values = np.fft.rfft(centered_signal)

    # Calculate amplitude spectrum
    amplitude = np.abs(fft_values) / sample_count
    amplitude[1:-1] *= 2

    # Calculate frequency values
    frequencies = np.fft.rfftfreq(
        sample_count,
        d=1 / sample_rate
    )

    return frequencies, amplitude


def find_dominant_frequency(signal, sample_rate=1000):
    """Find the frequency with the highest amplitude."""

    frequencies, amplitude = perform_fft(signal, sample_rate)

    peak_index = np.argmax(amplitude)

    return float(frequencies[peak_index]), float(amplitude[peak_index])
