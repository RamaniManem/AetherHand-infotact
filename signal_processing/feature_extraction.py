
import numpy as np


def extract_features(signal, sample_rate=1000, feature_count=100):
    """
    Extract a fixed-length feature vector from a signal.

    Returns:
        NumPy array with shape (feature_count,), dtype float32.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains invalid values")

    if sample_rate <= 0 or feature_count <= 0:
        raise ValueError("Sample rate and feature count must be positive")

    # Remove DC offset
    centered = signal - np.mean(signal)

    # Time-domain features
    rms = np.sqrt(np.mean(centered ** 2))
    std = np.std(centered)
    peak = np.max(np.abs(centered))
    mean_abs = np.mean(np.abs(centered))
    crest_factor = peak / (rms + 1e-8)
    zero_crossings = np.mean(np.diff(np.signbit(centered)) != 0)

    # Frequency-domain features
    spectrum = np.abs(np.fft.rfft(centered))
    frequencies = np.fft.rfftfreq(
        len(centered),
        d=1 / sample_rate
    )

    power = spectrum ** 2
    total_power = np.sum(power) + 1e-8

    dominant_frequency = frequencies[np.argmax(spectrum)]
    spectral_centroid = np.sum(frequencies * spectrum) / (
        np.sum(spectrum) + 1e-8
    )
    spectral_bandwidth = np.sqrt(
        np.sum(((frequencies - spectral_centroid) ** 2) * spectrum)
        / (np.sum(spectrum) + 1e-8)
    )
    spectral_flatness = np.exp(
        np.mean(np.log(spectrum + 1e-8))
    ) / (np.mean(spectrum) + 1e-8)

    base_features = np.array([
        rms,
        std,
        peak,
        mean_abs,
        crest_factor,
        zero_crossings,
        dominant_frequency,
        spectral_centroid,
        spectral_bandwidth,
        spectral_flatness,
        np.sum(centered ** 2),
        np.percentile(centered, 25),
        np.percentile(centered, 50),
        np.percentile(centered, 75),
    ], dtype=np.float32)

    # Divide the FFT power spectrum into equal frequency bands.
    band_features = np.array_split(power, feature_count - len(base_features))

    band_energy = np.array([
        np.sum(band) / total_power
        for band in band_features
    ], dtype=np.float32)

    features = np.concatenate((base_features, band_energy))

    return features.astype(np.float32)
