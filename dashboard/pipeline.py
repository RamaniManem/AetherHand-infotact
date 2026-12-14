
import sys
import subprocess
from pathlib import Path

import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE2_ROOT = PROJECT_ROOT / "module2_ml"
MODEL_ROOT = MODULE2_ROOT / "saved_models"
TRAIN_SCRIPT = MODULE2_ROOT / "training" / "train_module1_models.py"

# Make project modules importable
for path in (PROJECT_ROOT, MODULE2_ROOT):
    path_string = str(path)
    if path_string not in sys.path:
        sys.path.insert(0, path_string)


# --------------------------------------------------
# MODULE 1: SIGNAL GENERATION
# --------------------------------------------------

from signal_processing.signal_generator import generate_signal


# --------------------------------------------------
# MODULE 2: FEATURE EXTRACTION
# Use the same FFT process used by the training data.
# --------------------------------------------------

def extract_waveform_features(waveform):
    """
    Convert a 200-sample waveform into 100 FFT features.
    Must remain consistent with Module 2 training.
    """

    signal = np.asarray(waveform, dtype=np.float32)

    if signal.ndim != 1:
        raise ValueError("Waveform must be one-dimensional.")

    if len(signal) != 200:
        raise ValueError(
            f"Expected 200 samples, received {len(signal)}."
        )

    if not np.isfinite(signal).all():
        raise ValueError("Waveform contains invalid values.")

    # Remove DC offset
    signal = signal - np.mean(signal)

    # Apply Hann window
    window = np.hanning(200)

    # Calculate FFT magnitude
    spectrum = np.fft.rfft(signal * window)
    magnitude = np.abs(spectrum)

    # Normalize magnitude
    magnitude = 2 * magnitude / np.sum(window)

    # Remove DC component
    features = magnitude[1:]

    if len(features) != 100:
        raise ValueError("Feature extraction did not produce 100 features.")

    return features.astype(np.float32)


# --------------------------------------------------
# MODEL AVAILABILITY
# --------------------------------------------------

def models_available():
    """Check whether both baseline models are trained and saved."""

    signal_types = ("RF", "Acoustic")

    for signal_type in signal_types:
        model_directory = MODEL_ROOT / signal_type

        required_files = (
            "autoencoder.pth",
            "scaler.pkl",
            "threshold.txt",
        )

        for filename in required_files:
            if not (model_directory / filename).is_file():
                return False

    return True


# --------------------------------------------------
# TRAIN MODELS WHEN REQUIRED
# --------------------------------------------------

def train_models():
    """
    Train the RF and Acoustic baseline models
    using the existing Module 2 training script.
    """

    if not TRAIN_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Training script not found: {TRAIN_SCRIPT}"
        )

    result = subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT)],
        cwd=str(MODULE2_ROOT),
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Model training failed.\n\n"
            f"Output:\n{result.stdout}\n\n"
            f"Error:\n{result.stderr}"
        )

    if not models_available():
        raise RuntimeError(
            "Training finished, but the expected model files "
            "were not found."
        )

    return result.stdout


# --------------------------------------------------
# MODULE 1 + MODULE 2 INTEGRATION
# --------------------------------------------------

def run_detection(signal_type, anomaly=False, random_state=None):
    """
    Generate one synthetic signal and run Module 2 inference.

    signal_type: 'RF' or 'Acoustic'
    anomaly: controls whether the simulator adds its
             synthetic anomaly component.
    """

    signal_type = signal_type.strip().lower()

    if signal_type not in ("rf", "acoustic"):
        raise ValueError(
            "Signal type must be RF or Acoustic."
        )

    if not models_available():
        raise FileNotFoundError(
            "Trained models are missing. "
            "Please train the models first."
        )

    # Module 1: Generate 200 samples at 200 Hz
    time_values, waveform = generate_signal(
        signal_type,
        duration=1.0,
        sample_rate=200,
        anomaly=anomaly,
        random_state=random_state,
    )

    # Module 2: Extract the same 100 FFT features
    features = extract_waveform_features(waveform)

    input_features = features.reshape(1, 100)

    # Import inference only when detection is requested
    from detection.inference import detect_signal

    # Run trained autoencoder inference
    detection_result = detect_signal(
        signal_type,
        input_features,
        model_type="baseline",
    )

    prediction_result = detection_result["results"][0]

    score = float(prediction_result["anomaly_score"])
    threshold = float(detection_result["threshold"])
    prediction = str(prediction_result["prediction"])

    return {
        "signal_type": signal_type.upper(),
        "time": time_values,
        "signal": waveform,
        "features": features,
        "anomaly_score": score,
        "threshold": threshold,
        "prediction": prediction,
        "model_type": detection_result["model_type"],
        "simulated_label": "ANOMALY" if anomaly else "NORMAL",
    }


# --------------------------------------------------
# MODULE 3: ALERT INTEGRATION
# --------------------------------------------------

def create_model_alert(detection):
    """
    Convert Module 2 prediction into a Module 3 alert.

    The raw reconstruction score is preserved.
    Severity is based on the model prediction,
    not arbitrary score normalization.
    """

    from dashboard.alerts import create_alert

    score = detection["anomaly_score"]
    prediction = detection["prediction"]

    alert = create_alert(
        detection["signal_type"],
        score,
    )

    alert["anomaly_score"] = round(score, 6)
    alert["model_threshold"] = round(
        detection["threshold"], 6
    )
    alert["prediction"] = prediction
    alert["model_type"] = detection["model_type"]

    # Use the trained model's classification
    is_anomaly = (
        "ANOMAL" in prediction.upper()
        or prediction.upper() in ("1", "TRUE")
    )

    alert["status"] = "WARNING" if is_anomaly else "NORMAL"

    return alert


# --------------------------------------------------
# COMPLETE THREE-MODULE PIPELINE
# --------------------------------------------------

def run_full_pipeline(signal_types=("RF", "Acoustic")):
    """
    Run Module 1 -> Module 2 -> Module 3
    for the requested signal types.
    """

    if not models_available():
        raise FileNotFoundError(
            "Models are not available. Train them first."
        )

    from dashboard.alerts import append_alerts

    detections = []
    alerts = []

    for index, signal_type in enumerate(signal_types):

        detection = run_detection(
            signal_type,
            anomaly=False,
            random_state=42 + index,
        )

        alert = create_model_alert(detection)

        detections.append(detection)
        alerts.append(alert)

    # Module 3: Save alerts to logs/alerts.json
    append_alerts(alerts)

    return {
        "detections": detections,
        "alerts": alerts,
    }
