
from pathlib import Path

import numpy as np
import torch

from detection.anomaly_score import calculate_anomaly_score
from detection.detector import classify_anomaly
from preprocessing.preprocess import SignalPreprocessor
from training.model_manager import load_model
from models.autoencoder import Autoencoder
from models.compact_autoencoder import CompactAutoencoder


# Default model selection.
# Keep baseline as the default until the architecture comparison
# has been repeated on a larger dataset.
DEFAULT_MODEL_TYPE = "baseline"

MODEL_ROOT = Path(__file__).resolve().parents[1] / "saved_models"


def get_model(signal_type, model_type=DEFAULT_MODEL_TYPE):

    signal_type = signal_type.strip().lower()

    if signal_type not in ("rf", "acoustic"):
        raise ValueError(
            "signal_type must be either 'RF' or 'Acoustic'"
        )

    if model_type == "baseline":
        model = Autoencoder(input_size=100)
        model_directory = MODEL_ROOT / signal_type.upper()

    elif model_type == "compact":
        model = CompactAutoencoder(input_size=100)
        model_directory = MODEL_ROOT / "compact_evaluation" / signal_type.upper()

    else:
        raise ValueError(
            "model_type must be 'baseline' or 'compact'"
        )

    if not model_directory.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_directory}"
        )

    return model, model_directory


def predict_anomalies(model, preprocessor, input_data, threshold):

    input_data = np.asarray(input_data, dtype=np.float32)

    if input_data.ndim != 2:
        raise ValueError("Input data must be a 2D array")

    if input_data.shape[1] != 100:
        raise ValueError(
            f"Expected 100 features per event, got {input_data.shape[1]}"
        )

    if not np.isfinite(input_data).all():
        raise ValueError("Input contains invalid or non-finite values")

    processed_data = preprocessor.transform(input_data)

    device = next(model.parameters()).device
    processed_data = processed_data.to(device)

    model.eval()

    with torch.no_grad():
        reconstructed = model(processed_data)

        scores = calculate_anomaly_score(
            processed_data,
            reconstructed
        )

    scores = scores.cpu().tolist()

    predictions = classify_anomaly(scores, threshold)

    return {
        "anomaly_scores": scores,
        "predictions": predictions
    }


def predict_with_saved_model(model, input_data, load_dir="saved_models"):

    model, scaler, threshold = load_model(model, load_dir)

    preprocessor = SignalPreprocessor()
    preprocessor.scaler = scaler
    preprocessor.is_fitted = True

    return predict_anomalies(
        model,
        preprocessor,
        input_data,
        threshold
    )


def detect_signal(signal_type, input_data, model_type=DEFAULT_MODEL_TYPE):

    model, model_directory = get_model(
        signal_type,
        model_type
    )

    results = predict_with_saved_model(
        model=model,
        input_data=input_data,
        load_dir=str(model_directory)
    )

    return {
        "signal_type": signal_type.upper(),
        "model_type": model_type,
        "threshold": float(
            (model_directory / "threshold.txt").read_text().strip()
        ),
        "results": [
            {
                "anomaly_score": score,
                "prediction": prediction
            }
            for score, prediction in zip(
                results["anomaly_scores"],
                results["predictions"]
            )
        ]
    }
