
from pathlib import Path

import numpy as np
import torch

from models.compact_autoencoder import CompactAutoencoder
from preprocessing.feature_extractor import extract_event_features
from preprocessing.preprocess import SignalPreprocessor
from training.model_manager import load_model
from detection.anomaly_score import calculate_anomaly_score
from detection.detector import classify_anomaly
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "simulated_signals.csv"

MODEL_ROOT = (
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "compact_evaluation"
)

def evaluate_signal(features, metadata, signal_type):

    print("\n" + "=" * 55)
    print("COMPACT MODEL TEST:", signal_type)
    print("=" * 55)

    mask = metadata["signal_type"].to_numpy() == signal_type

    signal_features = features[mask]
    signal_metadata = metadata.loc[mask].reset_index(drop=True)

    normal_mask = signal_metadata["label"].to_numpy() == "NORMAL"
    anomaly_mask = signal_metadata["label"].to_numpy() == "ANOMALY"

    normal_features = signal_features[normal_mask]
    anomaly_features = signal_features[anomaly_mask]

    # Reproduce exactly the same normal-event split
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(normal_features))

    validation_count = 3
    test_count = 2 if signal_type == "RF" else 3

    training_count = len(normal_features) - validation_count - test_count

    test_indices = indices[training_count + validation_count:]

    test_normal = normal_features[test_indices]

    test_features = np.concatenate(
        [test_normal, anomaly_features],
        axis=0
    )

    y_true = np.concatenate([
        np.zeros(len(test_normal), dtype=int),
        np.ones(len(anomaly_features), dtype=int)
    ])

    # Load compact model and its saved scaler/threshold
    model = CompactAutoencoder(input_size=features.shape[1])

    model, scaler, threshold = load_model(
        model,
        load_dir=str(MODEL_ROOT / signal_type)
    )

    preprocessor = SignalPreprocessor()
    preprocessor.scaler = scaler
    preprocessor.is_fitted = True

    test_data = preprocessor.transform(test_features)

    model.eval()

    with torch.no_grad():
        reconstructed = model(test_data)
        scores = calculate_anomaly_score(test_data, reconstructed)

    scores = scores.cpu().numpy()

    predictions = classify_anomaly(scores, threshold)

    y_pred = np.array([
        1 if prediction == "Anomalous" else 0
        for prediction in predictions
    ])

    print("Test samples:", len(y_true))
    print("Threshold:", threshold)
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_true, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nIndividual predictions:")

    for index, (score, prediction, actual) in enumerate(
        zip(scores, predictions, y_true)
    ):
        actual_label = "ANOMALY" if actual == 1 else "NORMAL"

        print(
            f"Sample {index + 1}: "
            f"Score={score:.6f}, "
            f"Prediction={prediction}, "
            f"Actual={actual_label}"
        )

def main():

    print("\nAETHERHOUND - COMPACT MODEL INDEPENDENT EVALUATION")

    features, metadata = extract_event_features(DATASET_PATH)

    for signal_type in ("RF", "Acoustic"):
        evaluate_signal(features, metadata, signal_type)

if __name__ == "__main__":
    main()