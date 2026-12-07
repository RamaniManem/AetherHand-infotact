
from pathlib import Path

import numpy as np
import torch

from models.autoencoder import Autoencoder
from preprocessing.feature_extractor import extract_event_features
from preprocessing.preprocess import SignalPreprocessor
from training.train_autoencoder import train_autoencoder
from training.model_manager import save_model
from detection.anomaly_score import calculate_anomaly_score
from detection.detector import calculate_threshold

SEED = 42
EPOCHS = 100
BATCH_SIZE = 4
PATIENCE = 10
THRESHOLD_PERCENTILE = 95

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "simulated_signals.csv"

MODEL_ROOT = (
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "independent_evaluation"
)

def calculate_scores(model, data):
    model.eval()

    with torch.no_grad():
        reconstructed = model(data)
        scores = calculate_anomaly_score(data, reconstructed)

    return scores.cpu().numpy()

def train_signal_model(features, metadata, signal_type):

    print("\n" + "=" * 55)
    print(f"INDEPENDENT EVALUATION TRAINING: {signal_type}")
    print("=" * 55)

    mask = metadata["signal_type"].to_numpy() == signal_type

    signal_features = features[mask]
    signal_metadata = metadata.loc[mask].reset_index(drop=True)

    normal_mask = signal_metadata["label"].to_numpy() == "NORMAL"
    anomaly_mask = signal_metadata["label"].to_numpy() == "ANOMALY"

    normal_features = signal_features[normal_mask]
    anomaly_features = signal_features[anomaly_mask]

    normal_metadata = signal_metadata.loc[normal_mask].reset_index(drop=True)
    anomaly_metadata = signal_metadata.loc[anomaly_mask].reset_index(drop=True)

    if len(normal_features) < 5:
        raise ValueError(f"Insufficient normal events for {signal_type}")

    rng = np.random.default_rng(SEED)

    indices = rng.permutation(len(normal_features))

    validation_count = 3
    test_count = 2 if signal_type == "RF" else 3

    training_count = len(normal_features) - validation_count - test_count

    if training_count < 2:
        raise ValueError("Insufficient training events")

    train_indices = indices[:training_count]
    validation_indices = indices[
        training_count:training_count + validation_count
    ]
    test_indices = indices[training_count + validation_count:]

    train_features = normal_features[train_indices]
    validation_features = normal_features[validation_indices]
    test_normal_features = normal_features[test_indices]

    print("Training normal events:", len(train_features))
    print("Validation normal events:", len(validation_features))
    print("Normal test events:", len(test_normal_features))
    print("Anomaly test events:", len(anomaly_features))

    # Fit preprocessing only on training normal events
    preprocessor = SignalPreprocessor()
    preprocessor.fit(train_features)

    train_data = preprocessor.transform(train_features)
    validation_data = preprocessor.transform(validation_features)

    torch.manual_seed(SEED)

    model = Autoencoder(input_size=features.shape[1])

    model, history = train_autoencoder(
        model=model,
        train_data=train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        patience=PATIENCE
    )

    # Threshold calibration uses validation normal events only
    validation_scores = calculate_scores(model, validation_data)

    threshold = calculate_threshold(
        validation_scores,
        percentile=THRESHOLD_PERCENTILE
    )

    print("\nCalibrated threshold:", threshold)

    # Save the evaluation model separately
    model_directory = MODEL_ROOT / signal_type

    save_model(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        save_dir=str(model_directory)
    )

    # Return held-out test data for the evaluation stage
    test_data = np.concatenate(
        [test_normal_features, anomaly_features],
        axis=0
    )

    test_labels = np.concatenate(
        [
            np.zeros(len(test_normal_features), dtype=int),
            np.ones(len(anomaly_features), dtype=int)
        ]
    )

    test_event_ids = (
        test_indices.tolist(),
        anomaly_metadata["event_id"].tolist()
    )

    return {
        "signal_type": signal_type,
        "model": model,
        "preprocessor": preprocessor,
        "threshold": threshold,
        "test_features": test_data,
        "test_labels": test_labels,
        "test_normal_count": len(test_normal_features),
        "test_anomaly_count": len(anomaly_features),
        "history": history
    }

def main():

    print("\nAETHERHOUND - INDEPENDENT MODEL EVALUATION")

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    features, metadata = extract_event_features(DATASET_PATH)

    print("\nDataset feature shape:", features.shape)

    results = []

    for signal_type in ("RF", "Acoustic"):

        result = train_signal_model(
            features,
            metadata,
            signal_type
        )

        results.append(result)

    print("\nIndependent evaluation models trained.")
    print("Saved separately in:", MODEL_ROOT)

    return results

if __name__ == "__main__":
    main()