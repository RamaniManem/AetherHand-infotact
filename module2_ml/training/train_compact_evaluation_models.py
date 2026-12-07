
from pathlib import Path

import numpy as np
import torch

from models.compact_autoencoder import CompactAutoencoder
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
    / "compact_evaluation"
)

def calculate_scores(model, data):
    model.eval()

    with torch.no_grad():
        reconstructed = model(data)
        scores = calculate_anomaly_score(data, reconstructed)

    return scores.cpu().numpy()

def train_signal_model(features, metadata, signal_type):

    print("\n" + "=" * 55)
    print(f"COMPACT AUTOENCODER TRAINING: {signal_type}")
    print("=" * 55)

    mask = metadata["signal_type"].to_numpy() == signal_type

    signal_features = features[mask]
    signal_metadata = metadata.loc[mask].reset_index(drop=True)

    normal_mask = signal_metadata["label"].to_numpy() == "NORMAL"
    anomaly_mask = signal_metadata["label"].to_numpy() == "ANOMALY"

    normal_features = signal_features[normal_mask]
    anomaly_features = signal_features[anomaly_mask]

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(normal_features))

    validation_count = 3
    test_count = 2 if signal_type == "RF" else 3

    training_count = len(normal_features) - validation_count - test_count

    if training_count < 2:
        raise ValueError(f"Insufficient training events for {signal_type}")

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

    # Fit scaler only on training normal events
    preprocessor = SignalPreprocessor()
    preprocessor.fit(train_features)

    train_data = preprocessor.transform(train_features)
    validation_data = preprocessor.transform(validation_features)

    # Reproduce the same model initialization seed
    torch.manual_seed(SEED)

    model = CompactAutoencoder(input_size=features.shape[1])

    model, history = train_autoencoder(
        model=model,
        train_data=train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        patience=PATIENCE
    )

    # Calibrate threshold using validation normal events only
    validation_scores = calculate_scores(model, validation_data)

    threshold = calculate_threshold(
        validation_scores,
        percentile=THRESHOLD_PERCENTILE
    )

    print("\nCalibrated threshold:", threshold)

    model_directory = MODEL_ROOT / signal_type

    save_model(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        save_dir=str(model_directory)
    )

    print("Saved compact model:", model_directory)

    return {
        "signal_type": signal_type,
        "threshold": threshold,
        "training_count": len(train_features),
        "validation_count": len(validation_features),
        "test_normal_count": len(test_normal_features),
        "test_anomaly_count": len(anomaly_features),
        "history": history
    }

def main():

    print("\nAETHERHOUND - COMPACT MODEL EXPERIMENT")

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    features, metadata = extract_event_features(DATASET_PATH)

    print("Dataset feature shape:", features.shape)

    results = []

    for signal_type in ("RF", "Acoustic"):
        result = train_signal_model(
            features,
            metadata,
            signal_type
        )
        results.append(result)

    print("\nCompact model training completed.")
    print("Models saved separately in:", MODEL_ROOT)

    return results

if __name__ == "__main__":
    main()