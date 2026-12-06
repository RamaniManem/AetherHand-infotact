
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


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_SEED = 42
EPOCHS = 100
BATCH_SIZE = 8
PATIENCE = 10
THRESHOLD_PERCENTILE = 95

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "simulated_signals.csv"

MODEL_ROOT = Path(__file__).resolve().parents[1] / "saved_models"


# --------------------------------------------------
# HELPER: CALCULATE RECONSTRUCTION SCORES
# --------------------------------------------------

def get_anomaly_scores(model, data):
    model.eval()

    with torch.no_grad():
        reconstructed = model(data)
        scores = calculate_anomaly_score(data, reconstructed)

    return scores.cpu().numpy()


# --------------------------------------------------
# TRAIN ONE SIGNAL TYPE
# --------------------------------------------------

def train_signal_model(features, metadata, signal_type):

    print("\n" + "=" * 55)
    print(f"TRAINING {signal_type.upper()} AUTOENCODER")
    print("=" * 55)

    # Select events belonging to this signal type
    type_mask = metadata["signal_type"].to_numpy() == signal_type

    type_features = features[type_mask]
    type_metadata = metadata.loc[type_mask].reset_index(drop=True)

    normal_mask = type_metadata["label"].to_numpy() == "NORMAL"
    anomaly_mask = type_metadata["label"].to_numpy() == "ANOMALY"

    normal_features = type_features[normal_mask]
    anomaly_features = type_features[anomaly_mask]

    normal_metadata = type_metadata.loc[normal_mask]
    anomaly_metadata = type_metadata.loc[anomaly_mask]

    print("Total events:", len(type_features))
    print("Normal events:", len(normal_features))
    print("Anomalous events:", len(anomaly_features))

    if len(normal_features) < 5:
        raise ValueError(
            f"Not enough normal events to train {signal_type} model"
        )

    if len(anomaly_features) == 0:
        raise ValueError(
            f"No anomalous events available for {signal_type} testing"
        )

    # Reproducible split of NORMAL events only
    rng = np.random.default_rng(RANDOM_SEED)

    indices = rng.permutation(len(normal_features))

    validation_count = max(
        2,
        int(round(len(normal_features) * 0.20))
    )

    if validation_count >= len(normal_features):
        validation_count = len(normal_features) - 1

    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]

    train_features = normal_features[training_indices]
    validation_features = normal_features[validation_indices]

    print("\nTraining normal events:", len(train_features))
    print("Validation normal events:", len(validation_features))

    # Fit scaler ONLY on training normal events
    preprocessor = SignalPreprocessor()
    preprocessor.fit(train_features)

    train_data = preprocessor.transform(train_features)
    validation_data = preprocessor.transform(validation_features)

    # Create independent Autoencoder
    torch.manual_seed(RANDOM_SEED)

    model = Autoencoder(input_size=features.shape[1])

    # Train with early stopping
    model, history = train_autoencoder(
        model=model,
        train_data=train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        patience=PATIENCE
    )

    # Calibrate threshold using validation normal events
    validation_scores = get_anomaly_scores(
        model,
        validation_data
    )

    threshold = calculate_threshold(
        validation_scores,
        percentile=THRESHOLD_PERCENTILE
    )

    print("\nThreshold calibration:")
    print("Percentile:", THRESHOLD_PERCENTILE)
    print("Threshold:", threshold)

    # Evaluate anomalous events separately.
    # These events were not used for training or calibration.
    anomaly_data = preprocessor.transform(anomaly_features)

    anomaly_scores = get_anomaly_scores(
        model,
        anomaly_data
    )

    anomaly_predictions = [
        "Anomalous" if score > threshold else "Normal"
        for score in anomaly_scores
    ]

    detected = sum(
        prediction == "Anomalous"
        for prediction in anomaly_predictions
    )

    print("\nAnomaly test results:")
    print("Anomalous events tested:", len(anomaly_features))
    print("Detected:", detected)
    print("Missed:", len(anomaly_features) - detected)

    print("\nIndividual anomaly predictions:")

    for event_id, score, prediction in zip(
        anomaly_metadata["event_id"],
        anomaly_scores,
        anomaly_predictions
    ):
        print(
            f"{event_id} | Score: {score:.6f} | "
            f"Prediction: {prediction}"
        )

    # Save model, scaler and threshold independently
    save_directory = MODEL_ROOT / signal_type

    save_model(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        save_dir=str(save_directory)
    )

    print(f"\n{signal_type} model training completed.")

    return {
        "signal_type": signal_type,
        "training_events": len(train_features),
        "validation_events": len(validation_features),
        "anomaly_events": len(anomaly_features),
        "threshold": threshold,
        "detected": detected,
        "missed": len(anomaly_features) - detected,
        "training_history": history
    }


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    print("\nAETHERHOUND - MODULE 1 TO MODULE 2")
    print("Integrated Autoencoder Training Pipeline")

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Module 1 dataset not found: {DATASET_PATH}"
        )

    # Extract 100 FFT features per event
    features, metadata = extract_event_features(DATASET_PATH)

    print("\nDataset loaded successfully.")
    print("Feature matrix:", features.shape)

    print("\nEvent distribution:")
    print(
        metadata.groupby(["signal_type", "label"])
        .size()
        .unstack(fill_value=0)
    )

    results = []

    # Train independent models
    for signal_type in ("RF", "Acoustic"):

        result = train_signal_model(
            features,
            metadata,
            signal_type
        )

        results.append(result)

    # Final summary
    print("\n" + "=" * 55)
    print("TRAINING SUMMARY")
    print("=" * 55)

    for result in results:
        print(f"\nSignal type: {result['signal_type']}")
        print("Training events:", result["training_events"])
        print("Validation events:", result["validation_events"])
        print("Anomaly events:", result["anomaly_events"])
        print("Threshold:", result["threshold"])
        print("Detected:", result["detected"])
        print("Missed:", result["missed"])

    print("\nBoth signal models have been trained and saved.")
    print("Saved model directory:", MODEL_ROOT)


if __name__ == "__main__":
    main()
