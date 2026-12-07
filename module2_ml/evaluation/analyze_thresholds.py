
from pathlib import Path
import json

import numpy as np
import torch

from models.autoencoder import Autoencoder
from preprocessing.feature_extractor import extract_event_features
from preprocessing.preprocess import SignalPreprocessor
from training.model_manager import load_model
from detection.anomaly_score import calculate_anomaly_score
from detection.detector import calculate_threshold


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "simulated_signals.csv"

MODEL_ROOT = (
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "independent_evaluation"
)

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "threshold_analysis.json"
)


def calculate_scores(model, data):
    model.eval()

    with torch.no_grad():
        reconstructed = model(data)
        scores = calculate_anomaly_score(data, reconstructed)

    return scores.cpu().numpy()


def analyze_signal(features, metadata, signal_type):

    mask = metadata["signal_type"].to_numpy() == signal_type

    signal_features = features[mask]
    signal_metadata = metadata.loc[mask].reset_index(drop=True)

    normal_mask = signal_metadata["label"].to_numpy() == "NORMAL"
    normal_features = signal_features[normal_mask]

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(normal_features))

    validation_count = 3
    test_count = 2 if signal_type == "RF" else 3
    training_count = len(normal_features) - validation_count - test_count

    train_indices = indices[:training_count]
    validation_indices = indices[
        training_count:training_count + validation_count
    ]

    train_features = normal_features[train_indices]
    validation_features = normal_features[validation_indices]

    model = Autoencoder(input_size=features.shape[1])

    model, scaler, threshold = load_model(
        model,
        load_dir=str(MODEL_ROOT / signal_type)
    )

    preprocessor = SignalPreprocessor()
    preprocessor.scaler = scaler
    preprocessor.is_fitted = True

    train_data = preprocessor.transform(train_features)
    validation_data = preprocessor.transform(validation_features)

    train_scores = calculate_scores(model, train_data)
    validation_scores = calculate_scores(model, validation_data)

    print("\n" + "=" * 50)
    print(f"{signal_type} THRESHOLD ANALYSIS")
    print("=" * 50)

    print("\nTraining normal scores:")
    print(np.round(train_scores, 6))

    print("\nValidation normal scores:")
    print(np.round(validation_scores, 6))

    print("\nScore statistics:")
    print("Training mean:", float(np.mean(train_scores)))
    print("Training max:", float(np.max(train_scores)))
    print("Validation mean:", float(np.mean(validation_scores)))
    print("Validation max:", float(np.max(validation_scores)))

    print("\nCalibration thresholds from validation scores:")

    thresholds = {}

    for percentile in (90, 95, 97, 99):
        value = calculate_threshold(
            validation_scores,
            percentile
        )

        thresholds[str(percentile)] = value

        print(f"{percentile}th percentile: {value:.6f}")

    print("\nCurrent saved threshold:", threshold)

    return {
        "signal_type": signal_type,
        "training_scores": train_scores.tolist(),
        "validation_scores": validation_scores.tolist(),
        "training_mean": float(np.mean(train_scores)),
        "training_max": float(np.max(train_scores)),
        "validation_mean": float(np.mean(validation_scores)),
        "validation_max": float(np.max(validation_scores)),
        "saved_threshold": float(threshold),
        "validation_percentile_thresholds": thresholds
    }


def main():

    print("\nAETHERHOUND - THRESHOLD STABILITY ANALYSIS")

    features, metadata = extract_event_features(DATASET_PATH)

    results = {}

    for signal_type in ("RF", "Acoustic"):
        results[signal_type] = analyze_signal(
            features,
            metadata,
            signal_type
        )

    with open(OUTPUT_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\nThreshold analysis completed.")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()