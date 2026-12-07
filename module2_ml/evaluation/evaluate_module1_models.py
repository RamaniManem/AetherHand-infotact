
from pathlib import Path
import json

import numpy as np
import torch

from models.autoencoder import Autoencoder
from preprocessing.feature_extractor import extract_event_features
from preprocessing.preprocess import SignalPreprocessor
from training.model_manager import load_model
from detection.anomaly_score import calculate_anomaly_score
from detection.detector import classify_anomaly
from evaluation.evaluate_model import evaluate_model


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "simulated_signals.csv"

MODEL_ROOT = (
    Path(__file__).resolve().parents[1]
    / "saved_models"
    / "independent_evaluation"
)

RESULTS_PATH = (
    Path(__file__).resolve().parent
    / "module1_independent_results.json"
)


def evaluate_signal(features, metadata, signal_type):

    print("\n" + "=" * 55)
    print(f"INDEPENDENT EVALUATION: {signal_type}")
    print("=" * 55)

    mask = metadata["signal_type"].to_numpy() == signal_type

    signal_features = features[mask]
    signal_metadata = metadata.loc[mask].reset_index(drop=True)

    normal_mask = signal_metadata["label"].to_numpy() == "NORMAL"

    normal_features = signal_features[normal_mask]
    normal_metadata = signal_metadata.loc[normal_mask].reset_index(drop=True)

    anomaly_mask = signal_metadata["label"].to_numpy() == "ANOMALY"

    anomaly_features = signal_features[anomaly_mask]
    anomaly_metadata = signal_metadata.loc[anomaly_mask].reset_index(drop=True)

    # Reproduce the exact deterministic split used during training
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(normal_features))

    validation_count = 3
    test_count = 2 if signal_type == "RF" else 3

    training_count = len(normal_features) - validation_count - test_count

    test_indices = indices[training_count + validation_count:]

    test_normal_features = normal_features[test_indices]
    test_normal_metadata = normal_metadata.iloc[test_indices].reset_index(drop=True)

    # Combine held-out normal and anomalous events
    test_features = np.concatenate(
        [test_normal_features, anomaly_features],
        axis=0
    )

    actual_labels = np.concatenate([
        np.zeros(len(test_normal_features), dtype=int),
        np.ones(len(anomaly_features), dtype=int)
    ])

    event_ids = (
        test_normal_metadata["event_id"].tolist()
        + anomaly_metadata["event_id"].tolist()
    )

    # Load the independently trained model
    model = Autoencoder(input_size=features.shape[1])

    model, scaler, threshold = load_model(
        model,
        load_dir=str(MODEL_ROOT / signal_type)
    )

    preprocessor = SignalPreprocessor()
    preprocessor.scaler = scaler
    preprocessor.is_fitted = True

    processed_data = preprocessor.transform(test_features)

    model.eval()

    with torch.no_grad():
        reconstructed = model(processed_data)

        scores = calculate_anomaly_score(
            processed_data,
            reconstructed
        ).cpu().numpy()

    predictions_text = classify_anomaly(
        scores.tolist(),
        threshold
    )

    predicted_labels = np.array([
        1 if prediction == "Anomalous" else 0
        for prediction in predictions_text
    ])

    metrics = evaluate_model(
        actual_labels,
        predicted_labels
    )

    print("\nThreshold:", threshold)
    print("Test events:", len(test_features))
    print("Normal test events:", len(test_normal_features))
    print("Anomaly test events:", len(anomaly_features))

    print("\nEvaluation metrics:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"False Negative Rate: {metrics['false_negative_rate']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nIndividual predictions:")

    for event_id, actual, predicted, score in zip(
        event_ids,
        actual_labels,
        predicted_labels,
        scores
    ):
        print(
            f"{event_id} | Actual: {actual} | "
            f"Predicted: {'Anomalous' if predicted else 'Normal'} | "
            f"Score: {score:.6f}"
        )

    return {
        "signal_type": signal_type,
        "threshold": float(threshold),
        "test_events": len(test_features),
        "normal_test_events": len(test_normal_features),
        "anomaly_test_events": len(anomaly_features),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1_score": float(metrics["f1_score"]),
        "false_positive_rate": float(metrics["false_positive_rate"]),
        "false_negative_rate": float(metrics["false_negative_rate"]),
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "event_predictions": [
            {
                "event_id": event_id,
                "actual": int(actual),
                "predicted": int(predicted),
                "anomaly_score": float(score)
            }
            for event_id, actual, predicted, score in zip(
                event_ids,
                actual_labels,
                predicted_labels,
                scores
            )
        ]
    }


def main():

    print("\nAETHERHOUND - MODULE 2 INDEPENDENT EVALUATION")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    features, metadata = extract_event_features(DATASET_PATH)

    results = {}

    for signal_type in ("RF", "Acoustic"):
        results[signal_type] = evaluate_signal(
            features,
            metadata,
            signal_type
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 55)
    print("INDEPENDENT EVALUATION COMPLETED")
    print("=" * 55)

    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()
