
import torch
import numpy as np

from datasets.synthetic_data import generate_synthetic_data
from models.autoencoder import Autoencoder
from preprocessing.preprocess import SignalPreprocessor
from training.train_autoencoder import train_autoencoder
from detection.anomaly_score import calculate_anomaly_score
from detection.detector import evaluate_thresholds


def main():

    print("\n=== THRESHOLD OPTIMIZATION EXPERIMENT ===")

    torch.manual_seed(42)

    # 1. Generate normal training data
    train_data, _ = generate_synthetic_data(
        samples=800,
        anomaly_ratio=0,
        signal_type="rf",
        random_state=10
    )

    # 2. Generate normal validation data
    validation_data, _ = generate_synthetic_data(
        samples=200,
        anomaly_ratio=0,
        signal_type="rf",
        random_state=20
    )

    # 3. Generate independent test data
    test_data, test_labels = generate_synthetic_data(
        samples=1000,
        anomaly_ratio=0.2,
        signal_type="rf",
        random_state=30,
        anomaly_strength=1.0,
        noise_level=1.0
    )

    # 4. Preprocessing
    preprocessor = SignalPreprocessor()

    train_tensor = preprocessor.fit_transform(train_data)
    validation_tensor = preprocessor.transform(validation_data)
    test_tensor = preprocessor.transform(test_data)

    # 5. Train Autoencoder
    model = Autoencoder(input_size=100)

    train_autoencoder(
        model,
        train_tensor,
        validation_data=validation_tensor,
        epochs=50,
        batch_size=32,
        patience=5
    )

    print("\nModel training completed.")

    # 6. Calculate reconstruction errors
    model.eval()

    with torch.no_grad():

        validation_reconstructed = model(validation_tensor)
        test_reconstructed = model(test_tensor)

        validation_scores = calculate_anomaly_score(
            validation_tensor,
            validation_reconstructed
        ).numpy()

        test_scores = calculate_anomaly_score(
            test_tensor,
            test_reconstructed
        ).numpy()

    # 7. Evaluate different thresholds
    results = evaluate_thresholds(
        normal_scores=validation_scores,
        test_scores=test_scores,
        test_labels=test_labels,
        percentiles=(90, 95, 97, 99)
    )

    # 8. Display results
    print("\nTHRESHOLD COMPARISON")
    print("-" * 95)

    print(
        f"{'Percentile':<13}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'FPR':<12}"
        f"{'FNR':<12}"
    )

    print("-" * 95)

    for result in results:

        print(
            f"{result['percentile']:<13}"
            f"{result['accuracy']:<12.4f}"
            f"{result['precision']:<12.4f}"
            f"{result['recall']:<12.4f}"
            f"{result['f1_score']:<12.4f}"
            f"{result['false_positive_rate']:<12.4f}"
            f"{result['false_negative_rate']:<12.4f}"
        )

    print("-" * 95)

    # 9. Identify the best F1-score
    best_result = max(results, key=lambda x: x["f1_score"])

    print("\nBest threshold based on F1-score:")
    print("Percentile:", best_result["percentile"])
    print("Threshold:", round(best_result["threshold"], 6))
    print("F1-score:", round(best_result["f1_score"], 4))

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
