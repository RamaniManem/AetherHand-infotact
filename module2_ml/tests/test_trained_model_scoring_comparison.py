
import torch
import numpy as np

from datasets.synthetic_data import generate_synthetic_data
from models.autoencoder import Autoencoder
from preprocessing.preprocess import SignalPreprocessor
from training.train_autoencoder import train_autoencoder
from detection.anomaly_score import calculate_anomaly_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def evaluate_scores(y_true, scores, threshold):

    predictions = (scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0
    }


def main():

    print("\n=== TRAINED MODEL: ANOMALY SCORING COMPARISON ===")

    torch.manual_seed(42)

    # Generate separate training and validation datasets
    train_data, _ = generate_synthetic_data(
        samples=800,
        anomaly_ratio=0,
        signal_type="rf",
        random_state=10
    )

    validation_data, _ = generate_synthetic_data(
        samples=200,
        anomaly_ratio=0,
        signal_type="rf",
        random_state=20
    )

    # Generate independent test dataset
    test_data, test_labels = generate_synthetic_data(
        samples=1000,
        anomaly_ratio=0.2,
        signal_type="rf",
        random_state=30,
        anomaly_strength=1.0,
        noise_level=1.0
    )

    # Preprocessing
    preprocessor = SignalPreprocessor()

    train_tensor = preprocessor.fit_transform(train_data)
    validation_tensor = preprocessor.transform(validation_data)
    test_tensor = preprocessor.transform(test_data)

    # Train Autoencoder
    model = Autoencoder(input_size=100)

    history = train_autoencoder(
        model,
        train_tensor,
        validation_data=validation_tensor,
        epochs=50,
        batch_size=32,
        patience=5
    )

    print("\nModel training completed.")

    # Generate reconstruction errors
    model.eval()

    with torch.no_grad():

        reconstructed_validation = model(validation_tensor)
        reconstructed_test = model(test_tensor)

        scoring_methods = {
            "Normal MSE": None,
            "Top-10 MSE": 10,
            "Top-20 MSE": 20
        }

        print("\nResults:")
        print("-" * 75)
        print(
            f"{'Method':<15}"
            f"{'Accuracy':<12}"
            f"{'Precision':<12}"
            f"{'Recall':<12}"
            f"{'F1':<12}"
            f"{'FPR':<12}"
        )
        print("-" * 75)

        for method, top_k in scoring_methods.items():

            validation_scores = calculate_anomaly_score(
                validation_tensor,
                reconstructed_validation,
                top_k=top_k
            ).numpy()

            test_scores = calculate_anomaly_score(
                test_tensor,
                reconstructed_test,
                top_k=top_k
            ).numpy()

            # Calibrate threshold using normal validation data
            threshold = np.percentile(validation_scores, 99)

            metrics = evaluate_scores(
                test_labels,
                test_scores,
                threshold
            )

            print(
                f"{method:<15}"
                f"{metrics['accuracy']:<12.4f}"
                f"{metrics['precision']:<12.4f}"
                f"{metrics['recall']:<12.4f}"
                f"{metrics['f1']:<12.4f}"
                f"{metrics['fpr']:<12.4f}"
            )

    print("-" * 75)
    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
