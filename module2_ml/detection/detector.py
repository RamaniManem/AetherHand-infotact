
import numpy as np


def calculate_threshold(normal_scores, percentile=95):

    normal_scores = np.asarray(normal_scores, dtype=float)

    if normal_scores.size == 0:
        raise ValueError("Normal scores cannot be empty")

    if not np.isfinite(normal_scores).all():
        raise ValueError("Normal scores must contain finite values")

    if not 0 < percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100")

    return float(np.percentile(normal_scores, percentile))


def calculate_threshold_by_fpr(normal_scores, target_fpr=0.05):

    normal_scores = np.asarray(normal_scores, dtype=float)

    if normal_scores.size == 0:
        raise ValueError("Normal scores cannot be empty")

    if not np.isfinite(normal_scores).all():
        raise ValueError("Normal scores must contain finite values")

    if not 0 < target_fpr < 1:
        raise ValueError("Target FPR must be between 0 and 1")

    percentile = (1 - target_fpr) * 100

    threshold = np.percentile(normal_scores, percentile)

    return float(threshold)


def classify_anomaly(anomaly_scores, threshold):

    anomaly_scores = np.asarray(anomaly_scores, dtype=float)

    if not np.isfinite(anomaly_scores).all():
        raise ValueError("Anomaly scores must contain finite values")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")

    return [
        "Anomalous" if score > threshold else "Normal"
        for score in anomaly_scores
    ]


def evaluate_thresholds(
    normal_scores,
    test_scores,
    test_labels,
    percentiles=(90, 95, 97, 99)
):

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    test_scores = np.asarray(test_scores, dtype=float)
    test_labels = np.asarray(test_labels, dtype=int)

    if len(test_scores) != len(test_labels):
        raise ValueError("Test scores and labels must have equal length")

    if not np.isfinite(test_scores).all():
        raise ValueError("Test scores must contain finite values")

    if not np.isin(test_labels, [0, 1]).all():
        raise ValueError("Labels must be 0 (Normal) or 1 (Anomalous)")

    results = []

    for percentile in percentiles:

        threshold = calculate_threshold(
            normal_scores, percentile
        )

        predictions = (test_scores > threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            test_labels, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "percentile": percentile,
            "threshold": threshold,
            "accuracy": accuracy_score(test_labels, predictions),
            "precision": precision_score(
                test_labels, predictions, zero_division=0
            ),
            "recall": recall_score(
                test_labels, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                test_labels, predictions, zero_division=0
            ),
            "false_positive_rate": (
                fp / (fp + tn) if (fp + tn) else 0
            ),
            "false_negative_rate": (
                fn / (fn + tp) if (fn + tp) else 0
            )
        })

    return results
