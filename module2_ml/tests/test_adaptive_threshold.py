
import numpy as np

from detection.detector import calculate_threshold_by_fpr


def main():

    print("\n=== ADAPTIVE THRESHOLD TEST ===")

    # Simulated normal validation scores
    rng = np.random.default_rng(42)
    normal_scores = rng.normal(0.5, 0.15, 1000)

    target_fprs = [0.01, 0.05, 0.10]

    print("\nThreshold calibration:")
    print("-" * 65)
    print(
        f"{'Target FPR':<18}"
        f"{'Threshold':<18}"
        f"{'Validation FPR':<18}"
    )
    print("-" * 65)

    for target_fpr in target_fprs:

        threshold = calculate_threshold_by_fpr(
            normal_scores,
            target_fpr
        )

        # Check achieved FPR on calibration data
        predictions = normal_scores > threshold
        actual_fpr = np.mean(predictions)

        print(
            f"{target_fpr:<18.2%}"
            f"{threshold:<18.4f}"
            f"{actual_fpr:<18.2%}"
        )

    print("-" * 65)
    print("\nAdaptive threshold test completed.")


if __name__ == "__main__":
    main()

