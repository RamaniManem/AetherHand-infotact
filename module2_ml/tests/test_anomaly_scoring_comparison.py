
import torch

from detection.anomaly_score import calculate_anomaly_score


def main():

    print("\n=== ANOMALY SCORING COMPARISON ===")

    # Simulate 5 samples, each containing 100 features
    torch.manual_seed(42)

    original = torch.randn(5, 100)

    reconstructed = original.clone()

    # Introduce localized reconstruction errors
    reconstructed[0, :5] += 2.0
    reconstructed[1, :10] += 2.0
    reconstructed[2, :20] += 2.0
    reconstructed[3, :30] += 2.0
    reconstructed[4, :50] += 2.0

    # Calculate scores using different methods
    mse_scores = calculate_anomaly_score(
        original, reconstructed
    )

    top10_scores = calculate_anomaly_score(
        original, reconstructed, top_k=10
    )

    top20_scores = calculate_anomaly_score(
        original, reconstructed, top_k=20
    )

    print("\nResults:")
    print("-" * 65)
    print(
        f"{'Sample':<12}"
        f"{'Normal MSE':<18}"
        f"{'Top-10 MSE':<18}"
        f"{'Top-20 MSE':<18}"
    )
    print("-" * 65)

    for i in range(5):
        print(
            f"{i + 1:<12}"
            f"{mse_scores[i].item():<18.4f}"
            f"{top10_scores[i].item():<18.4f}"
            f"{top20_scores[i].item():<18.4f}"
        )

    print("-" * 65)

    print("\nTest completed successfully.")


if __name__ == "__main__":
    main()
