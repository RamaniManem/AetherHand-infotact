
import torch
import torch.nn.functional as F

def calculate_anomaly_score(original, reconstructed, top_k=None):

    # Check whether input and reconstructed shapes match
    if original.shape != reconstructed.shape:
        raise ValueError(
            "Input and reconstructed shapes must match"
        )

    # Ensure input is two-dimensional:
    # [number_of_samples, number_of_features]
    if original.ndim != 2:
        raise ValueError(
            "Input must be a 2D tensor"
        )

    # Calculate squared reconstruction error
    error = F.mse_loss(
        reconstructed,
        original,
        reduction="none"
    )

    # Default: average error across all features
    if top_k is None:
        anomaly_scores = error.mean(dim=1)

    else:
        # Validate top_k
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer")

        if top_k < 1 or top_k > original.shape[1]:
            raise ValueError(
                "top_k must be between 1 and the number of features"
            )

        # Select the features with the highest reconstruction errors
        highest_errors = torch.topk(
            error,
            k=top_k,
            dim=1
        ).values

        # Average the selected errors
        anomaly_scores = highest_errors.mean(dim=1)

    return anomaly_scores