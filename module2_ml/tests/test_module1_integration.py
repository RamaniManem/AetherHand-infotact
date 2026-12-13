
from pathlib import Path

from preprocessing.feature_extractor import (
    extract_event_features
)


def main():

    project_root = Path(__file__).resolve().parents[2]

    dataset_path = (
        project_root / "data" / "simulated_signals.csv"
    )

    print("\n=== MODULE 1 TO MODULE 2 INTEGRATION ===")

    features, metadata = extract_event_features(
        dataset_path
    )

    print("\nFeature extraction successful!")

    print("Feature shape:", features.shape)
    print("Metadata shape:", metadata.shape)

    print("\nSignal type distribution:")
    print(metadata["signal_type"].value_counts())

    print("\nEvent label distribution:")
    print(metadata["label"].value_counts())

    print("\nFirst five events:")
    print(metadata.head())

    print("\nFeature sample:")
    print(features[0][:10])

    assert features.shape[1] == 100
    assert len(features) == len(metadata)

    print("\nIntegration test passed!")


if __name__ == "__main__":
    main()
