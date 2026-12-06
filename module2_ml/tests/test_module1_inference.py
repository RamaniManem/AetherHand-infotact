
from pathlib import Path

from models.autoencoder import Autoencoder
from preprocessing.feature_extractor import extract_event_features
from detection.inference import predict_with_saved_model


def main():

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "simulated_signals.csv"

    features, metadata = extract_event_features(dataset_path)

    print("\nAETHERHOUND - MODULE 2 INFERENCE TEST")

    for signal_type in ("RF", "Acoustic"):

        print("\n" + "=" * 45)
        print(f"Testing {signal_type} model")
        print("=" * 45)

        mask = metadata["signal_type"].to_numpy() == signal_type

        signal_features = features[mask]
        signal_metadata = metadata.loc[mask].reset_index(drop=True)

        model = Autoencoder(input_size=100)

        model_directory = Path("saved_models") / signal_type

        results = predict_with_saved_model(
            model=model,
            input_data=signal_features,
            load_dir=str(model_directory)
        )

        print("\nPredictions:")

        for event_id, actual, prediction, score in zip(
            signal_metadata["event_id"],
            signal_metadata["label"],
            results["predictions"],
            results["anomaly_scores"]
        ):
            print(
                f"{event_id} | Actual: {actual} | "
                f"Predicted: {prediction} | Score: {score:.6f}"
            )

        print("\nTotal events:", len(signal_features))
        print("Predictions generated:", len(results["predictions"]))

    print("\nInference test completed successfully!")


if __name__ == "__main__":
    main()
