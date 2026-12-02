
import pickle
from pathlib import Path


def main():
    artifact_path = Path(__file__).parent / "classifier_v1.pkl"

    # Load the trained model
    with artifact_path.open("rb") as file:
        model = pickle.load(file)

    # New input with 10 features
    features = [
        0.1, 0.5, 0.3, 0.8, 0.2,
        0.7, 0.4, 0.6, 0.9, 0.1
    ]

    # Perform inference
    prediction = model.predict([features])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([features])[0]

    confidence = float(max(probabilities))

    print({
        "prediction": int(prediction),
        "confidence": confidence
    })


if __name__ == "__main__":
    main()
