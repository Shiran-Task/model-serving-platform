
import pickle
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def main():
    # Generate synthetic training data
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=0,
        n_classes=2,
        random_state=42
    )

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create the model
    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42
    )

    # Train the model
    model.fit(X_train, y_train)

    # Evaluate the model
    accuracy = model.score(X_test, y_test)
    print(f"Model accuracy: {accuracy:.2%}")

    # Save the trained model
    artifact_path = Path(__file__).parent / "classifier_v1.pkl"

    with artifact_path.open("wb") as file:
        pickle.dump(model, file)

    print(f"Model saved to: {artifact_path}")


if __name__ == "__main__":
    main()
