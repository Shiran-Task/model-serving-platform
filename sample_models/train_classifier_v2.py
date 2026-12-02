"""Train classifier V2: same data and contract as V1, different hyperparameters."""
from sklearn.ensemble import RandomForestClassifier

from common import MODELS_DIR, classifier_data, save_pickle


def main():
    X_train, X_test, y_train, y_test = classifier_data()

    # V1: n_estimators=50, random_state=42, defaults otherwise (fully grown trees).
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,  # smoother probabilities -> different confidence
        max_features="log2",
        random_state=7,
    )
    model.fit(X_train, y_train)
    print(f"Model accuracy: {model.score(X_test, y_test):.2%}")

    path = MODELS_DIR / "classifier_v2.pkl"
    save_pickle(model, path)
    print(f"Model saved to: {path}")


if __name__ == "__main__":
    main()
