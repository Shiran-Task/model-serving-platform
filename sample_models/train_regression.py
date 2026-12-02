"""Train regression_v1: 5 numerical features -> 1 numerical value."""
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from common import MODELS_DIR, save_pickle

SEED = 42


def main():
    X, y = make_regression(
        n_samples=1000,
        n_features=5,
        n_informative=5,
        noise=5.0,
        random_state=SEED,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=SEED)
    model.fit(X_train, y_train)
    print(f"R^2 on test set: {model.score(X_test, y_test):.4f}")

    path = MODELS_DIR / "regression_v1.pkl"
    save_pickle(model, path)
    print(f"Model saved to: {path}")


if __name__ == "__main__":
    main()
