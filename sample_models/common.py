"""Shared helpers for sample model scripts."""
import pickle
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

MODELS_DIR = Path(__file__).parent

# Reference inputs reused by training output and smoke tests.
CLASSIFIER_SAMPLE = [0.1, 0.5, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.9, 0.1]
REGRESSION_SAMPLE = [1.0, 2.0, 3.0, 4.0, 5.0]


def classifier_data():
    """Same synthetic dataset and split as classifier V1."""
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )
    return train_test_split(X, y, test_size=0.2, random_state=42)


def save_pickle(model, path: Path) -> None:
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_pickle(path: Path):
    """Load a pickle. Only use on trusted, locally generated artifacts."""
    with path.open("rb") as file:
        return pickle.load(file)
