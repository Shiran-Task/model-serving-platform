"""Local smoke tests for all sample models. Run from repo root: python -m pytest -v
(or standalone: python sample_models/test_smoke.py).

Requires generated artifacts; see sample_models/README.md.
"""
import numpy as np
import onnxruntime as ort
import pytest
import sklearn

from common import CLASSIFIER_SAMPLE, MODELS_DIR, REGRESSION_SAMPLE, load_pickle
from custom_model import ThresholdModel


def _classify(name):
    model = load_pickle(MODELS_DIR / name)
    proba = model.predict_proba([CLASSIFIER_SAMPLE])[0]
    return {
        "prediction": int(model.predict([CLASSIFIER_SAMPLE])[0]),
        "confidence": float(max(proba)),
    }


@pytest.mark.parametrize("name", ["classifier_v1.pkl", "classifier_v2.pkl"])
def test_classifier_expects_10_features(name):
    model = load_pickle(MODELS_DIR / name)
    assert model.n_features_in_ == 10
    assert len(CLASSIFIER_SAMPLE) == 10
    with pytest.raises(ValueError):
        model.predict([CLASSIFIER_SAMPLE[:9]])


def test_classifier_v1_v2_contract():
    v1, v2 = _classify("classifier_v1.pkl"), _classify("classifier_v2.pkl")
    for out in (v1, v2):
        assert out["prediction"] in (0, 1)
        assert 0.5 <= out["confidence"] <= 1.0
    # Shown for comparison only; versions may legitimately agree.
    print("classifier_v1:", v1)
    print("classifier_v2:", v2)


def test_regression_pickle():
    model = load_pickle(MODELS_DIR / "regression_v1.pkl")
    assert model.n_features_in_ == 5
    pred = float(model.predict([REGRESSION_SAMPLE])[0])
    assert np.isfinite(pred)
    print("regression_v1 (pickle):", {"prediction": pred})


def test_regression_onnx_matches_pickle():
    model = load_pickle(MODELS_DIR / "regression_v1.pkl")
    session = ort.InferenceSession(
        str(MODELS_DIR / "regression_v1.onnx"), providers=["CPUExecutionProvider"]
    )
    x = np.array([REGRESSION_SAMPLE], dtype=np.float32)
    onnx_pred = session.run(None, {session.get_inputs()[0].name: x})[0].ravel()
    pkl_pred = model.predict(x)
    np.testing.assert_allclose(onnx_pred, pkl_pred, rtol=1e-4, atol=1e-3)
    print("regression_v1 (onnx):", {"prediction": float(onnx_pred[0])})


def test_custom_model():
    model = ThresholdModel(threshold=0.5)
    out = model.predict({"values": [0.2, 0.4, 0.9]})
    assert out == {"sum": 0.2 + 0.4 + 0.9, "mean": (0.2 + 0.4 + 0.9) / 3, "label": "high"}
    assert model.predict({"values": [0.0, 0.1]})["label"] == "low"
    assert model.predict({"values": [0.2, 0.4, 0.9]}) == out  # deterministic
    print("custom_model:", out)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"values": []},
        {"values": ["a"]},
        {"values": [True]},
        {"values": [float("nan")]},
        {"values": [1.0, float("inf")]},
        {"values": [float("-inf")]},
        {"values": [1e308, 1e308]},  # finite inputs, overflowing sum
    ],
)
def test_custom_model_rejects_invalid(bad):
    with pytest.raises(ValueError):
        ThresholdModel().predict(bad)


if __name__ == "__main__":
    print(f"scikit-learn {sklearn.__version__}")
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
