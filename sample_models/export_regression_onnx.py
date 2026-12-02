"""Export regression_v1.pkl to ONNX and check it matches the pickle model."""
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx

from common import MODELS_DIR, load_pickle

# ONNX runs in float32 while sklearn trees use float64 thresholds, so
# predictions differ slightly. Targets are ~O(100); 1e-3 absolute is tight.
RTOL = 1e-4
ATOL = 1e-3


def main():
    model = load_pickle(MODELS_DIR / "regression_v1.pkl")

    sample = np.zeros((1, 5), dtype=np.float32)
    onnx_model = to_onnx(model, sample, target_opset=17)
    path = MODELS_DIR / "regression_v1.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    print(f"ONNX model saved to: {path}")

    verify(model, path)


def verify(model, path, n=200):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5)).astype(np.float32)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_pred = session.run(None, {input_name: X})[0].ravel()
    pkl_pred = model.predict(X)

    max_diff = float(np.max(np.abs(onnx_pred - pkl_pred)))
    print(f"Max abs diff pickle vs ONNX over {n} samples: {max_diff:.3e}")
    np.testing.assert_allclose(onnx_pred, pkl_pred, rtol=RTOL, atol=ATOL)
    print("Pickle and ONNX predictions match.")


if __name__ == "__main__":
    main()
