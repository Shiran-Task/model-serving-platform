# Sample models

Artifacts were generated with **Python 3.11.9, scikit-learn 1.9.1, numpy 2.4.6,
skl2onnx 1.20.0, onnxruntime 1.32.0** (pinned in `requirements.txt`).
Matching the scikit-learn version reduces compatibility risk but does not
guarantee a pickle loads. Only load trusted, locally generated pickles —
unpickling untrusted data can execute code.

## Regenerate and verify

The `.pkl`/`.onnx` files are not guaranteed to be in a fresh clone. Generate them
from the repo root with the venv active:

```
python -m pip install -r requirements.txt
python sample_models/train_classifier.py       # classifier_v1.pkl
python sample_models/generate_all.py           # classifier_v2.pkl, regression_v1.pkl, regression_v1.onnx
python -m pytest -v                            # smoke tests (sample_models/test_smoke.py)
```

`generate_all.py` does not rebuild V1 (it is never overwritten implicitly).
All training uses fixed seeds. Tests fail if an artifact is missing.

| Artifact | Script |
|---|---|
| classifier_v1.pkl | train_classifier.py |
| classifier_v2.pkl | train_classifier_v2.py |
| regression_v1.pkl | train_regression.py |
| regression_v1.onnx | export_regression_onnx.py (also checks pickle vs ONNX) |
| custom model | custom_model.py (no artifact) |

## Schemas

### classifier_v1 / classifier_v2 (RandomForestClassifier)

V2 uses 200 trees, `max_depth=6`, `min_samples_leaf=5`, `max_features="log2"`, seed 7
(V1: 50 trees, defaults, seed 42). Same contract.

Input: exactly 10 floats.
```json
{"features": [0.1, 0.5, 0.3, 0.8, 0.2, 0.7, 0.4, 0.6, 0.9, 0.1]}
```
Output: class 0 or 1, and the highest class probability (0.5–1.0).
```json
{"prediction": 1, "confidence": 0.62}
```
Observed on the sample input: V1 → `1 / 0.62`, V2 → `0 / 0.6059`.

### regression_v1 (RandomForestRegressor; .pkl and .onnx)

Input: exactly 5 floats.
```json
{"features": [1.0, 2.0, 3.0, 4.0, 5.0]}
```
Output:
```json
{"prediction": 159.66}
```
ONNX input is a float32 tensor of shape `[N, 5]`; output is `[N, 1]`.
Pickle and ONNX agree within `rtol=1e-4, atol=1e-3` (observed max diff ~9e-6).

### custom model (`custom_model.ThresholdModel`)

Input: non-empty list of finite numbers (bools, NaN and Infinity rejected).
```json
{"values": [0.2, 0.4, 0.9]}
```
Output: `label` is `"high"` if mean >= threshold (default 0.5), else `"low"`.
```json
{"sum": 1.5, "mean": 0.5, "label": "high"}
```
Invalid input (or an overflowing sum) raises `ValueError`. The class is imported statically; there is no
loading of uploaded code.
