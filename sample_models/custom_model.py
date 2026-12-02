"""Simple deterministic custom model.

Input:  {"values": [float, ...]}  (non-empty list of finite numbers; NaN/Infinity rejected)
Output: {"sum": float, "mean": float, "label": "low" | "high"}

label is "high" when mean >= threshold, else "low".
Imported statically; no dynamic loading of uploaded code.
"""


import math


class ThresholdModel:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def predict(self, payload: dict) -> dict:
        values = payload.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError("'values' must be a non-empty list of numbers")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            raise ValueError("'values' must contain only numbers")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("'values' must be finite (no NaN or Infinity)")

        total = float(sum(values))
        mean = total / len(values)
        if not math.isfinite(total):
            raise ValueError("sum of 'values' overflows")
        return {
            "sum": total,
            "mean": mean,
            "label": "high" if mean >= self.threshold else "low",
        }
