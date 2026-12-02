"""Allowlist of trusted custom Python models.

Uploaded artifacts never contain code. A custom artifact is a small JSON file
naming one of the classes below, for example:
    {"class": "threshold_model", "params": {"threshold": 0.5}}
Only classes listed here can be instantiated.
"""
from sample_models.custom_model import ThresholdModel

ALLOWED_CUSTOM_MODELS = {
    "threshold_model": ThresholdModel,
}
