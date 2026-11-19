"""Predict failure from a single sensor snapshot."""

import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd

SENSORS = {
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
FAILURE_TYPES = ("TWF", "HDF", "PWF", "OSF", "RNF")
DEFAULT_MODEL = Path("artifacts/failure-model.joblib")


def predict_failure(
    reading: Mapping[str, float],
    *,
    model_path: str | Path = DEFAULT_MODEL,
) -> dict:
    """Return the failure score and, above threshold, the leading labelled mode."""
    values = {}
    for sensor in SENSORS:
        value = reading.get(sensor)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{sensor} must be a finite number")

        values[sensor] = float(value)

    bundle = joblib.load(model_path)
    sample = pd.DataFrame([values], columns=list(SENSORS))
    probability = float(bundle["failure"].predict_proba(sample)[0, 1])
    likely_type = None
    if probability >= bundle["threshold"]:
        classifier = bundle["failure_type"]
        estimates = classifier.predict_proba(sample)
        scores = [
            float(matrix[0, list(classes).index(1)]) if 1 in classes else 0.0
            for classes, matrix in zip(classifier.classes_, estimates, strict=True)
        ]
        if max(scores) > 0:
            likely_type = FAILURE_TYPES[scores.index(max(scores))]

    return {"probability": probability, "likely_failure_type": likely_type}
