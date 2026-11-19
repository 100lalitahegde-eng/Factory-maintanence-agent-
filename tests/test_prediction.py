import os
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from factory_maintenance.prediction import predict_failure

READING = {
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


class FailureStub:
    def __init__(self, score):
        self.score = score

    def predict_proba(self, sample):
        assert sample.to_dict("records") == [READING]
        return np.array([[1 - self.score, self.score]])


class ModeStub:
    classes_ = [np.array([0, 1])] * 4 + [np.array([0])]

    def predict_proba(self, sample):
        return [np.array([row]) for row in ([.8, .2], [.1, .9], [.6, .4],
                                            [.5, .5], [1])]


class PredictionTests(unittest.TestCase):
    def predict(self, score):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.joblib"
            joblib.dump({"failure": FailureStub(score), "failure_type": ModeStub(),
                         "threshold": .5}, path)
            return predict_failure(READING, model_path=path)

    def test_low_score_has_no_mode(self):
        self.assertEqual(self.predict(.2), {
            "probability": .2, "likely_failure_type": None,
        })

    def test_threshold_selects_highest_scoring_mode(self):
        self.assertEqual(self.predict(.5), {
            "probability": .5, "likely_failure_type": "HDF",
        })

    def test_invalid_readings_fail_before_loading(self):
        for bad in (None, float("nan"), float("inf"), True, "298.1"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "air_temperature_k"):
                predict_failure({**READING, "air_temperature_k": bad})

    @unittest.skipUnless(os.getenv("TEST_TRAINED_MODEL"), "trained artifact optional in CI")
    def test_trained_model_loads_and_scores(self):
        result = predict_failure(READING, model_path=os.environ["TEST_TRAINED_MODEL"])
        self.assertTrue(0 <= result["probability"] <= 1)
