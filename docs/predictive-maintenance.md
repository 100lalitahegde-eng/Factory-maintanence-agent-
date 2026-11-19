# Predictive maintenance

The classifier estimates whether a sensor snapshot resembles rows labelled as failures in AI4I. Its output can be used alongside the separate maintenance record retriever.

From the project root, use Python 3.12 to reproduce the recorded run:

```sh
python -m pip install -r requirements-ml.txt
PYTHONPATH=src python -m factory_maintenance.train
PYTHONPATH=src TEST_TRAINED_MODEL=artifacts/failure-model.joblib python -m unittest discover -s tests -p 'test_prediction.py' -v
```

The trainer writes the fitted estimators to `artifacts/failure-model.joblib` and the held-out results to `artifacts/failure-metrics.json`. Load joblib files only from a trusted source. Use the pinned dependency versions or retrain.

`predict_failure(reading)` takes `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm` and `tool_wear_min`. Its output contains `probability` and `likely_failure_type`. The type is null below the 0.5 threshold. The score is uncalibrated and the failure modes have limited support. This experiment uses synthetic snapshots with no future prediction horizon.
