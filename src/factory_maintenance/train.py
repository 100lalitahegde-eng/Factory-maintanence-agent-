"""Train and evaluate the sensor-based failure classifiers."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prediction import DEFAULT_MODEL, FAILURE_TYPES, SENSORS

SEED = 42
THRESHOLD = 0.5
TARGET = "Machine failure"


def report(actual, predicted) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy_score(actual, predicted)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train(csv_path: Path, model_path: Path, metrics_path: Path) -> dict:
    data = pd.read_csv(csv_path)
    features = data[list(SENSORS.values())].rename(
        columns={label: name for name, label in SENSORS.items()}
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features, data[TARGET], test_size=0.2, stratify=data[TARGET], random_state=SEED
    )
    models = {
        "always_healthy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=-1)
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_test)[:, 1]
        results[name] = report(y_test, scores >= THRESHOLD)

    labels = data.loc[x_train.index, list(FAILURE_TYPES)]
    eligible = y_train.eq(1) & labels.any(axis=1)
    type_model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    type_model.fit(x_train.loc[eligible], labels.loc[eligible])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "failure": models["random_forest"],
        "failure_type": type_model,
        "threshold": THRESHOLD,
    }, model_path, compress=3)

    metrics = {
        "seed": SEED,
        "threshold": THRESHOLD,
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "training_failures": int(y_train.sum()),
        "test_failures": int(y_test.sum()),
        "failure_mode_training_rows": int(eligible.sum()),
        "failure_mode_support": labels.loc[eligible].sum().astype(int).to_dict(),
        "models": results,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ai4i2020.csv"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/failure-metrics.json"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.model, args.metrics), indent=2))


if __name__ == "__main__":
    main()
