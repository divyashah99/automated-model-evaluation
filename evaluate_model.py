"""Automated model evaluation with k-fold cross-validation.

Loads the Iris dataset (UCI ML Repository, bundled with scikit-learn),
splits into train/test, runs 5-fold cross-validation on the training
set, fits a RandomForestClassifier on the full training set, and
reports accuracy, precision, recall, and F1-score on the test set.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


@dataclass
class EvaluationResult:
    cv_scores: np.ndarray
    cv_mean: float
    cv_std: float
    test_metrics: dict[str, float]
    classification_report: str
    feature_names: list[str] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)


def build_logger(log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger("evaluate_model")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file:
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    data = load_iris()
    return data.data, data.target, list(data.feature_names), list(data.target_names)


def evaluate(
    n_splits: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    logger: logging.Logger | None = None,
) -> EvaluationResult:
    log = logger or build_logger()

    log.info("Loading dataset (Iris)")
    X, y, feature_names, target_names = load_dataset()
    log.info("Dataset shape: X=%s, y=%s, classes=%s", X.shape, y.shape, target_names)

    log.info("Splitting train/test (test_size=%.2f, stratified)", test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    log.info("Train size=%d, Test size=%d", len(X_train), len(X_test))

    model = RandomForestClassifier(
        n_estimators=n_estimators, random_state=random_state
    )

    log.info("Running %d-fold stratified cross-validation on training set", n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    log.info("CV fold accuracies: %s", np.round(cv_scores, 4).tolist())
    log.info("CV mean accuracy: %.4f (+/- %.4f)", cv_scores.mean(), cv_scores.std())

    log.info("Fitting model on full training set")
    model.fit(X_train, y_train)

    log.info("Evaluating on held-out test set")
    y_pred = model.predict(X_test)

    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    for name, value in test_metrics.items():
        log.info("Test %s: %.4f", name, value)

    report = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    log.info("\nPer-class classification report:\n%s", report)

    return EvaluationResult(
        cv_scores=cv_scores,
        cv_mean=float(cv_scores.mean()),
        cv_std=float(cv_scores.std()),
        test_metrics=test_metrics,
        classification_report=report,
        feature_names=feature_names,
        target_names=target_names,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--log-file", type=str, default=None, help="Optional log file path")
    return parser.parse_args()


def main() -> EvaluationResult:
    args = parse_args()
    logger = build_logger(log_file=args.log_file)
    return evaluate(
        n_splits=args.folds,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        logger=logger,
    )


if __name__ == "__main__":
    main()
