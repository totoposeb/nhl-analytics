"""Train the win-probability models and pick the best one on the validation set.

Reads data/processed/train.csv and validation.csv (written by features.py), then:
1. scores two baselines on validation: the home win rate of train, and Elo alone;
2. fits logistic regression and gradient boosting with a few hyperparameter
   settings on train, and scores each one on validation;
3. refits the best setting on train + validation and saves it to models/.

Models are selected by validation log loss (lower is better); Brier score,
accuracy and ROC AUC are reported too. The test set is not used here: it is
evaluated once, at the end, in the evaluation notebook.

Writes to models/:

    model.joblib              the final model and what is needed to use it
    validation_results.csv    validation metrics of the baselines and every candidate

Usage:
    poetry run python src/train.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import DEFAULT_PROCESSED_DIR, FEATURE_COLUMNS, TARGET

DEFAULT_MODELS_DIR = DEFAULT_PROCESSED_DIR.parent.parent / "models"

# The diff_ features alone (home minus away) avoid the exact collinearity between
# home, away and diff columns, and keep logistic regression easy to interpret.
FEATURE_SETS = {
    "diff": [column for column in FEATURE_COLUMNS if column.startswith("diff_")],
    "all": FEATURE_COLUMNS,
}


@dataclass(frozen=True)
class Candidate:
    kind: str  # "logistic_regression" or "gradient_boosting"
    feature_set: str  # a key of FEATURE_SETS
    params: dict[str, Any]

    def make_model(self) -> ClassifierMixin:
        if self.kind == "logistic_regression":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **self.params))
        if self.kind == "gradient_boosting":
            # No early stopping: it would hold out a random, not a time-based, sample.
            return HistGradientBoostingClassifier(
                early_stopping=False, random_state=0, **self.params
            )
        raise ValueError(f"Unknown model kind: {self.kind}")


# A small grid on purpose: the data set is small and the project should stay simple.
CANDIDATES = [
    *(
        Candidate("logistic_regression", feature_set, {"C": c})
        for feature_set in ("diff", "all")
        for c in (0.0001, 0.001, 0.01, 0.1, 1.0)
    ),
    *(
        Candidate(
            "gradient_boosting",
            "all",
            {
                "learning_rate": 0.03,
                "max_iter": max_iter,
                "max_leaf_nodes": max_leaf_nodes,
                "min_samples_leaf": min_samples_leaf,
                "l2_regularization": 1.0,
            },
        )
        for max_iter in (100, 300)
        for max_leaf_nodes in (4, 8)
        for min_samples_leaf in (50, 200)
    ),
]


def score(y_true: pd.Series, prob: np.ndarray) -> dict[str, float]:
    """Metrics of predicted home-win probabilities."""
    return {
        "log_loss": log_loss(y_true, prob, labels=[0, 1]),
        "brier": brier_score_loss(y_true, prob),
        "accuracy": accuracy_score(y_true, prob >= 0.5),
        "roc_auc": roc_auc_score(y_true, prob),
    }


def evaluate(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[pd.DataFrame, Candidate]:
    """Validation metrics of the baselines and of every candidate fitted on train.
    Return them, best first, and the candidate with the lowest log loss."""
    y_train, y_val = train[TARGET], validation[TARGET]
    rows = [
        {
            "model": "baseline: home win rate",
            **score(y_val, np.full(len(validation), y_train.mean())),
        },
        {"model": "baseline: Elo", **score(y_val, validation["elo_home_win_prob"].to_numpy())},
    ]

    best: tuple[float, Candidate] | None = None
    for candidate in CANDIDATES:
        columns = FEATURE_SETS[candidate.feature_set]
        model = candidate.make_model().fit(train[columns], y_train)
        metrics = score(y_val, model.predict_proba(validation[columns])[:, 1])
        rows.append({
            "model": candidate.kind,
            "features": candidate.feature_set,
            "params": json.dumps(candidate.params),
            **metrics,
        })
        if best is None or metrics["log_loss"] < best[0]:
            best = (metrics["log_loss"], candidate)

    assert best is not None
    columns = ["model", "features", "log_loss", "brier", "accuracy", "roc_auc", "params"]
    results = pd.DataFrame(rows, columns=columns).sort_values("log_loss", ignore_index=True)
    return results, best[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and select the win-probability model.")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="folder with the splits"
    )
    parser.add_argument(
        "--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="output folder"
    )
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    validation = pd.read_csv(args.data_dir / "validation.csv")
    print(f"Train: {len(train)} games. Validation: {len(validation)} games.\n")

    results, best = evaluate(train, validation)
    print("Validation results, best first:")
    print(results.to_string(index=False, float_format="%.4f", na_rep=""))

    # Refit the selected setting on train + validation, so the final model also
    # learns from the most recent seasons before it is evaluated on test.
    columns = FEATURE_SETS[best.feature_set]
    both = pd.concat([train, validation], ignore_index=True)
    final = best.make_model().fit(both[columns], both[TARGET])

    best_row = results[
        (results["model"] == best.kind)
        & (results["features"] == best.feature_set)
        & (results["params"] == json.dumps(best.params))
    ].iloc[0]
    args.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final,
            "kind": best.kind,
            "feature_set": best.feature_set,
            "features": columns,
            "params": best.params,
            "trained_on_seasons": sorted(int(s) for s in both["season"].unique()),
            # Probability of the "always the home win rate" baseline, for test.
            "home_win_rate": float(both[TARGET].mean()),
            "validation_metrics": {k: float(best_row[k]) for k in ("log_loss", "brier", "accuracy", "roc_auc")},
        },
        args.models_dir / "model.joblib",
    )
    results.to_csv(args.models_dir / "validation_results.csv", index=False)

    elo_log_loss = results.loc[results["model"] == "baseline: Elo", "log_loss"].iloc[0]
    print(
        f"\nSelected: {best.kind} ({best.feature_set} features, {json.dumps(best.params)}), "
        f"validation log loss {best_row['log_loss']:.4f} vs. Elo baseline {elo_log_loss:.4f}."
    )
    print(f"Refitted on train + validation ({len(both)} games) and saved to {args.models_dir}")


if __name__ == "__main__":
    main()
