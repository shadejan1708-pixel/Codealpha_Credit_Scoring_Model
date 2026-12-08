"""Train and compare Logistic Regression, Decision Tree, and Random Forest models."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from preprocess import ARTIFACTS_DIR, PROCESSED_DATA_PATH, preprocess_data

TRAINED_MODELS_PATH = ARTIFACTS_DIR / "trained_models.joblib"


def build_models(random_state: int = 42) -> dict[str, object]:
    """Instantiate the candidate classification models."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=15,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def load_or_run_preprocessing(data_path: Path | None = None, random_state: int = 42) -> dict:
    """Load cached preprocessed data or run preprocessing if missing."""
    if PROCESSED_DATA_PATH.exists() and data_path is None:
        return joblib.load(PROCESSED_DATA_PATH)
    return preprocess_data(data_path=data_path, random_state=random_state, save_artifacts=True)


def train_all_models(
    data_path: Path | None = None,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict:
    """Train all candidate models, compute cross-validated ROC-AUC, and persist artifacts."""
    bundle = load_or_run_preprocessing(data_path=data_path, random_state=random_state)
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]

    models = build_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    trained_models: dict[str, object] = {}
    cv_scores: dict[str, tuple[float, float]] = {}

    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = (float(scores.mean()), float(scores.std()))

        model.fit(X_train, y_train)
        trained_models[name] = model

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "models": trained_models,
        "cv_roc_auc": cv_scores,
        "feature_names": bundle["feature_names"],
        "data_path": bundle["data_path"],
    }
    joblib.dump(artifact, TRAINED_MODELS_PATH)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credit scoring models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to an existing CSV dataset.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    args = parser.parse_args()

    artifact = train_all_models(data_path=args.data_path, random_state=args.random_state)
    print("Model training complete (5-fold CV ROC-AUC on training set):")
    for name, (mean_auc, std_auc) in artifact["cv_roc_auc"].items():
        print(f"  - {name:20s}: {mean_auc:.4f} (+/- {std_auc:.4f})")
    print(f"Saved trained models to: {TRAINED_MODELS_PATH}")


if __name__ == "__main__":
    main()
