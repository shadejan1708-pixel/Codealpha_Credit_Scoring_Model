"""Evaluate trained credit scoring models and save comparison metrics and plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocess import PROCESSED_DATA_PATH
from train_models import TRAINED_MODELS_PATH, train_all_models

OUTPUTS_DIR = Path("outputs")
METRICS_CSV_PATH = OUTPUTS_DIR / "metrics_comparison.csv"
CONFUSION_MATRIX_PLOT_PATH = OUTPUTS_DIR / "confusion_matrices.png"
ROC_CURVE_PLOT_PATH = OUTPUTS_DIR / "roc_curves.png"


def get_positive_probabilities(model: object, X: np.ndarray) -> np.ndarray:
    """Return predicted probability (or normalized decision score) for class 1."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return model.predict(X).astype(float)


def compute_metrics(
    models: dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute evaluation metrics, confusion matrices, and predicted probabilities."""
    rows = []
    confusion_matrices: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = get_positive_probabilities(model, X_test)

        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
            }
        )
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        probabilities[name] = y_prob

    metrics_df = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    return metrics_df, confusion_matrices, probabilities


def plot_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    output_path: Path = CONFUSION_MATRIX_PLOT_PATH,
) -> None:
    """Plot and save side-by-side confusion matrices for all evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(confusion_matrices)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.2))
    if n_models == 1:
        axes = [axes]

    labels = ["Risky (0)", "Creditworthy (1)"]
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        threshold = cm.max() / 2.0 if cm.size else 0.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                color = "white" if cm[row, col] > threshold else "black"
                ax.text(
                    col,
                    row,
                    f"{cm[row, col]:d}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                    fontweight="bold",
                )

    fig.suptitle("Credit Scoring Model Confusion Matrices", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_test: np.ndarray,
    probabilities: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    output_path: Path = ROC_CURVE_PLOT_PATH,
) -> None:
    """Plot and save ROC curves for all evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    auc_lookup = dict(zip(metrics_df["Model"], metrics_df["ROC-AUC"]))

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name in metrics_df["Model"]:
        y_prob = probabilities[name]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_lookup[name]:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison — Credit Scoring Models", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_models(ensure_trained: bool = True) -> pd.DataFrame:
    """Load models and test set, evaluate metrics, print table, and save plots."""
    if not PROCESSED_DATA_PATH.exists() or not TRAINED_MODELS_PATH.exists():
        if ensure_trained:
            train_all_models()
        else:
            raise FileNotFoundError(
                "Missing preprocessed data or trained models. Run preprocess.py and train_models.py first."
            )

    data_bundle = joblib.load(PROCESSED_DATA_PATH)
    model_bundle = joblib.load(TRAINED_MODELS_PATH)

    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]
    models = model_bundle["models"]

    metrics_df, confusion_matrices, probabilities = compute_metrics(models, X_test, y_test)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)
    plot_confusion_matrices(confusion_matrices, CONFUSION_MATRIX_PLOT_PATH)
    plot_roc_curves(y_test, probabilities, metrics_df, ROC_CURVE_PLOT_PATH)

    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained credit scoring models.")
    parser.add_argument(
        "--no-auto-train",
        action="store_true",
        help="Fail instead of automatically training if artifacts are missing.",
    )
    args = parser.parse_args()

    metrics_df = evaluate_models(ensure_trained=not args.no_auto_train)

    print("\n=== Model Comparison Metrics (Test Set) ===")
    formatted = metrics_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
        formatted[col] = formatted[col].map(lambda v: f"{v:.4f}")
    print(formatted.to_string(index=False))

    best_model = metrics_df.iloc[0]["Model"]
    best_auc = metrics_df.iloc[0]["ROC-AUC"]
    print(f"\nTop model by ROC-AUC: {best_model} ({best_auc:.4f})")
    print(f"Saved metrics CSV to:       {METRICS_CSV_PATH}")
    print(f"Saved confusion matrices:   {CONFUSION_MATRIX_PLOT_PATH}")
    print(f"Saved ROC curves plot:      {ROC_CURVE_PLOT_PATH}")


if __name__ == "__main__":
    main()
