"""Data generation, loading, and preprocessing for the Credit Scoring Model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path("data")
DEFAULT_DATA_PATH = DATA_DIR / "credit_data.csv"
ARTIFACTS_DIR = Path("artifacts")
PROCESSED_DATA_PATH = ARTIFACTS_DIR / "processed_data.joblib"

TARGET_COLUMN = "creditworthiness"
BASE_FEATURES = [
    "income",
    "debt_to_income_ratio",
    "payment_history",
    "credit_utilization",
    "loan_amount",
    "age",
]


def generate_synthetic_credit_data(
    n_samples: int = 2500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic credit scoring dataset."""
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(loc=39, scale=11.5, size=n_samples), 21, 75).round().astype(int)

    # Income scales modestly with age and follows a right-skewed log-normal distribution
    base_log_income = rng.normal(loc=10.85, scale=0.45, size=n_samples)
    age_income_boost = 0.008 * np.clip(age - 25, 0, 35)
    income = np.clip(np.exp(base_log_income + age_income_boost), 18000, 300000).round(2)

    debt_to_income_ratio = np.clip(rng.beta(a=2.3, b=4.5, size=n_samples) * 0.75, 0.03, 0.72).round(4)
    credit_utilization = np.clip(rng.beta(a=2.0, b=3.2, size=n_samples), 0.01, 0.99).round(4)

    # Payment history represented as on-time payment percentage (0 to 100)
    payment_history = np.clip(
        100.0 - rng.exponential(scale=8.5, size=n_samples) - 10.0 * credit_utilization,
        40.0,
        100.0,
    ).round(2)

    # Loan amount loosely related to income
    loan_amount = np.clip(
        income * rng.uniform(0.08, 0.65, size=n_samples) + rng.normal(0, 2500, size=n_samples),
        1000,
        120000,
    ).round(2)

    loan_to_income = loan_amount / income

    # Latent log-odds of creditworthiness (1 = good credit, 0 = default/high risk)
    high_risk_interaction = ((debt_to_income_ratio > 0.42) & (credit_utilization > 0.55)).astype(
        float
    )
    logit = (
        0.10
        + 0.11 * (payment_history - 85.0)
        + 1.05 * np.log1p(income / 50000.0)
        - 6.0 * (debt_to_income_ratio - 0.25)
        - 4.0 * (credit_utilization - 0.35)
        - 2.4 * (loan_to_income - 0.30)
        + 0.025 * (age - 35.0)
        - 1.6 * high_risk_interaction
        + rng.normal(0, 0.55, size=n_samples)
    )
    prob_creditworthy = 1.0 / (1.0 + np.exp(-logit))
    creditworthiness = rng.binomial(n=1, p=prob_creditworthy)

    df = pd.DataFrame(
        {
            "income": income,
            "debt_to_income_ratio": debt_to_income_ratio,
            "payment_history": payment_history,
            "credit_utilization": credit_utilization,
            "loan_amount": loan_amount,
            "age": age,
            "creditworthiness": creditworthiness,
        }
    )

    # Inject small realistic missingness (~2%) in two columns to exercise imputation
    for col in ("income", "credit_utilization"):
        missing_mask = rng.random(n_samples) < 0.02
        df.loc[missing_mask, col] = np.nan

    return df


def find_existing_csv(data_path: Path | None = None) -> Path | None:
    """Return an explicit CSV path if present, or discover a CSV in data/ or root."""
    if data_path is not None:
        return data_path if data_path.exists() else None

    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH

    if DATA_DIR.exists():
        csv_files = sorted(DATA_DIR.glob("*.csv"))
        if csv_files:
            return csv_files[0]

    root_csvs = sorted(Path(".").glob("*.csv"))
    if root_csvs:
        return root_csvs[0]

    return None


def load_or_generate_data(
    data_path: Path | None = None,
    n_samples: int = 2500,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Path, bool]:
    """Load an existing credit scoring CSV or generate and save a synthetic dataset."""
    existing_csv = find_existing_csv(data_path)
    if existing_csv is not None:
        df = pd.read_csv(existing_csv)
        return df, existing_csv, False

    target_path = data_path if data_path is not None else DEFAULT_DATA_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_credit_data(n_samples=n_samples, random_state=random_state)
    df.to_csv(target_path, index=False)
    return df, target_path, True


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific credit risk ratio features without mutating the input."""
    enriched = df.copy()
    if {"loan_amount", "income"}.issubset(enriched.columns):
        safe_income = enriched["income"].replace(0, np.nan)
        enriched["loan_to_income_ratio"] = enriched["loan_amount"] / safe_income
    return enriched


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [("num", numeric_pipeline, numeric_cols)]

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract readable feature names after ColumnTransformer transformation."""
    try:
        return [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    except Exception:
        return []


def preprocess_data(
    data_path: Path | None = None,
    target_col: str = TARGET_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict:
    """Load/generate dataset, engineer features, split, and fit preprocessing pipeline."""
    df, resolved_path, generated = load_or_generate_data(
        data_path=data_path, random_state=random_state
    )

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in {resolved_path}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[target_col]).copy()
    df_features = add_engineered_features(df)

    X = df_features.drop(columns=[target_col])
    y = df_features[target_col].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train_raw)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = get_feature_names(preprocessor)

    bundle = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "data_path": str(resolved_path),
        "generated": generated,
        "n_samples": len(df),
        "positive_rate": float(y.mean()),
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, PROCESSED_DATA_PATH)

    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess credit scoring dataset.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to an existing CSV dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of dataset to include in the test split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    args = parser.parse_args()

    bundle = preprocess_data(
        data_path=args.data_path,
        test_size=args.test_size,
        random_state=args.random_state,
        save_artifacts=True,
    )

    source_label = "Generated synthetic dataset" if bundle["generated"] else "Loaded existing dataset"
    print(f"{source_label}: {bundle['data_path']}")
    print(
        f"Total samples: {bundle['n_samples']} | "
        f"Creditworthy rate: {bundle['positive_rate']:.2%}"
    )
    print(
        f"Train shape: {bundle['X_train'].shape} | "
        f"Test shape: {bundle['X_test'].shape}"
    )
    print(f"Features ({len(bundle['feature_names'])}): {bundle['feature_names']}")
    print(f"Saved preprocessed artifacts to: {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    main()
