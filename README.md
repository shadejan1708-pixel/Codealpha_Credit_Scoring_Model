# Credit Scoring Model

A modular Python machine learning pipeline that predicts applicant creditworthiness (`1` = Creditworthy, `0` = High Risk) and compares **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers.

## Project Structure

```text
.
├── preprocess.py        # Loads an existing CSV or generates synthetic data, engineers features, and splits/scales data
├── train_models.py      # Trains Logistic Regression, Decision Tree, and Random Forest with 5-fold CV
├── evaluate.py          # Computes Accuracy, Precision, Recall, F1-Score, ROC-AUC, and saves comparison plots
├── requirements.txt     # Python package dependencies
├── .gitignore           # Ignored caches, virtual environments, and generated artifacts
└── README.md            # Project documentation
```

Generated during execution:
- `data/credit_data.csv` — Synthetic credit scoring dataset (created automatically if no CSV is present)
- `artifacts/processed_data.joblib` — Preprocessed train/test splits and fitted `ColumnTransformer`
- `artifacts/trained_models.joblib` — Trained scikit-learn models and cross-validation scores
- `outputs/metrics_comparison.csv` — Test-set evaluation metrics table
- `outputs/confusion_matrices.png` — Side-by-side confusion matrices for all three models
- `outputs/roc_curves.png` — Combined ROC curves with AUC scores

## Dataset Features

If no CSV exists in `data/` or the workspace root, `preprocess.py` generates 2,500 realistic applicant records containing:

| Feature | Description |
| --- | --- |
| `income` | Annual applicant income (USD) |
| `debt_to_income_ratio` | Monthly debt payments divided by gross monthly income |
| `payment_history` | On-time payment percentage (40.0–100.0) |
| `credit_utilization` | Ratio of revolving credit currently used (0.0–1.0) |
| `loan_amount` | Requested loan principal (USD) |
| `age` | Applicant age in years (21–75) |
| `loan_to_income_ratio` | Engineered feature: `loan_amount / income` |
| `creditworthiness` | Binary target (`1` = Creditworthy, `0` = Risky) |

Preprocessing handles missing values via median imputation (most-frequent + one-hot encoding for any categorical columns in custom CSVs) and standardizes numeric features inside a `ColumnTransformer` fitted strictly on the training split.

## Evaluation Metrics

`evaluate.py` evaluates each model on the stratified 20% test split using:

- **Accuracy**: Overall proportion of correct predictions.
- **Precision**: Share of predicted creditworthy applicants who are truly creditworthy (limits false approvals).
- **Recall**: Share of truly creditworthy applicants correctly identified (limits missed qualified applicants).
- **F1-Score**: Harmonic mean of Precision and Recall.
- **ROC-AUC**: Threshold-independent measure of ranking quality between creditworthy and high-risk applicants.

## Usage

Install dependencies (if not already installed):

```bash
pip install -r requirements.txt
```

Run the full pipeline sequentially:

```bash
python preprocess.py
python train_models.py
python evaluate.py
```

You can also pass a custom CSV dataset containing a `creditworthiness` target column:

```bash
python preprocess.py --data-path path/to/your_dataset.csv
python train_models.py --data-path path/to/your_dataset.csv
python evaluate.py
```
