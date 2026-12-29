"""Reproducible, leak-free Heart Disease Prediction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "heart.csv"

FEATURE_COLS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load heart.csv safely (handles UTF-8 BOM) and drop exact duplicate rows."""
    df = pd.read_csv(path, encoding="utf-8-sig").dropna()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    print(f"Loaded {len(df)} unique records (removed {removed} duplicate row(s)).")
    return df


def build_pipeline(c_value: float = 1.0) -> Pipeline:
    """Standardize features inside the pipeline to avoid data leakage."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_value, max_iter=1000, random_state=42)),
        ]
    )


def evaluate_model(threshold: float = 0.50, c_value: float = 1.0) -> None:
    df = load_dataset()
    X = df[FEATURE_COLS]
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pipeline = build_pipeline(c_value=c_value)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    cv_acc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    print("\n=== 5-Fold Stratified Cross-Validation (Train Split) ===")
    print(f"ROC-AUC : {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
    print(f"Accuracy: {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")

    print(f"\n=== Hold-Out Test Metrics (threshold = {threshold:.2f}) ===")
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, preds, zero_division=0):.4f}")
    print(f"F1 Score : {f1_score(y_test, preds, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, probs):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))
    print(
        "\nClassification Report:\n",
        classification_report(
            y_test, preds, target_names=["No Disease (0)", "Heart Disease (1)"]
        ),
    )

    # Top standardized coefficients (comparable log-odds effect sizes)
    coefs = pipeline.named_steps["clf"].coef_[0]
    weights = (
        pd.DataFrame({"feature": FEATURE_COLS, "coef": coefs})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
    )
    print("=== Standardized Logistic Coefficients ===")
    print(weights.to_string(index=False))

    # Example single-patient prediction using a DataFrame (avoids sklearn warnings)
    sample = pd.DataFrame(
        [
            {
                "age": 62,
                "sex": 0,
                "cp": 0,
                "trestbps": 140,
                "chol": 268,
                "fbs": 0,
                "restecg": 0,
                "thalach": 160,
                "exang": 0,
                "oldpeak": 3.6,
                "slope": 0,
                "ca": 2,
                "thal": 2,
            }
        ]
    )
    prob = float(pipeline.predict_proba(sample)[0, 1])
    label = "Elevated Risk (1)" if prob >= threshold else "Lower Risk (0)"
    print(f"\nSample patient prediction: {label} (probability = {prob:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Heart Disease Logistic Regression model."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Classification probability threshold (default: 0.50).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Inverse L2 regularization strength C (default: 1.0).",
    )
    args = parser.parse_args()
    evaluate_model(threshold=args.threshold, c_value=args.c)


if __name__ == "__main__":
    main()
