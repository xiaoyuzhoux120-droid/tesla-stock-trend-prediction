"""
Tesla Stock Trend Prediction
============================

A machine-learning approach to predict the daily upward/downward movement
of Tesla (TSLA) stock using historical OHLCV data.

Models evaluated
----------------
    - Logistic Regression
    - Decision Tree
    - Random Forest (with hyper-parameter tuning via RandomizedSearchCV)
    - Support Vector Machine (SVC)

This script reproduces the analysis described in the accompanying paper
"Machine Learning Based Approach for Tesla's Stock Trend Prediction".

Methodology
-----------
    1. Load Tesla historical data (Date, Open, High, Low, Close, Volume).
    2. Label each day: 1 if next-day Close > next-day Open (upward move),
       else 0.
    3. Engineer 7-day lagged features for Open/High/Low/Close/Volume.
    4. Chronological 80/20 train-test split (no shuffling, to respect time).
    5. Train and evaluate the four models using classification reports,
       confusion matrices and ROC curves.

Usage
-----
    python src/predict_tesla.py                       # uses data/TSLA.csv
    python src/predict_tesla.py --data-path path.csv
    python src/predict_tesla.py --no-figures          # skip saving plots

Note: matplotlib uses the non-interactive "Agg" backend by default, so the
script runs headless and saves all figures to the `figures/` directory.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless-friendly: save figures instead of showing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "data", "TSLA.csv")
FIG_DIR = os.path.join(HERE, "..", "figures")

NUMERICAL_FEATURES = ["Open", "High", "Low", "Close", "Volume"]
LAG_DAYS = 7


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    print(data.info())
    print(data.head())
    return data


def add_label(data: pd.DataFrame) -> pd.DataFrame:
    """1 if next-day Close > next-day Open (upward move), else 0."""
    data["label"] = np.where(
        data["Close"].shift(-1) > data["Open"].shift(-1), 1, 0
    )
    data.dropna(inplace=True)
    return data


def add_lag_features(data: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    for lag in range(1, lag_days + 1):
        for feature in NUMERICAL_FEATURES:
            data[f"{feature}_lag{lag}"] = data[feature].shift(lag)
    data.dropna(inplace=True)
    return data


def lag_feature_columns(lag_days: int = LAG_DAYS):
    cols = []
    for lag in range(1, lag_days + 1):
        for feature in NUMERICAL_FEATURES:
            cols.append(f"{feature}_lag{lag}")
    return cols


# --------------------------------------------------------------------------- #
# Visualization (saved to figures/)
# --------------------------------------------------------------------------- #
def _save_or_show(name: str, save: bool) -> None:
    if save:
        os.makedirs(FIG_DIR, exist_ok=True)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, name), dpi=120)
        plt.close()
    else:
        plt.show()


def exploratory_analysis(data: pd.DataFrame, save: bool) -> None:
    for feature in NUMERICAL_FEATURES:
        plt.hist(data[feature], bins=30)
        plt.title(f"{feature} Distribution")
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        _save_or_show(f"dist_{feature}.png", save)

    sns.countplot(x="label", data=data)
    plt.title("label Distribution")
    _save_or_show("dist_label.png", save)

    data["date"] = pd.to_datetime(data["Date"])
    plt.plot(data["date"], data["Open"], label="Open")
    plt.plot(data["date"], data["High"], label="High")
    plt.plot(data["date"], data["Low"], label="Low")
    plt.plot(data["date"], data["Close"], label="Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title("Stock Price Trends")
    plt.legend()
    _save_or_show("price_trends.png", save)

    corr = data[NUMERICAL_FEATURES].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Matrix of Selected Features")
    _save_or_show("correlation_matrix.png", save)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _evaluate(name: str, model, X_test, y_test, save: bool) -> float:
    y_pred = model.predict(X_test)
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    _save_or_show(f"cm_{name.replace(' ', '_')}.png", save)

    y_score = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} ROC Curve")
    plt.legend(loc="lower right")
    _save_or_show(f"roc_{name.replace(' ', '_')}.png", save)
    return roc_auc


def fit_and_evaluate(name, model, X_train, X_test, y_train, y_test, save):
    model.fit(X_train, y_train)
    return _evaluate(name, model, X_test, y_test, save)


def evaluate_fitted(name, model, X_test, y_test, save):
    return _evaluate(name, model, X_test, y_test, save)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Tesla stock trend prediction")
    parser.add_argument(
        "--data-path", default=DEFAULT_DATA, help="Path to TSLA.csv"
    )
    parser.add_argument(
        "--no-figures", action="store_true", help="Do not save figures"
    )
    args = parser.parse_args()
    save = not args.no_figures

    data = load_data(args.data_path)
    data = add_label(data)
    data = add_lag_features(data, lag_days=LAG_DAYS)

    X = data[lag_feature_columns(LAG_DAYS)]
    y = data["label"]

    exploratory_analysis(data, save)

    # Chronological split (80% train) to respect time ordering.
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

    results = {}
    results["Logistic Regression"] = fit_and_evaluate(
        "Logistic Regression", LogisticRegression(),
        X_train, X_test, y_train, y_test, save,
    )
    results["Decision Tree"] = fit_and_evaluate(
        "Decision Tree", DecisionTreeClassifier(),
        X_train, X_test, y_train, y_test, save,
    )
    results["Random Forest"] = fit_and_evaluate(
        "Random Forest", RandomForestClassifier(),
        X_train, X_test, y_train, y_test, save,
    )

    # Tuned Random Forest via randomized hyper-parameter search.
    param_dist = {
        "n_estimators": np.arange(50, 300, 50),
        "max_depth": [None] + list(np.arange(10, 50, 10)),
        "min_samples_split": np.arange(2, 11),
        "min_samples_leaf": np.arange(1, 11),
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        rf, param_dist, n_iter=10, cv=5, random_state=RANDOM_STATE
    )
    search.fit(X_train, y_train)
    print("Best Parameters:", search.best_params_)
    print("Best CV Score:", search.best_score_)
    results["Random Forest (Tuned)"] = evaluate_fitted(
        "Random Forest (Tuned)", search, X_test, y_test, save
    )

    results["SVM"] = fit_and_evaluate(
        "SVM", SVC(probability=True),
        X_train, X_test, y_train, y_test, save,
    )

    print("\n=== Model AUC summary ===")
    for name, auc_val in results.items():
        print(f"{name}: AUC = {auc_val:.3f}")


if __name__ == "__main__":
    main()
