"""
classification.py
-----------------
Supervised classification task: predict a customer's Spending Tier
(Low / Medium / High) from demographic and transactional features.

Two algorithms are compared:
  1. Gaussian Naive Bayes
  2. Decision Tree (equivalent to ID3/C4.5 using scikit-learn's CART with
     entropy criterion, which closely mirrors C4.5 in practice)

Split: 75% training / 25% testing (stratified to preserve class balance).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import run_pipeline

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ["Age_Scaled", "Quantity_Scaled", "Price_per_Unit_Scaled", "Gender_Enc",
                "Cat_Beauty", "Cat_Clothing", "Cat_Electronics", "Month", "DayOfWeek"]
TARGET_COL = "Spending_Tier_Enc"
TARGET_NAMES = ["Low", "Medium", "High"]


# ---------------------------------------------------------------------------
# Data Preparation
# ---------------------------------------------------------------------------
def prepare_classification_data(df: pd.DataFrame):
    """Return X, y arrays with a 75/25 stratified train/test split."""
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Class distribution (train): {np.bincount(y_train)}")
    print(f"Class distribution (test) : {np.bincount(y_test)}")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Train Models
# ---------------------------------------------------------------------------
def train_naive_bayes(X_train, y_train) -> GaussianNB:
    """Train a Gaussian Naive Bayes classifier."""
    model = GaussianNB()
    model.fit(X_train, y_train)
    joblib.dump(model, os.path.join(MODEL_DIR, "naive_bayes.pkl"))
    print("Naive Bayes model saved.")
    return model


def train_decision_tree(X_train, y_train) -> DecisionTreeClassifier:
    """
    Train a Decision Tree using entropy criterion (C4.5-style information gain).
    max_depth is tuned to 6 to balance accuracy against overfitting.
    """
    model = DecisionTreeClassifier(criterion="entropy", max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, os.path.join(MODEL_DIR, "decision_tree.pkl"))
    print("Decision Tree model saved.")
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Compute accuracy, confusion matrix, and full classification report."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, output_dict=True)

    print(f"\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 60}")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=TARGET_NAMES)}")
    print(f"Confusion Matrix:\n{cm}")

    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_NAMES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12)
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    path = os.path.join(OUTPUT_DIR, f"cm_{safe_name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix plot saved -> {path}")

    return {
        "model_name": model_name,
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report,
        "y_pred": y_pred
    }


def cross_validate_model(model, X, y, model_name: str, cv: int = 5) -> float:
    """5-fold cross-validation for more robust performance estimate."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"{model_name} - {cv}-Fold CV Accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")
    return scores.mean()


# ---------------------------------------------------------------------------
# Decision Tree Text Rules
# ---------------------------------------------------------------------------
def print_tree_rules(model: DecisionTreeClassifier) -> None:
    """Print the top-level decision rules from the tree in text format."""
    rules = export_text(model, feature_names=FEATURE_COLS, max_depth=3)
    print("\nDecision Tree Rules (top 3 levels):\n")
    print(rules)


# ---------------------------------------------------------------------------
# Comparison Plot
# ---------------------------------------------------------------------------
def plot_model_comparison(results: list[dict]) -> None:
    """Bar chart comparing model accuracy scores."""
    names = [r["model_name"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, accs, color=["steelblue", "coral"], edgecolor="k", width=0.45)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Classification Model Accuracy Comparison")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Model comparison plot saved -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_classification(df: pd.DataFrame = None) -> dict:
    """
    Full classification pipeline.
    Returns a dict with trained models and evaluation results.
    """
    if df is None:
        df, _, _ = run_pipeline()

    print("\n" + "=" * 60)
    print("CLASSIFICATION ANALYSIS")
    print("=" * 60)

    X_train, X_test, y_train, y_test = prepare_classification_data(df)
    X_all = df[FEATURE_COLS].values
    y_all = df[TARGET_COL].values

    # Train
    nb_model = train_naive_bayes(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)

    # Evaluate
    nb_result = evaluate_model(nb_model, X_test, y_test, "Naive Bayes")
    dt_result = evaluate_model(dt_model, X_test, y_test, "Decision Tree (Entropy)")

    # Cross-validate
    print("\n--- Cross-Validation Results ---")
    cross_validate_model(nb_model, X_all, y_all, "Naive Bayes")
    cross_validate_model(dt_model, X_all, y_all, "Decision Tree")

    # Tree rules
    print_tree_rules(dt_model)

    # Comparison
    results = [nb_result, dt_result]
    plot_model_comparison(results)

    # Determine best model
    best = max(results, key=lambda r: r["accuracy"])
    print(f"\nBest Model: {best['model_name']}  (Accuracy: {best['accuracy']*100:.2f}%)")
    if best["model_name"] == "Naive Bayes":
        print("Justification: Naive Bayes achieved higher accuracy on the test set and "
              "performs well on smaller datasets with conditionally independent features.")
    else:
        print("Justification: The Decision Tree achieved higher accuracy and provides "
              "interpretable rules that are directly actionable for the business team.")

    return {
        "nb_model": nb_model,
        "dt_model": dt_model,
        "nb_result": nb_result,
        "dt_result": dt_result,
        "best_model": best["model_name"],
        "feature_cols": FEATURE_COLS,
        "target_names": TARGET_NAMES
    }


if __name__ == "__main__":
    run_classification()
