"""
model_validation.py
-------------------
Centralised model validation and evaluation summary.
Discusses validation strategies, performance comparison across all models,
known limitations, and potential improvements.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, learning_curve
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import run_pipeline

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Learning Curve
# ---------------------------------------------------------------------------
def plot_learning_curve(model, X, y, model_name: str, cv: int = 5) -> None:
    """
    Plot the learning curve to diagnose whether a model is underfitting
    or overfitting as the training set size increases.
    """
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring="accuracy",
        train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, label="Training Score", color="steelblue", linewidth=2)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color="steelblue")
    ax.plot(train_sizes, val_mean, label="Validation Score", color="coral", linewidth=2)
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color="coral")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Learning Curve - {model_name}")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    safe = model_name.lower().replace(" ", "_")
    path = os.path.join(OUTPUT_DIR, f"learning_curve_{safe}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Learning curve saved -> {path}")


# ---------------------------------------------------------------------------
# Summary Table
# ---------------------------------------------------------------------------
def print_model_summary(classification_results: dict, regression_metrics: dict) -> None:
    """Print a formatted summary table of all model performance metrics."""
    print("\n" + "=" * 70)
    print("MODEL VALIDATION SUMMARY")
    print("=" * 70)

    nb = classification_results["nb_result"]
    dt = classification_results["dt_result"]

    rows = [
        ["Naive Bayes", "Classification", f"{nb['accuracy']*100:.2f}%",
         f"{nb['report']['macro avg']['precision']:.4f}",
         f"{nb['report']['macro avg']['recall']:.4f}",
         f"{nb['report']['macro avg']['f1-score']:.4f}"],
        ["Decision Tree", "Classification", f"{dt['accuracy']*100:.2f}%",
         f"{dt['report']['macro avg']['precision']:.4f}",
         f"{dt['report']['macro avg']['recall']:.4f}",
         f"{dt['report']['macro avg']['f1-score']:.4f}"],
        ["Linear Regression", "Regression",
         f"R2={regression_metrics['r2']:.4f}",
         f"RMSE={regression_metrics['rmse']:.2f}", "-", "-"],
    ]

    headers = ["Model", "Task", "Accuracy/R2", "Precision/RMSE", "Recall", "F1"]
    col_widths = [max(len(str(r[i])) for r in rows + [headers]) + 2 for i in range(len(headers))]
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, col_widths)))

    print("\n" + "=" * 70)
    print("VALIDATION STRATEGY NOTES")
    print("=" * 70)
    print("""
Clustering (K-Means):
  Validated using the Elbow Method (WCSS vs K) to select optimal K.
  Cluster cohesion was assessed by inspecting within-cluster feature variance.
  No external label is available for clustering validation (unsupervised).

Classification (Naive Bayes & Decision Tree):
  Train/test split: 75% training / 25% testing with stratified sampling to
  preserve class proportion in both sets.
  5-fold cross-validation was performed to obtain a more reliable performance
  estimate and to detect potential overfitting.
  Evaluation metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix.

Regression (Linear Regression):
  Train/test split: 75% training / 25% testing.
  Evaluated using R-squared (variance explained), RMSE (error magnitude),
  and MAE (average absolute deviation).
  Residual plots were inspected for patterns indicating heteroscedasticity.

Association Rule Mining (Apriori):
  Validated by selecting rules with Lift > 1.0 to ensure positive associations.
  Support and Confidence thresholds were set to surface actionable patterns
  while filtering noise.
""")
    print("=" * 70)
    print("LIMITATIONS")
    print("=" * 70)
    print("""
1. Only three product categories exist in the dataset, which severely limits
   the depth of association rule mining. With more categories, richer rules
   would be discoverable.

2. Linear Regression assumes a linear relationship between features and the
   target. The strong relationship between Price_per_Unit and Total_Amount
   (Total = Price x Quantity) is arithmetic, which inflates R-squared.
   A model that excluded Price_per_Unit would be more informative as a
   genuine predictor.

3. The dataset contains no information on promotion responses, customer
   loyalty tier, or channel (online vs in-store), all of which would
   substantially improve classification and regression performance.

4. Temporal patterns (seasonality, trends) could not be fully exploited
   with only one year of data and no time-series modelling.
""")
    print("=" * 70)
    print("POTENTIAL IMPROVEMENTS")
    print("=" * 70)
    print("""
1. Collect richer data: loyalty tier, promotion response, browsing history,
   geographic region, and return rates.

2. Try ensemble classifiers (Random Forest, Gradient Boosting) for improved
   classification accuracy with automatic feature selection.

3. Use FP-Growth instead of Apriori for faster rule mining at scale when
   the product catalogue expands.

4. Apply polynomial or ridge regression to handle non-linearity and
   multicollinearity between features.

5. Incorporate time-series models (ARIMA, Prophet) for monthly sales
   forecasting once more historical data is available.

6. Implement hyperparameter tuning (GridSearchCV) for Decision Tree depth,
   and Naive Bayes variance smoothing.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_validation(classification_results: dict = None, regression_metrics: dict = None,
                   df: pd.DataFrame = None) -> None:
    """
    Run learning curves and print the validation summary.
    Requires classification_results and regression_metrics from prior runs.
    """
    if df is None:
        df, _, _ = run_pipeline()

    X = df[["Age_Scaled", "Quantity_Scaled", "Price_per_Unit_Scaled", "Gender_Enc",
            "Cat_Beauty", "Cat_Clothing", "Cat_Electronics", "Month", "DayOfWeek"]].values
    y = df["Spending_Tier_Enc"].values

    if classification_results is not None:
        print("\n" + "=" * 60)
        print("MODEL VALIDATION")
        print("=" * 60)
        plot_learning_curve(classification_results["nb_model"], X, y, "Naive Bayes")
        plot_learning_curve(classification_results["dt_model"], X, y, "Decision Tree")

    if classification_results is not None and regression_metrics is not None:
        print_model_summary(classification_results, regression_metrics)


if __name__ == "__main__":
    # When run standalone, import and run all analyses first
    from clustering import run_clustering
    from classification import run_classification
    from regression import run_regression

    df, encoders, scaler = run_pipeline()
    run_clustering(df)
    clf_results = run_classification(df)
    reg_results = run_regression(df)
    run_validation(clf_results, reg_results, df)
