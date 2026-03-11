"""
run_analysis.py
---------------
Master script that runs the complete data mining pipeline in sequence:
  1. Data Preprocessing
  2. Clustering Analysis (K-Means)
  3. Classification Analysis (Naive Bayes + Decision Tree)
  4. Association Rule Mining (Apriori)
  5. Regression Analysis (Linear Regression)
  6. Model Validation

All outputs (plots, model files) are saved to the outputs/ and models/ directories.
"""

import os
import sys
import pandas as pd

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import run_pipeline, load_data
from clustering import run_clustering
from classification import run_classification
from association_rules import run_association_mining
from regression import run_regression
from model_validation import run_validation

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "retail_sales_dataset.csv")


def main():
    print("\n" + "#" * 60)
    print("#  RETAIL DATA MINING - COMPLETE ANALYSIS PIPELINE")
    print("#" * 60)

    # --- 1. Preprocessing ---
    df, encoders, scaler = run_pipeline(DATA_PATH)

    # --- 2. Clustering ---
    km_model, cluster_labels, optimal_k = run_clustering(df)

    # --- 3. Classification ---
    clf_results = run_classification(df)

    # --- 4. Association Rule Mining (needs raw data for Customer_ID) ---
    raw_df = load_data(DATA_PATH)
    assoc_results = run_association_mining(raw_df)

    # --- 5. Regression ---
    reg_results = run_regression(df)

    # --- 6. Validation ---
    run_validation(clf_results, reg_results, df)

    print("\n" + "#" * 60)
    print("#  PIPELINE COMPLETE - All outputs saved to outputs/ and models/")
    print("#" * 60)


if __name__ == "__main__":
    main()
