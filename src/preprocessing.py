"""
preprocessing.py
----------------
Handles all data loading, cleaning, encoding, and normalization steps
for the retail sales dataset. Each step is documented with the reasoning
behind the decision.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import os


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "retail_sales_dataset.csv")


# ---------------------------------------------------------------------------
# Step 1: Load
# ---------------------------------------------------------------------------
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the retail CSV file into a DataFrame."""
    df = pd.read_csv(path)
    # Standardize column names: strip whitespace, replace spaces with underscores
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Step 2: Inspect
# ---------------------------------------------------------------------------
def inspect_data(df: pd.DataFrame) -> None:
    """Print shape, dtypes, missing value counts, and summary statistics."""
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"Shape          : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\nColumn dtypes:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nDuplicate rows : {df.duplicated().sum()}")
    print(f"\nSummary statistics:\n{df.describe(include='all').to_string()}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Step 3: Clean
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleaning decisions:
    - Parse Date column to datetime so it can be used for time-based features.
    - Drop duplicate rows to prevent bias in model training.
    - Drop Transaction_ID and Customer_ID: these are identifiers, not features.
    - No missing values were found in the original dataset, but the check is
      included for robustness should new data contain nulls.
    """
    df = df.copy()

    # Parse date
    df["Date"] = pd.to_datetime(df["Date"])

    # Extract useful time features before dropping Date
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek  # 0=Monday, 6=Sunday

    # Drop identifier columns and raw date
    df.drop(columns=["Transaction_ID", "Customer_ID", "Date"], inplace=True)

    # Drop duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    after = len(df)
    if before != after:
        print(f"Removed {before - after} duplicate rows.")

    # Handle missing values (fill numeric with median, categorical with mode)
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
            print(f"Filled missing numeric values in '{col}' with median.")

    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"Filled missing categorical values in '{col}' with mode.")

    return df


# ---------------------------------------------------------------------------
# Step 4: Discretize
# ---------------------------------------------------------------------------
def discretize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Discretization decisions:
    - Age is binned into four life-stage groups (Teen/Young Adult/Adult/Senior).
      This reduces the influence of fine-grained age differences and helps the
      classifier interpret customer segments more clearly.
    - Total_Amount is binned into Low / Medium / High spending tiers.
      This creates the classification target variable used in Section 3.
    """
    df = df.copy()

    # Age bins
    age_bins = [0, 20, 35, 55, 100]
    age_labels = ["Teen", "Young_Adult", "Adult", "Senior"]
    df["Age_Group"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels, right=False)

    # Spending tier (classification target)
    spending_quantiles = df["Total_Amount"].quantile([0.33, 0.67])
    low_thresh = spending_quantiles[0.33]
    high_thresh = spending_quantiles[0.67]

    def spending_label(val):
        if val <= low_thresh:
            return "Low"
        elif val <= high_thresh:
            return "Medium"
        else:
            return "High"

    df["Spending_Tier"] = df["Total_Amount"].apply(spending_label)
    print(f"Spending tier thresholds  ->  Low <= {low_thresh:.2f}, Medium <= {high_thresh:.2f}, High > {high_thresh:.2f}")

    return df


# ---------------------------------------------------------------------------
# Step 5: Encode
# ---------------------------------------------------------------------------
def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Encoding decisions:
    - Gender: binary label encoding (Male=1, Female=0) since there are only
      two values and ordinal relationship is not implied here.
    - Product_Category: one-hot encoding to avoid imposing an artificial order
      across the three unordered categories (Beauty, Clothing, Electronics).
    - Age_Group and Spending_Tier are kept as strings for labeling; numeric
      versions are created where required by models.
    Returns the encoded DataFrame and a dict of LabelEncoders for inverse
    transformation when needed.
    """
    df = df.copy()
    encoders = {}

    # Gender -> binary
    le_gender = LabelEncoder()
    df["Gender_Enc"] = le_gender.fit_transform(df["Gender"])
    encoders["Gender"] = le_gender

    # Product_Category -> one-hot
    dummies = pd.get_dummies(df["Product_Category"], prefix="Cat", drop_first=False)
    df = pd.concat([df, dummies], axis=1)

    # Spending_Tier -> ordinal int for regression/classification
    tier_map = {"Low": 0, "Medium": 1, "High": 2}
    df["Spending_Tier_Enc"] = df["Spending_Tier"].map(tier_map)

    # Age_Group -> ordinal int
    age_map = {"Teen": 0, "Young_Adult": 1, "Adult": 2, "Senior": 3}
    df["Age_Group_Enc"] = df["Age_Group"].map(age_map)

    return df, encoders


# ---------------------------------------------------------------------------
# Step 6: Normalize
# ---------------------------------------------------------------------------
def normalize_features(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Min-Max scaling is applied to the specified numeric columns.
    Decision: Min-Max is preferred over Z-score here because K-Means uses
    Euclidean distance and benefits from all features being on a [0,1] scale
    rather than assuming a normal distribution.
    """
    df = df.copy()
    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(df[cols])
    scaled_df = pd.DataFrame(scaled_values, columns=[f"{c}_Scaled" for c in cols], index=df.index)
    df = pd.concat([df, scaled_df], axis=1)
    return df, scaler


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def run_pipeline(path: str = DATA_PATH) -> tuple[pd.DataFrame, dict, MinMaxScaler]:
    """
    Execute the full preprocessing pipeline and return:
      - cleaned, encoded, normalized DataFrame
      - dict of LabelEncoders
      - fitted MinMaxScaler
    """
    df = load_data(path)
    inspect_data(df)
    df = clean_data(df)
    df = discretize_features(df)
    df, encoders = encode_features(df)
    scale_cols = ["Age", "Quantity", "Price_per_Unit", "Total_Amount"]
    df, scaler = normalize_features(df, scale_cols)
    print("\nPreprocessing complete.")
    print(f"Final dataset shape: {df.shape}")
    return df, encoders, scaler


if __name__ == "__main__":
    df, encoders, scaler = run_pipeline()
    print(df.head())
