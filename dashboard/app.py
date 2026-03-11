"""
dashboard/app.py
----------------
Real-time Streamlit dashboard for the Retail Data Mining project.

Features:
  - Dataset overview and statistics
  - Clustering visualization (K-Means)
  - Classification predictions with model selection
  - Association rules table
  - Regression predictions
  - Upload new data rows and re-train on augmented data
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import io

# Add src to path
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
sys.path.insert(0, SRC_DIR)

from preprocessing import run_pipeline, load_data
from clustering import run_clustering, CLUSTER_FEATURES, _cluster_labels
from classification import run_classification, FEATURE_COLS as CLF_FEATURES, TARGET_NAMES
from association_rules import run_association_mining
from regression import run_regression, FEATURE_COLS as REG_FEATURES

st.set_page_config(
    page_title="Retail Data Mining Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = os.path.join(DATA_DIR, "retail_sales_dataset.csv")
EXPECTED_CANONICAL_COLUMNS = [
    "Transaction_ID", "Date", "Customer_ID", "Gender", "Age",
    "Product_Category", "Quantity", "Price_per_Unit", "Total_Amount"
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_preprocess(path: str):
    df, encoders, scaler = run_pipeline(path)
    raw_df = load_data(path)
    return df, encoders, scaler, raw_df


@st.cache_resource(show_spinner=False)
def get_clustering(df):
    km, labels, k = run_clustering(df)
    return km, labels, k


@st.cache_resource(show_spinner=False)
def get_classification(df):
    return run_classification(df)


@st.cache_resource(show_spinner=False)
def get_association(raw_df):
    return run_association_mining(raw_df)


@st.cache_resource(show_spinner=False)
def get_regression(df):
    return run_regression(df)


def show_output_image(filename: str, caption: str = "") -> None:
    path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_column_width=True)
    else:
        st.info(f"Chart not found: {filename}. Run the full analysis pipeline first.")


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize incoming column names to the underscore naming convention."""
    out = df.copy()
    out.columns = [c.strip().replace(" ", "_") for c in out.columns]
    return out


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Retail Data Mining")
st.sidebar.markdown("**Navigation**")

sections = [
    "Overview",
    "Dataset Statistics",
    "Clustering Analysis",
    "Classification Analysis",
    "Association Rule Mining",
    "Regression Analysis",
    "Upload New Data",
]
section = st.sidebar.radio("Go to", sections)
st.sidebar.markdown("---")
st.sidebar.caption("Data Mining Final Project")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with st.spinner("Loading and preprocessing data..."):
    try:
        df, encoders, scaler, raw_df = load_and_preprocess(DATA_PATH)
        raw_df = canonicalize_columns(raw_df)
        data_loaded = True
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        data_loaded = False

if not data_loaded:
    st.stop()


# ===========================================================================
# Section: Overview
# ===========================================================================
if section == "Overview":
    st.title("Retail Data Mining Dashboard")
    st.markdown("""
This dashboard presents the complete data mining analysis of a retail sales dataset
containing 1,000 transactions. The analysis covers:

- **K-Means Clustering** to segment customers by behavior
- **Naive Bayes and Decision Tree Classification** to predict spending tiers
- **Apriori Association Rule Mining** to discover co-purchase patterns
- **Linear Regression** to predict total transaction value
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{len(raw_df):,}")
    col2.metric("Unique Customers", f"{raw_df['Customer_ID'].nunique():,}")
    col3.metric("Product Categories", f"{raw_df['Product_Category'].nunique()}")
    col4.metric("Date Range", f"{raw_df['Date'].min()[:7]} - {raw_df['Date'].max()[:7]}")

    st.markdown("---")
    st.subheader("Quick Snapshot")
    st.dataframe(raw_df.head(10), use_container_width=True)


# ===========================================================================
# Section: Dataset Statistics
# ===========================================================================
elif section == "Dataset Statistics":
    st.title("Dataset Statistics")

    st.subheader("Summary Statistics")
    st.dataframe(raw_df.describe(include="all").round(2), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Spending by Product Category")
        fig, ax = plt.subplots(figsize=(6, 4))
        cat_spend = raw_df.groupby("Product_Category")["Total_Amount"].mean().sort_values()
        cat_spend.plot(kind="barh", ax=ax, color="steelblue", edgecolor="k")
        ax.set_xlabel("Average Total Amount")
        ax.set_title("Average Spend per Category")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Gender Distribution")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        raw_df["Gender"].value_counts().plot(
            kind="pie", ax=ax2, autopct="%1.1f%%",
            colors=["steelblue", "coral"], startangle=90
        )
        ax2.set_ylabel("")
        ax2.set_title("Transactions by Gender")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Age Distribution")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.hist(raw_df["Age"], bins=20, color="steelblue", edgecolor="k", alpha=0.8)
        ax3.set_xlabel("Age")
        ax3.set_ylabel("Count")
        ax3.set_title("Customer Age Distribution")
        ax3.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    with col4:
        st.subheader("Total Amount Distribution")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.hist(raw_df["Total_Amount"], bins=30, color="coral", edgecolor="k", alpha=0.8)
        ax4.set_xlabel("Total Amount")
        ax4.set_ylabel("Count")
        ax4.set_title("Transaction Spend Distribution")
        ax4.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

    st.subheader("Correlation Heatmap (Numeric Features)")
    num_cols = raw_df.select_dtypes(include=[np.number]).columns
    fig5, ax5 = plt.subplots(figsize=(7, 5))
    sns.heatmap(raw_df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax5)
    ax5.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close()


# ===========================================================================
# Section: Clustering
# ===========================================================================
elif section == "Clustering Analysis":
    st.title("Clustering Analysis - K-Means")

    with st.spinner("Running K-Means clustering..."):
        km, labels, k = get_clustering(df)

    st.success(f"K-Means trained with K={k}")

    col1, col2 = st.columns(2)
    with col1:
        show_output_image("elbow_plot.png", "Elbow Method - Optimal K")
    with col2:
        show_output_image("cluster_pca_scatter.png", "Cluster PCA Projection")

    col3, col4 = st.columns(2)
    with col3:
        show_output_image("cluster_age_spending.png", "Age vs Total Amount by Cluster")
    with col4:
        show_output_image("cluster_sizes.png", "Customer Count per Cluster")

    st.subheader("Cluster Profiles")
    df_vis = df.copy()
    df_vis["Cluster"] = labels
    cluster_names = _cluster_labels(k)
    df_vis["Cluster_Name"] = df_vis["Cluster"].map({i: cluster_names[i] for i in range(k)})
    profile = df_vis.groupby("Cluster_Name")[["Age", "Quantity", "Price_per_Unit", "Total_Amount"]].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    st.subheader("Business Recommendations")
    st.markdown("""
- **High-Value Customers**: Offer loyalty rewards, premium bundles, and early access to new products.
- **Mid-Tier Customers**: Cross-sell complementary products; use targeted discount offers to upsell.
- **Budget Buyers**: Promote entry-level products, flash sales, and value bundles to increase basket size.
    """)


# ===========================================================================
# Section: Classification
# ===========================================================================
elif section == "Classification Analysis":
    st.title("Classification Analysis - Spending Tier Prediction")

    with st.spinner("Training classifiers..."):
        clf = get_classification(df)

    nb_acc = clf["nb_result"]["accuracy"]
    dt_acc = clf["dt_result"]["accuracy"]

    col1, col2 = st.columns(2)
    col1.metric("Naive Bayes Accuracy", f"{nb_acc*100:.2f}%")
    col2.metric("Decision Tree Accuracy", f"{dt_acc*100:.2f}%")
    st.info(f"Best Model: **{clf['best_model']}**")

    col3, col4 = st.columns(2)
    with col3:
        show_output_image("cm_naive_bayes.png", "Naive Bayes Confusion Matrix")
    with col4:
        show_output_image("cm_decision_tree_(entropy).png", "Decision Tree Confusion Matrix")

    show_output_image("model_comparison.png", "Model Accuracy Comparison")

    st.subheader("Predict Spending Tier for a New Customer")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Age", 18, 70, 35)
        quantity = c2.slider("Quantity", 1, 10, 2)
        price = c3.number_input("Price per Unit", 10.0, 1000.0, 100.0)
        gender = st.selectbox("Gender", ["Female", "Male"])
        category = st.selectbox("Product Category", ["Beauty", "Clothing", "Electronics"])
        submitted = st.form_submit_button("Predict")

    if submitted:
        gender_enc = 1 if gender == "Male" else 0
        cat_beauty = 1 if category == "Beauty" else 0
        cat_clothing = 1 if category == "Clothing" else 0
        cat_electronics = 1 if category == "Electronics" else 0

        # Scale age, quantity, price using the same scaler logic (min-max from training)
        age_min, age_max = df["Age"].min(), df["Age"].max()
        qty_min, qty_max = df["Quantity"].min(), df["Quantity"].max()
        price_min, price_max = df["Price_per_Unit"].min(), df["Price_per_Unit"].max()

        age_sc = (age - age_min) / (age_max - age_min)
        qty_sc = (quantity - qty_min) / (qty_max - qty_min)
        price_sc = (price - price_min) / (price_max - price_min)

        X_new = np.array([[age_sc, qty_sc, price_sc, gender_enc,
                           cat_beauty, cat_clothing, cat_electronics, 6, 2]])

        model_choice = clf["nb_model"] if clf["best_model"] == "Naive Bayes" else clf["dt_model"]
        prediction = model_choice.predict(X_new)[0]
        tier = TARGET_NAMES[prediction]
        proba = model_choice.predict_proba(X_new)[0]

        st.success(f"Predicted Spending Tier: **{tier}**")
        proba_df = pd.DataFrame({"Tier": TARGET_NAMES, "Probability": proba}).sort_values("Probability", ascending=False)
        st.bar_chart(proba_df.set_index("Tier"))


# ===========================================================================
# Section: Association Rules
# ===========================================================================
elif section == "Association Rule Mining":
    st.title("Association Rule Mining - Apriori")

    with st.spinner("Running Apriori..."):
        assoc = get_association(raw_df)

    if not assoc["rules"].empty:
        top_rules = assoc["top_rules"].copy()

        st.subheader("Top Association Rules (by Lift)")
        display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
        st.dataframe(top_rules[display_cols].round(4), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            show_output_image("association_scatter.png", "Support vs Confidence (coloured by Lift)")
        with col2:
            show_output_image("frequent_itemsets_support.png", "Frequent Itemsets Support")

        st.subheader("Business Recommendations")
        st.markdown("""
- **Product Bundling**: Package frequently co-purchased categories together for a small discount.
- **Recommendation Engine**: Use high-lift rules to power "Customers also bought" widgets online.
- **Cross-Promotion**: Feature paired categories prominently in email newsletters and push notifications.
- **Store Layout**: Place co-purchased categories in adjacent aisles to encourage impulse buys.
        """)
    else:
        st.warning("No association rules were generated. The dataset may need more product category diversity.")


# ===========================================================================
# Section: Regression
# ===========================================================================
elif section == "Regression Analysis":
    st.title("Regression Analysis - Predicting Total Amount")

    with st.spinner("Training regression model..."):
        reg = get_regression(df)

    col1, col2, col3 = st.columns(3)
    col1.metric("R-Squared", f"{reg['r2']:.4f}")
    col2.metric("RMSE", f"{reg['rmse']:.2f}")
    col3.metric("MAE", f"{reg['mae']:.2f}")

    st.code(reg["equation"], language="text")

    col4, col5 = st.columns(2)
    with col4:
        show_output_image("regression_actual_vs_predicted.png", "Actual vs Predicted")
    with col5:
        show_output_image("regression_residuals.png", "Residual Analysis")

    show_output_image("regression_coefficients.png", "Feature Importance (|Coefficient|)")

    st.subheader("Predict Transaction Total for a New Row")
    with st.form("reg_form"):
        c1, c2, c3 = st.columns(3)
        r_age = c1.slider("Age", 18, 70, 35)
        r_qty = c2.slider("Quantity", 1, 10, 2)
        r_price = c3.number_input("Price per Unit", 10.0, 1000.0, 200.0)
        r_gender = st.selectbox("Gender", ["Female", "Male"])
        r_cat = st.selectbox("Product Category", ["Beauty", "Clothing", "Electronics"])
        reg_submitted = st.form_submit_button("Predict Total Amount")

    if reg_submitted:
        g_enc = 1 if r_gender == "Male" else 0
        cb = 1 if r_cat == "Beauty" else 0
        cc = 1 if r_cat == "Clothing" else 0
        ce = 1 if r_cat == "Electronics" else 0
        X_reg = np.array([[r_age, r_qty, r_price, g_enc, cb, cc, ce]])
        predicted = reg["model"].predict(X_reg)[0]
        st.success(f"Predicted Total Amount: **{predicted:.2f}**")


# ===========================================================================
# Section: Upload New Data
# ===========================================================================
elif section == "Upload New Data":
    st.title("Upload New Data and Re-Train Models")

    st.markdown("""
Upload a CSV file with additional transaction rows in the same format as the original dataset.
The system will append the new data, re-preprocess it, and re-train all models.
    """)
    st.info("Expected columns: Transaction ID, Date, Customer ID, Gender, Age, Product Category, Quantity, Price per Unit, Total Amount")

    uploaded = st.file_uploader("Upload new transaction CSV", type=["csv"])

    if uploaded is not None:
        new_df = canonicalize_columns(pd.read_csv(uploaded))
        st.subheader("Uploaded Data Preview")
        st.dataframe(new_df.head(), use_container_width=True)
        st.write(f"New rows: {len(new_df)}")

        if st.button("Append and Re-Train All Models"):
            with st.spinner("Merging data and re-training..."):
                try:
                    # Load original + append
                    original = canonicalize_columns(pd.read_csv(DATA_PATH))
                    missing_cols = [c for c in EXPECTED_CANONICAL_COLUMNS if c not in new_df.columns]
                    if missing_cols:
                        st.error(
                            "Uploaded CSV is missing required columns: "
                            + ", ".join(missing_cols)
                        )
                        st.stop()
                    combined = pd.concat([original, new_df], ignore_index=True)
                    temp_path = os.path.join(DATA_DIR, "retail_sales_combined.csv")
                    combined.to_csv(temp_path, index=False)

                    # Clear cache so models re-train on new data
                    st.cache_data.clear()
                    st.cache_resource.clear()

                    df_new, encoders_new, scaler_new, raw_new = load_and_preprocess(temp_path)
                    km_new, labels_new, k_new = get_clustering(df_new)
                    clf_new = get_classification(df_new)
                    reg_new = get_regression(df_new)

                    st.success(f"Models re-trained on {len(combined)} rows (original + {len(new_df)} new).")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Naive Bayes Accuracy", f"{clf_new['nb_result']['accuracy']*100:.2f}%")
                    col2.metric("Decision Tree Accuracy", f"{clf_new['dt_result']['accuracy']*100:.2f}%")
                    col3.metric("Regression R2", f"{reg_new['r2']:.4f}")

                except Exception as e:
                    st.error(f"Re-training failed: {e}")
    else:
        st.markdown("---")
        st.subheader("Manual Row Entry")
        st.markdown("Add a single transaction row manually:")
        with st.form("manual_entry"):
            c1, c2, c3, c4 = st.columns(4)
            m_age = c1.number_input("Age", 18, 80, 30)
            m_qty = c2.number_input("Quantity", 1, 20, 1)
            m_price = c3.number_input("Price per Unit", 10.0, 5000.0, 100.0)
            m_gender = c4.selectbox("Gender", ["Male", "Female"])
            m_cat = st.selectbox("Product Category", ["Beauty", "Clothing", "Electronics"])
            add_row = st.form_submit_button("Add Row and Predict")

        if add_row:
            g_enc = 1 if m_gender == "Male" else 0
            cb = 1 if m_cat == "Beauty" else 0
            cc = 1 if m_cat == "Clothing" else 0
            ce = 1 if m_cat == "Electronics" else 0

            # Classification prediction
            age_sc = (m_age - df["Age"].min()) / (df["Age"].max() - df["Age"].min())
            qty_sc = (m_qty - df["Quantity"].min()) / (df["Quantity"].max() - df["Quantity"].min())
            price_sc = (m_price - df["Price_per_Unit"].min()) / (df["Price_per_Unit"].max() - df["Price_per_Unit"].min())
            X_clf = np.array([[age_sc, qty_sc, price_sc, g_enc, cb, cc, ce, 6, 2]])

            clf = get_classification(df)
            reg = get_regression(df)
            best_model = clf["nb_model"] if clf["best_model"] == "Naive Bayes" else clf["dt_model"]

            tier_pred = TARGET_NAMES[best_model.predict(X_clf)[0]]
            total_pred = reg["model"].predict(np.array([[m_age, m_qty, m_price, g_enc, cb, cc, ce]]))[0]

            st.success(f"Predicted Spending Tier: **{tier_pred}**")
            st.success(f"Predicted Total Amount: **{total_pred:.2f}**")
