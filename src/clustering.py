"""
clustering.py
-------------
K-Means clustering analysis on the retail dataset.
Uses the Elbow Method to select the optimal K, trains the final model,
visualizes results, and interprets each cluster from a business standpoint.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import run_pipeline

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CLUSTER_FEATURES = ["Age_Scaled", "Quantity_Scaled", "Total_Amount_Scaled"]


# ---------------------------------------------------------------------------
# Elbow Method
# ---------------------------------------------------------------------------
def elbow_method(X: np.ndarray, k_range: range = range(1, 11)) -> int:
    """
    Compute WCSS (Within-Cluster Sum of Squares) for a range of K values.
    The elbow point is estimated using the maximum curvature heuristic.
    Returns the suggested optimal K.
    """
    wcss = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km.fit(X)
        wcss.append(km.inertia_)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), wcss, marker="o", linewidth=2, color="steelblue")
    ax.set_title("Elbow Method - Optimal Number of Clusters", fontsize=14)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS (Inertia)")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "elbow_plot.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Elbow plot saved -> {path}")

    # Simple elbow detection: find index of maximum second derivative
    wcss_arr = np.array(wcss)
    deltas = np.diff(wcss_arr)
    second_diff = np.diff(deltas)
    elbow_k = int(k_range[np.argmax(np.abs(second_diff)) + 2])
    print(f"Suggested optimal K from elbow heuristic: {elbow_k}")
    return elbow_k


# ---------------------------------------------------------------------------
# Train K-Means
# ---------------------------------------------------------------------------
def train_kmeans(X: np.ndarray, k: int) -> KMeans:
    """Fit a K-Means model with k-means++ initialisation."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=500, random_state=42)
    km.fit(X)
    print(f"K-Means trained with K={k}  |  Inertia: {km.inertia_:.4f}")
    model_path = os.path.join(MODEL_DIR, "kmeans_model.pkl")
    joblib.dump(km, model_path)
    print(f"Model saved -> {model_path}")
    return km


# ---------------------------------------------------------------------------
# Visualize Clusters
# ---------------------------------------------------------------------------
def visualize_clusters(X: np.ndarray, labels: np.ndarray, k: int) -> None:
    """
    Reduce features to 2D using PCA for scatter plot visualization.
    Also plot pairwise feature scatter plots coloured by cluster.
    """
    # PCA scatter
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_

    palette = sns.color_palette("Set1", k)
    cluster_names = _cluster_labels(k)

    fig, ax = plt.subplots(figsize=(9, 6))
    for c in range(k):
        mask = labels == c
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            color=palette[c], label=cluster_names[c], alpha=0.7, edgecolors="k", linewidths=0.3, s=60
        )
    ax.set_title(
        f"K-Means Clusters (K={k}) - PCA Projection\n"
        f"PC1: {explained[0]*100:.1f}%  PC2: {explained[1]*100:.1f}% variance explained",
        fontsize=13
    )
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(title="Cluster")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_pca_scatter.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"PCA cluster scatter saved -> {path}")

    # Feature pair plot (Age vs Total_Amount coloured by cluster)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for c in range(k):
        mask = labels == c
        ax2.scatter(X[mask, 0], X[mask, 2], color=palette[c], label=cluster_names[c],
                    alpha=0.7, edgecolors="k", linewidths=0.3, s=60)
    ax2.set_xlabel("Age (Scaled)")
    ax2.set_ylabel("Total Amount (Scaled)")
    ax2.set_title("Clusters: Age vs Total Amount (Scaled)")
    ax2.legend(title="Cluster")
    ax2.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "cluster_age_spending.png")
    fig2.savefig(path2, dpi=150)
    plt.close(fig2)
    print(f"Age vs Spending cluster plot saved -> {path2}")


# ---------------------------------------------------------------------------
# Cluster Profile Summary
# ---------------------------------------------------------------------------
def cluster_profile(df: pd.DataFrame, labels: np.ndarray, k: int) -> pd.DataFrame:
    """Compute mean values of raw features per cluster and print interpretations."""
    df = df.copy()
    df["Cluster"] = labels
    cluster_names = _cluster_labels(k)
    df["Cluster_Name"] = df["Cluster"].map({i: cluster_names[i] for i in range(k)})

    profile_cols = ["Age", "Quantity", "Price_per_Unit", "Total_Amount", "Cluster_Name"]
    profile = df[profile_cols].groupby("Cluster_Name").mean().round(2)

    print("\n" + "=" * 60)
    print("CLUSTER PROFILES (mean values of raw features)")
    print("=" * 60)
    print(profile.to_string())
    print("=" * 60)

    _print_interpretations(profile, k)

    # Bar chart of cluster sizes
    sizes = df["Cluster_Name"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    sizes.plot(kind="bar", ax=ax, color=sns.color_palette("Set1", k), edgecolor="k")
    ax.set_title("Customer Count per Cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Customers")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_sizes.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Cluster size chart saved -> {path}")

    return profile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cluster_labels(k: int) -> dict:
    """Return human-readable cluster names based on K."""
    if k == 3:
        return {0: "Cluster_0_Budget_Buyers", 1: "Cluster_1_Mid_Tier_Customers", 2: "Cluster_2_High_Value_Customers"}
    elif k == 4:
        return {
            0: "Cluster_0_Budget_Buyers",
            1: "Cluster_1_Young_Occasional",
            2: "Cluster_2_Mid_Tier_Customers",
            3: "Cluster_3_High_Value_Customers"
        }
    else:
        return {i: f"Cluster_{i}" for i in range(k)}


def _print_interpretations(profile: pd.DataFrame, k: int) -> None:
    print("\nCLUSTER INTERPRETATIONS AND BUSINESS RECOMMENDATIONS")
    print("-" * 60)
    for name, row in profile.iterrows():
        print(f"\n{name}")
        print(f"  Avg Age          : {row['Age']:.1f}")
        print(f"  Avg Quantity     : {row['Quantity']:.2f}")
        print(f"  Avg Price/Unit   : {row['Price_per_Unit']:.2f}")
        print(f"  Avg Total Amount : {row['Total_Amount']:.2f}")
        if "High_Value" in str(name):
            print("  Interpretation   : High-spending customers with large basket sizes.")
            print("  Recommendation   : Offer loyalty rewards, exclusive previews, and premium bundles.")
        elif "Mid_Tier" in str(name) or "Mid" in str(name):
            print("  Interpretation   : Moderate spenders who buy regularly at mid-range prices.")
            print("  Recommendation   : Cross-sell complementary products and offer targeted discounts to upsell.")
        elif "Budget" in str(name):
            print("  Interpretation   : Low-spending, price-sensitive shoppers with small purchases.")
            print("  Recommendation   : Promote entry-level products, flash sales, and value bundles.")
        elif "Young" in str(name):
            print("  Interpretation   : Younger occasional buyers with smaller spend per visit.")
            print("  Recommendation   : Target with social media campaigns, trend-based promotions.")
        else:
            print("  Interpretation   : Segment with unique spending behavior.")
            print("  Recommendation   : Investigate further for tailored marketing.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_clustering(df: pd.DataFrame = None) -> tuple[KMeans, np.ndarray, int]:
    """
    Full clustering pipeline:
      1. Prepare feature matrix
      2. Elbow Method
      3. Train K-Means
      4. Visualize
      5. Profile clusters
    Returns the fitted KMeans model, label array, and K used.
    """
    if df is None:
        df, _, _ = run_pipeline()

    X = df[CLUSTER_FEATURES].values

    print("\n" + "=" * 60)
    print("CLUSTERING ANALYSIS")
    print("=" * 60)

    optimal_k = elbow_method(X)
    # Override to 3 if heuristic returns something unusual for this dataset size
    if optimal_k < 2 or optimal_k > 6:
        optimal_k = 3
        print(f"Heuristic override -> using K={optimal_k}")

    km = train_kmeans(X, optimal_k)
    labels = km.labels_
    visualize_clusters(X, labels, optimal_k)
    cluster_profile(df, labels, optimal_k)

    return km, labels, optimal_k


if __name__ == "__main__":
    run_clustering()
