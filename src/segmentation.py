"""
Customer Segmentation via RFM Analysis + K-Means Clustering.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "static")
os.makedirs(REPORT_DIR, exist_ok=True)

SEGMENT_COLORS = {
    "Champions": "#1a6eb5",
    "Loyal":     "#27ae60",
    "At-Risk":   "#f58220",
    "Lost":      "#e74c3c",
}
BG_COLOR = "#f7f9fc"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.grid":        True,
    "grid.alpha":       0.4,
})


def _save(fig, name):
    path = os.path.join(REPORT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def run_rfm_segmentation(db) -> tuple:
    df = db.rfm_analysis()

    features = ["recency_days", "frequency", "monetary"]
    X        = df[features].values.astype(float)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow + silhouette
    inertias, silhouettes = [], []
    K_range = range(2, 9)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, km.labels_))
    _plot_elbow(K_range, inertias, silhouettes)

    # Final model k=4
    km4 = KMeans(n_clusters=4, random_state=42, n_init=15, max_iter=500)
    df["cluster"] = km4.fit_predict(X_scaled)

    # Map cluster → segment name by centroid quality
    centres = pd.DataFrame(scaler.inverse_transform(km4.cluster_centers_), columns=features)
    centres["score"] = (
        -centres["recency_days"] / centres["recency_days"].max() +
         centres["frequency"]    / centres["frequency"].max()    +
         centres["monetary"]     / centres["monetary"].max()
    )
    rank_map = centres["score"].rank(ascending=False).astype(int)
    name_map = {idx: ["Champions", "Loyal", "At-Risk", "Lost"][r - 1]
                for idx, r in rank_map.items()}
    df["segment"] = df["cluster"].map(name_map)

    _plot_rfm_scatter(df)
    _plot_segment_profile(df)
    _plot_segment_sizes(df)
    _plot_cohort(db)

    summary = (
        df.groupby("segment")
          .agg(customers=("customer_id", "count"),
               avg_recency=("recency_days", "mean"),
               avg_frequency=("frequency", "mean"),
               avg_monetary=("monetary", "mean"),
               total_revenue=("monetary", "sum"))
          .round(1).reset_index()
    )
    print("\nSegment Summary:")
    print(summary.to_string(index=False))

    out = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "customers_segmented.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  Saved customers_segmented.csv ({len(df):,} rows)")

    return df, summary


def _plot_elbow(K_range, inertias, silhouettes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("K-Means: Optimal k Selection", fontsize=13, fontweight="bold")
    axes[0].plot(list(K_range), inertias, "bo-", lw=2)
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_title("Elbow Curve")
    axes[1].plot(list(K_range), silhouettes, "rs-", lw=2)
    axes[1].axvline(4, color="gray", lw=1.5, linestyle="--", label="k=4 selected")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Scores")
    axes[1].legend()
    fig.tight_layout()
    _save(fig, "10_kmeans_elbow.png")


def _plot_rfm_scatter(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Customer Segments — RFM Space", fontsize=14, fontweight="bold")
    for seg in df["segment"].unique():
        sub = df[df["segment"] == seg]
        c   = SEGMENT_COLORS.get(seg, "gray")
        axes[0].scatter(sub["recency_days"], sub["frequency"],  c=c, alpha=0.45, s=18, label=seg)
        axes[1].scatter(sub["recency_days"], sub["monetary"]/1e3, c=c, alpha=0.45, s=18, label=seg)
    axes[0].set_xlabel("Recency (days)")
    axes[0].set_ylabel("Frequency (orders)")
    axes[0].set_title("Recency vs. Frequency")
    axes[0].legend(markerscale=2)
    axes[1].set_xlabel("Recency (days)")
    axes[1].set_ylabel("Monetary (£ thousands)")
    axes[1].set_title("Recency vs. Monetary Value")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))
    axes[1].legend(markerscale=2)
    fig.tight_layout()
    _save(fig, "11_rfm_scatter.png")


def _plot_segment_profile(df: pd.DataFrame):
    profile = df.groupby("segment")[["recency_days", "frequency", "monetary"]].mean()
    normed  = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    fig, ax = plt.subplots(figsize=(10, 5))
    normed_T = normed.T
    x        = np.arange(len(normed_T.index))
    width    = 0.18
    n_segs   = len(normed_T.columns)
    for i, seg in enumerate(normed_T.columns):
        offset = (i - n_segs / 2) * width + width / 2
        ax.bar(x + offset, normed_T[seg], width,
               label=seg, color=SEGMENT_COLORS.get(seg, "gray"), alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(["Recency\n(lower=better)", "Frequency\n(higher=better)",
                         "Monetary\n(higher=better)"])
    ax.set_ylabel("Normalised Score")
    ax.set_title("Segment Profile (Normalised RFM Scores)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.15)
    fig.tight_layout()
    _save(fig, "12_segment_profile.png")


def _plot_segment_sizes(df: pd.DataFrame):
    segs    = ["Champions", "Loyal", "At-Risk", "Lost"]
    counts  = df["segment"].value_counts().reindex(segs)
    revenue = df.groupby("segment")["monetary"].sum().reindex(segs)
    colors  = [SEGMENT_COLORS[s] for s in segs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Segment Size & Revenue Contribution", fontsize=13, fontweight="bold")
    axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%",
                colors=colors, startangle=90, pctdistance=0.80,
                wedgeprops=dict(width=0.5))
    axes[0].set_title("Customers per Segment")
    axes[1].pie(revenue, labels=revenue.index, autopct="%1.1f%%",
                colors=colors, startangle=90, pctdistance=0.80,
                wedgeprops=dict(width=0.5))
    axes[1].set_title("Revenue per Segment")
    fig.tight_layout()
    _save(fig, "13_segment_sizes.png")


def _plot_cohort(db):
    df = db.cohort_analysis()
    if df.empty:
        return
    pivot = df.pivot_table(index="cohort_month", columns="month_offset",
                            values="retention_pct", fill_value=np.nan)
    pivot = pivot.iloc[:, :12]
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.heatmap(pivot, annot=True, fmt=".0f", annot_kws={"size": 7},
                cmap="Blues", linewidths=0.5, linecolor="white",
                vmin=0, vmax=100, ax=ax,
                cbar_kws={"label": "Retention %"})
    ax.set_title("Customer Cohort Retention Matrix (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Cohort Month")
    fig.tight_layout()
    _save(fig, "14_cohort_retention.png")
