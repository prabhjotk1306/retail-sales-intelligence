"""
Exploratory Data Analysis — generates static plots saved to reports/static/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "static")
os.makedirs(REPORT_DIR, exist_ok=True)

PALETTE  = "Blues_d"
PRIMARY  = "#1a6eb5"
ACCENT   = "#f58220"
BG_COLOR = "#f7f9fc"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.4,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})


def _save(fig: plt.Figure, name: str):
    path = os.path.join(REPORT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def plot_revenue_trend(df_trends: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle("Monthly Revenue & Order Trends (2023–2024)", fontsize=15, fontweight="bold", y=1.01)

    # Revenue
    ax = axes[0]
    ax.fill_between(df_trends["year_month"], df_trends["revenue"] / 1e3,
                    alpha=0.25, color=PRIMARY)
    ax.plot(df_trends["year_month"], df_trends["revenue"] / 1e3,
            color=PRIMARY, lw=2.5, marker="o", markersize=4)
    ax.set_ylabel("Revenue ($ thousands)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))
    ax.set_title("Monthly Revenue")

    # Annotate Q4 peaks
    peak = df_trends.loc[df_trends["revenue"].idxmax()]
    ax.annotate(f"Peak: ${peak['revenue']/1e3:,.1f}K",
                xy=(peak["year_month"], peak["revenue"] / 1e3),
                xytext=(0, 20), textcoords="offset points",
                ha="center", fontsize=9, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT))

    # Orders
    ax2 = axes[1]
    ax2.bar(df_trends["year_month"], df_trends["total_orders"],
            color=ACCENT, alpha=0.75, width=0.6)
    ax2.set_ylabel("Number of Orders")
    ax2.set_xlabel("Month")
    ax2.set_title("Monthly Orders")
    ax2.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    _save(fig, "01_revenue_trend.png")


def plot_category_breakdown(df_cat: pd.DataFrame):
    pivot = df_cat.pivot_table(index="year_month", columns="category",
                                values="revenue", fill_value=0)

    fig, ax = plt.subplots(figsize=(14, 6))
    pivot.plot(kind="bar", stacked=True, ax=ax,
               colormap="tab10", width=0.75, alpha=0.88)
    ax.set_title("Monthly Revenue by Category (Stacked)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.7)
    fig.tight_layout()
    _save(fig, "02_category_stacked.png")


def plot_top_products(df_top: pd.DataFrame, top_n: int = 15):
    df = df_top.head(top_n).copy()
    colors = sns.color_palette("Blues_r", len(df))

    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.barh(df["product_name"], df["revenue"] / 1e3,
                   color=colors, edgecolor="white")

    for bar, margin in zip(bars, df["margin_pct"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{margin:.0f}% margin", va="center", fontsize=8.5, color="#555")

    ax.set_xlabel("Revenue ($ thousands)")
    ax.set_title(f"Top {top_n} Products by Revenue", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "03_top_products.png")


def plot_category_performance(df_perf: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Category Performance Summary", fontsize=14, fontweight="bold")

    cats   = df_perf["category"]
    colors = sns.color_palette("Set2", len(cats))

    # Revenue pie
    axes[0].pie(df_perf["revenue"], labels=cats, autopct="%1.1f%%",
                colors=colors, startangle=90, pctdistance=0.82)
    axes[0].set_title("Revenue Share")

    # Gross profit bar
    axes[1].bar(cats, df_perf["gross_profit"] / 1e3, color=colors)
    axes[1].set_title("Gross Profit ($ thousands)")
    axes[1].set_ylabel("$ thousands")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))

    # Margin
    axes[2].bar(cats, df_perf["margin_pct"], color=colors)
    axes[2].set_title("Gross Margin %")
    axes[2].set_ylabel("Margin %")
    axes[2].tick_params(axis="x", rotation=30)
    for i, v in enumerate(df_perf["margin_pct"]):
        axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)

    fig.tight_layout()
    _save(fig, "04_category_performance.png")


def plot_region_performance(df_region: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Regional Performance", fontsize=14, fontweight="bold")

    colors = [PRIMARY, ACCENT, "#27ae60", "#8e44ad"]

    axes[0].bar(df_region["region"], df_region["revenue"] / 1e3,
                color=colors, alpha=0.85)
    axes[0].set_title("Revenue by Region ($ thousands)")
    axes[0].set_ylabel("$ thousands")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}K"))

    axes[1].bar(df_region["region"], df_region["revenue_per_customer"],
                color=colors, alpha=0.85)
    axes[1].set_title("Revenue per Customer")
    axes[1].set_ylabel("$")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    fig.tight_layout()
    _save(fig, "05_region_performance.png")


def plot_order_status(df_status: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [PRIMARY, ACCENT, "#e74c3c"]
    wedges, texts, autotexts = ax.pie(
        df_status["orders"], labels=df_status["status"],
        autopct=lambda p: f"{p:.1f}%\n({int(round(p/100 * df_status['orders'].sum())):,})",
        colors=colors, startangle=140, pctdistance=0.75,
        wedgeprops=dict(width=0.55))
    ax.set_title("Order Status Distribution", fontsize=13, fontweight="bold")
    _save(fig, "06_order_status.png")


def plot_aov_distribution(db) -> None:
    sql = """
    SELECT
        o.order_id,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_value
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY o.order_id
    """
    df = db.query(sql)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Order Value Distribution", fontsize=14, fontweight="bold")

    axes[0].hist(df["order_value"], bins=60, color=PRIMARY, edgecolor="white", alpha=0.8)
    axes[0].axvline(df["order_value"].mean(), color=ACCENT, lw=2, linestyle="--",
                    label=f"Mean: ${df['order_value'].mean():.2f}")
    axes[0].axvline(df["order_value"].median(), color="#27ae60", lw=2, linestyle="--",
                    label=f"Median: ${df['order_value'].median():.2f}")
    axes[0].set_xlabel("Order Value ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution")
    axes[0].legend()

    # Box plot by ship mode
    sql2 = """
    SELECT
        o.ship_mode,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_value
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY o.order_id
    """
    df2 = db.query(sql2)
    groups = [grp["order_value"].values for _, grp in df2.groupby("ship_mode")]
    labels = [k for k, _ in df2.groupby("ship_mode")]
    axes[1].boxplot(groups, labels=labels, patch_artist=True,
                    boxprops=dict(facecolor=PRIMARY, alpha=0.5))
    axes[1].set_title("Order Value by Ship Mode")
    axes[1].set_ylabel("Order Value ($)")

    fig.tight_layout()
    _save(fig, "07_aov_distribution.png")


def summary_stats(db) -> pd.DataFrame:
    sql = """
    SELECT
        COUNT(DISTINCT c.customer_id)                                           AS total_customers,
        COUNT(DISTINCT o.order_id)                                              AS total_orders,
        COUNT(DISTINCT p.product_id)                                            AS total_products,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)          AS total_revenue,
        ROUND(AVG(order_totals.order_value), 2)                                 AS avg_order_value,
        ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost)), 2) AS total_gross_profit
    FROM orders o
    JOIN order_items oi ON o.order_id   = oi.order_id
    JOIN products    p  ON oi.product_id = p.product_id
    JOIN customers   c  ON o.customer_id = c.customer_id
    JOIN (
        SELECT order_id,
               SUM(quantity * unit_price * (1 - discount)) AS order_value
        FROM order_items GROUP BY order_id
    ) order_totals ON o.order_id = order_totals.order_id
    WHERE o.status = 'Delivered'
    """
    return db.query(sql)


def run_eda(db, verbose: bool = True):
    if verbose:
        print("\n--- Running EDA ---")

    stats = summary_stats(db)
    if verbose:
        print("\nKey Metrics:")
        print(stats.T.to_string(header=False))

    if verbose: print("\nPlotting revenue trend...")
    plot_revenue_trend(db.revenue_trends())

    if verbose: print("Plotting category breakdown...")
    plot_category_breakdown(db.revenue_by_category())

    if verbose: print("Plotting top products...")
    plot_top_products(db.top_products(20))

    if verbose: print("Plotting category performance...")
    plot_category_performance(db.category_performance())

    if verbose: print("Plotting region performance...")
    plot_region_performance(db.region_performance())

    if verbose: print("Plotting order status...")
    plot_order_status(db.order_status_summary())

    if verbose: print("Plotting AOV distribution...")
    plot_aov_distribution(db)

    if verbose:
        print(f"\nAll EDA plots saved to: {REPORT_DIR}")

    return stats
