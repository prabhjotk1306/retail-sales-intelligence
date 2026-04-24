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

PRIMARY  = "#1a6eb5"
ACCENT   = "#f58220"
BG_COLOR = "#f7f9fc"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.grid":        True,
    "grid.alpha":       0.4,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})


def _save(fig, name):
    path = os.path.join(REPORT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def plot_revenue_trend(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle("Monthly Revenue & Order Trends (Dec 2010 – Dec 2011)",
                 fontsize=15, fontweight="bold", y=1.01)

    ax = axes[0]
    ax.fill_between(df["year_month"], df["revenue"] / 1e3, alpha=0.25, color=PRIMARY)
    ax.plot(df["year_month"], df["revenue"] / 1e3,
            color=PRIMARY, lw=2.5, marker="o", markersize=5)
    peak = df.loc[df["revenue"].idxmax()]
    ax.annotate(f"Peak: £{peak['revenue']/1e3:,.1f}K",
                xy=(peak["year_month"], peak["revenue"] / 1e3),
                xytext=(0, 20), textcoords="offset points",
                ha="center", fontsize=9, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=ACCENT))
    ax.set_ylabel("Revenue (£ thousands)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))
    ax.set_title("Monthly Revenue")

    ax2 = axes[1]
    ax2.bar(df["year_month"], df["total_orders"], color=ACCENT, alpha=0.75, width=0.6)
    ax2.set_ylabel("Number of Orders")
    ax2.set_xlabel("Month")
    ax2.set_title("Monthly Orders")
    ax2.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    _save(fig, "01_revenue_trend.png")


def plot_category_breakdown(df: pd.DataFrame):
    pivot = df.pivot_table(index="year_month", columns="category",
                            values="revenue", fill_value=0)
    fig, ax = plt.subplots(figsize=(14, 6))
    pivot.plot(kind="bar", stacked=True, ax=ax,
               colormap="tab10", width=0.75, alpha=0.88)
    ax.set_title("Monthly Revenue by Category (Stacked)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (£)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.7)
    fig.tight_layout()
    _save(fig, "02_category_stacked.png")


def plot_top_products(df: pd.DataFrame, top_n: int = 15):
    df = df.head(top_n).copy()
    colors = sns.color_palette("Blues_r", len(df))
    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.barh(df["product_name"], df["revenue"] / 1e3,
                   color=colors, edgecolor="white")
    for bar, margin in zip(bars, df["margin_pct"]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{margin:.0f}% margin", va="center", fontsize=8.5, color="#555")
    ax.set_xlabel("Revenue (£ thousands)")
    ax.set_title(f"Top {top_n} Products by Revenue", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "03_top_products.png")


def plot_category_performance(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Category Performance Summary", fontsize=14, fontweight="bold")
    colors = sns.color_palette("Set2", len(df))

    axes[0].pie(df["revenue"], labels=df["category"], autopct="%1.1f%%",
                colors=colors, startangle=90, pctdistance=0.82)
    axes[0].set_title("Revenue Share")

    axes[1].bar(df["category"], df["gross_profit"] / 1e3, color=colors)
    axes[1].set_title("Gross Profit (£ thousands)")
    axes[1].set_ylabel("£ thousands")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))

    axes[2].bar(df["category"], df["margin_pct"], color=colors)
    axes[2].set_title("Gross Margin %")
    axes[2].set_ylabel("Margin %")
    axes[2].tick_params(axis="x", rotation=30)
    for i, v in enumerate(df["margin_pct"]):
        axes[2].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)

    fig.tight_layout()
    _save(fig, "04_category_performance.png")


def plot_region_performance(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Regional Performance", fontsize=14, fontweight="bold")
    colors = [PRIMARY, ACCENT, "#27ae60", "#8e44ad", "#e74c3c", "#2ecc71"][:len(df)]

    axes[0].bar(df["region"], df["revenue"] / 1e3, color=colors, alpha=0.85)
    axes[0].set_title("Revenue by Region (£ thousands)")
    axes[0].set_ylabel("£ thousands")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))

    axes[1].bar(df["region"], df["revenue_per_customer"], color=colors, alpha=0.85)
    axes[1].set_title("Revenue per Customer")
    axes[1].set_ylabel("£")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

    fig.tight_layout()
    _save(fig, "05_region_performance.png")


def plot_order_status(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [PRIMARY, ACCENT]
    ax.pie(df["orders"], labels=df["status"], colors=colors,
           autopct=lambda p: f"{p:.1f}%\n({int(round(p/100*df['orders'].sum())):,})",
           startangle=140, pctdistance=0.75, wedgeprops=dict(width=0.55))
    ax.set_title("Order Status Distribution", fontsize=13, fontweight="bold")
    _save(fig, "06_order_status.png")


def plot_aov_distribution(db) -> None:
    sql = """
    SELECT o.order_id,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS order_value
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY o.order_id
    """
    df = db.query(sql)
    # Cap at 99th percentile for readability
    cap = df["order_value"].quantile(0.99)
    df  = df[df["order_value"] <= cap]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.hist(df["order_value"], bins=80, color=PRIMARY, edgecolor="white", alpha=0.8)
    ax.axvline(df["order_value"].mean(),   color=ACCENT,    lw=2, linestyle="--",
               label=f"Mean: £{df['order_value'].mean():.2f}")
    ax.axvline(df["order_value"].median(), color="#27ae60", lw=2, linestyle="--",
               label=f"Median: £{df['order_value'].median():.2f}")
    ax.set_xlabel("Order Value (£)")
    ax.set_ylabel("Frequency")
    ax.set_title("Order Value Distribution (capped at 99th pct.)", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    _save(fig, "07_aov_distribution.png")


def plot_top_countries(db) -> None:
    df = db.top_countries(10)
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = sns.color_palette("Blues_r", len(df))
    bars = ax.barh(df["country"], df["revenue"] / 1e3, color=colors)
    for bar, cust in zip(bars, df["customers"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{cust} customers", va="center", fontsize=8.5, color="#555")
    ax.set_xlabel("Revenue (£ thousands)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}K"))
    ax.set_title("Top 10 Countries by Revenue", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    fig.tight_layout()
    _save(fig, "08_top_countries.png")


def plot_units_sold_trend(db) -> None:
    sql = """
    SELECT strftime('%Y-%m', o.order_date) AS year_month,
           SUM(oi.quantity) AS units_sold
    FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY year_month ORDER BY year_month
    """
    df = db.query(sql)
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.fill_between(df["year_month"], df["units_sold"] / 1e3, alpha=0.25, color="#27ae60")
    ax.plot(df["year_month"], df["units_sold"] / 1e3, color="#27ae60", lw=2.5, marker="o", markersize=4)
    ax.set_xlabel("Month")
    ax.set_ylabel("Units Sold (thousands)")
    ax.set_title("Monthly Units Sold", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}K"))
    fig.tight_layout()
    _save(fig, "09_units_sold_trend.png")


def summary_stats(db) -> pd.DataFrame:
    sql = """
    SELECT
        COUNT(DISTINCT c.customer_id)                                           AS total_customers,
        COUNT(DISTINCT o.order_id)                                              AS total_orders,
        COUNT(DISTINCT p.product_id)                                            AS total_products,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)         AS total_revenue,
        ROUND(AVG(sub.ov), 2)                                                   AS avg_order_value,
        ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2)  AS total_gross_profit,
        SUM(oi.quantity)                                                        AS total_units_sold
    FROM orders o
    JOIN order_items oi ON o.order_id   = oi.order_id
    JOIN products    p  ON oi.product_id = p.product_id
    JOIN customers   c  ON o.customer_id = c.customer_id
    JOIN (SELECT order_id, SUM(quantity*unit_price*(1-discount)) AS ov
          FROM order_items GROUP BY order_id) sub ON o.order_id = sub.order_id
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

    if verbose: print("Plotting top countries...")
    plot_top_countries(db)

    if verbose: print("Plotting units sold trend...")
    plot_units_sold_trend(db)

    if verbose:
        print(f"\nAll EDA plots saved to: {REPORT_DIR}")

    return stats
