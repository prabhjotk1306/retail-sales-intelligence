"""
Retail Sales Intelligence — Interactive Streamlit Dashboard

Run with:   streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sqlite3
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "retail.db")

# ------------------------------------------------------------------ #
#  Page config                                                         #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="Retail Sales Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #1e3a5f;
        border-radius: 10px;
        padding: 18px 22px;
        color: white;
        text-align: center;
    }
    .metric-card h3 { margin: 0; font-size: 1.8rem; }
    .metric-card p  { margin: 4px 0 0; font-size: 0.85rem; opacity: 0.8; }
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 6px 6px 0 0;
        padding: 0 20px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Data layer (cached)                                                 #
# ------------------------------------------------------------------ #
@st.cache_resource
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


@st.cache_data(ttl=300)
def run_query(sql: str, params: tuple = ()) -> pd.DataFrame:
    conn = get_conn()
    return pd.read_sql_query(sql, conn, params=params)


@st.cache_data(ttl=300)
def load_filters():
    regions    = run_query("SELECT DISTINCT region FROM customers ORDER BY region")["region"].tolist()
    categories = run_query("SELECT DISTINCT category FROM products ORDER BY category")["category"].tolist()
    dates      = run_query("SELECT MIN(order_date) mn, MAX(order_date) mx FROM orders WHERE status='Delivered'")
    return regions, categories, dates.iloc[0]["mn"], dates.iloc[0]["mx"]


# ------------------------------------------------------------------ #
#  Sidebar filters                                                     #
# ------------------------------------------------------------------ #
st.sidebar.image("https://img.icons8.com/fluency/96/bar-chart.png", width=60)
st.sidebar.title("Retail Sales Intelligence")
st.sidebar.markdown("---")

regions, categories, min_date, max_date = load_filters()

selected_regions = st.sidebar.multiselect(
    "Region", regions, default=regions, key="region_filter")
selected_cats = st.sidebar.multiselect(
    "Category", categories, default=categories, key="cat_filter")

col_d1, col_d2 = st.sidebar.columns(2)
start_date = col_d1.date_input("From", value=pd.to_datetime(min_date))
end_date   = col_d2.date_input("To",   value=pd.to_datetime(max_date))

st.sidebar.markdown("---")
st.sidebar.caption("Data: Synthetic Retail Dataset (2023–2024)")

# Guard
if not selected_regions or not selected_cats:
    st.warning("Please select at least one region and category.")
    st.stop()

region_tuple = tuple(selected_regions)
cat_tuple    = tuple(selected_cats)
reg_ph       = ",".join(["?" * len(region_tuple)])
cat_ph       = ",".join(["?" * len(cat_tuple)])

# ------------------------------------------------------------------ #
#  KPI Query                                                           #
# ------------------------------------------------------------------ #
kpi_sql = f"""
SELECT
    COUNT(DISTINCT o.order_id)                                             AS total_orders,
    COUNT(DISTINCT o.customer_id)                                          AS total_customers,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)        AS total_revenue,
    ROUND(AVG(order_val.val), 2)                                           AS avg_order_value,
    ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost))
          / NULLIF(SUM(oi.quantity * oi.unit_price*(1-oi.discount)), 0) * 100, 1) AS gross_margin_pct
FROM orders o
JOIN order_items oi ON o.order_id   = oi.order_id
JOIN products    p  ON oi.product_id = p.product_id
JOIN customers   c  ON o.customer_id = c.customer_id
JOIN (
    SELECT oi2.order_id,
           SUM(oi2.quantity * oi2.unit_price * (1 - oi2.discount)) AS val
    FROM order_items oi2 GROUP BY oi2.order_id
) order_val ON o.order_id = order_val.order_id
WHERE o.status = 'Delivered'
  AND c.region IN ({",".join(["?"]*len(region_tuple))})
  AND p.category IN ({",".join(["?"]*len(cat_tuple))})
  AND o.order_date BETWEEN ? AND ?
"""

kpi_params = (*region_tuple, *cat_tuple, str(start_date), str(end_date))
kpi        = run_query(kpi_sql, kpi_params).iloc[0]

# ------------------------------------------------------------------ #
#  Header + KPI cards                                                  #
# ------------------------------------------------------------------ #
st.title("📊 Retail Sales Intelligence Dashboard")
st.markdown(f"**Period:** {start_date} → {end_date} &nbsp;|&nbsp; **Regions:** {', '.join(selected_regions)} &nbsp;|&nbsp; **Categories:** {len(selected_cats)} selected")
st.markdown("---")

k1, k2, k3, k4, k5 = st.columns(5)
for col, label, value in [
    (k1, "Total Revenue",    f"${kpi['total_revenue']:,.0f}"),
    (k2, "Total Orders",     f"{kpi['total_orders']:,.0f}"),
    (k3, "Unique Customers", f"{kpi['total_customers']:,.0f}"),
    (k4, "Avg Order Value",  f"${kpi['avg_order_value']:,.2f}"),
    (k5, "Gross Margin",     f"{kpi['gross_margin_pct']:.1f}%"),
]:
    col.markdown(f"""
    <div class="metric-card">
        <h3>{value}</h3>
        <p>{label}</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ------------------------------------------------------------------ #
#  Tabs                                                                #
# ------------------------------------------------------------------ #
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Overview", "👥 Customer Analysis", "📦 Product Analysis", "🔮 Sales Forecast"]
)

# ================================================================== #
#  TAB 1 — OVERVIEW                                                    #
# ================================================================== #
with tab1:
    trend_sql = f"""
    SELECT
        strftime('%Y-%m', o.order_date)  AS year_month,
        p.category,
        COUNT(DISTINCT o.order_id)        AS orders,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
    FROM orders      o
    JOIN order_items oi ON o.order_id   = oi.order_id
    JOIN products    p  ON oi.product_id = p.product_id
    JOIN customers   c  ON o.customer_id = c.customer_id
    WHERE o.status = 'Delivered'
      AND c.region   IN ({",".join(["?"]*len(region_tuple))})
      AND p.category IN ({",".join(["?"]*len(cat_tuple))})
      AND o.order_date BETWEEN ? AND ?
    GROUP BY year_month, p.category
    ORDER BY year_month
    """
    df_trend = run_query(trend_sql, (*region_tuple, *cat_tuple, str(start_date), str(end_date)))
    df_monthly = df_trend.groupby("year_month")[["revenue", "orders"]].sum().reset_index()

    col_l, col_r = st.columns([3, 1])

    with col_l:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Monthly Revenue ($)", "Monthly Orders"),
                            vertical_spacing=0.08, row_heights=[0.65, 0.35])

        fig.add_trace(go.Scatter(
            x=df_monthly["year_month"], y=df_monthly["revenue"],
            mode="lines+markers", name="Revenue",
            line=dict(color="#1a6eb5", width=2.5),
            fill="tozeroy", fillcolor="rgba(26,110,181,0.12)"
        ), row=1, col=1)

        fig.add_trace(go.Bar(
            x=df_monthly["year_month"], y=df_monthly["orders"],
            name="Orders", marker_color="#f58220", opacity=0.75
        ), row=2, col=1)

        fig.update_layout(height=450, showlegend=False,
                           plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                           margin=dict(l=0, r=0, t=30, b=0))
        fig.update_yaxes(tickprefix="$", tickformat=",.0f", row=1, col=1)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        # Category revenue donut
        cat_rev = df_trend.groupby("category")["revenue"].sum().reset_index()
        fig2 = px.pie(cat_rev, values="revenue", names="category",
                      hole=0.55, title="Revenue by Category",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_layout(height=300, showlegend=True,
                           legend=dict(orientation="v", x=-0.1),
                           margin=dict(l=0, r=0, t=40, b=0),
                           plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc")
        st.plotly_chart(fig2, use_container_width=True)

    # Stacked area by category
    pivot = df_trend.pivot_table(index="year_month", columns="category",
                                  values="revenue", fill_value=0).reset_index()
    cat_cols = [c for c in pivot.columns if c != "year_month"]
    fig3 = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, cat in enumerate(cat_cols):
        fig3.add_trace(go.Scatter(
            x=pivot["year_month"], y=pivot[cat], mode="lines",
            name=cat, stackgroup="one",
            line=dict(width=0.5),
            fillcolor=f"rgba({int(colors[i%8][1:3],16)},{int(colors[i%8][3:5],16)},{int(colors[i%8][5:7],16)},0.7)"
        ))
    fig3.update_layout(
        title="Revenue by Category — Stacked Area",
        height=320, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
        yaxis=dict(tickprefix="$", tickformat=",.0f"),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Region breakdown
    region_sql = f"""
    SELECT
        c.region,
        COUNT(DISTINCT o.order_id)                                          AS orders,
        COUNT(DISTINCT c.customer_id)                                       AS customers,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)     AS revenue
    FROM orders o
    JOIN order_items oi ON o.order_id   = oi.order_id
    JOIN products    p  ON oi.product_id = p.product_id
    JOIN customers   c  ON o.customer_id = c.customer_id
    WHERE o.status = 'Delivered'
      AND c.region   IN ({",".join(["?"]*len(region_tuple))})
      AND p.category IN ({",".join(["?"]*len(cat_tuple))})
      AND o.order_date BETWEEN ? AND ?
    GROUP BY c.region ORDER BY revenue DESC
    """
    df_reg = run_query(region_sql, (*region_tuple, *cat_tuple, str(start_date), str(end_date)))

    col_a, col_b = st.columns(2)
    with col_a:
        fig4 = px.bar(df_reg, x="region", y="revenue", color="region",
                      title="Revenue by Region",
                      color_discrete_sequence=["#1a6eb5","#f58220","#27ae60","#8e44ad"])
        fig4.update_layout(height=300, showlegend=False,
                            yaxis=dict(tickprefix="$", tickformat=",.0f"),
                            plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                            margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig4, use_container_width=True)

    with col_b:
        fig5 = px.bar(df_reg, x="region",
                      y=df_reg["revenue"] / df_reg["customers"],
                      color="region",
                      title="Revenue per Customer by Region",
                      color_discrete_sequence=["#1a6eb5","#f58220","#27ae60","#8e44ad"],
                      labels={"y": "Revenue / Customer"})
        fig5.update_layout(height=300, showlegend=False,
                            yaxis=dict(tickprefix="$", tickformat=",.0f"),
                            plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                            margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig5, use_container_width=True)


# ================================================================== #
#  TAB 2 — CUSTOMER ANALYSIS                                           #
# ================================================================== #
with tab2:
    rfm_sql = """
    WITH rfm_raw AS (
        SELECT
            c.customer_id, c.customer_name, c.region, c.city,
            COUNT(DISTINCT o.order_id)                                              AS frequency,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)         AS monetary,
            CAST(JULIANDAY('2025-01-01') - JULIANDAY(MAX(o.order_date)) AS INT)    AS recency_days
        FROM customers c
        JOIN orders      o  ON c.customer_id  = o.customer_id
        JOIN order_items oi ON o.order_id     = oi.order_id
        WHERE o.status = 'Delivered'
        GROUP BY c.customer_id, c.customer_name, c.region, c.city
    ),
    rfm_scored AS (
        SELECT *,
            NTILE(5) OVER (ORDER BY recency_days ASC) AS r_score,
            NTILE(5) OVER (ORDER BY frequency    ASC) AS f_score,
            NTILE(5) OVER (ORDER BY monetary     ASC) AS m_score
        FROM rfm_raw
    )
    SELECT *,
        ROUND((r_score + f_score + m_score) / 3.0, 2) AS rfm_score,
        CASE
            WHEN (r_score + f_score + m_score) / 3.0 >= 4.0 THEN 'Champions'
            WHEN (r_score + f_score + m_score) / 3.0 >= 3.0 THEN 'Loyal'
            WHEN (r_score + f_score + m_score) / 3.0 >= 2.0 THEN 'At-Risk'
            ELSE 'Lost'
        END AS segment
    FROM rfm_scored
    """
    df_rfm = run_query(rfm_sql)

    seg_colors = {
        "Champions": "#1a6eb5",
        "Loyal":     "#27ae60",
        "At-Risk":   "#f58220",
        "Lost":      "#e74c3c",
    }

    # Segment KPIs
    seg_summary = df_rfm.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_monetary=("monetary", "mean"),
        total_revenue=("monetary", "sum"),
        avg_recency=("recency_days", "mean"),
    ).reset_index()

    st.subheader("Customer Segments (RFM Analysis)")
    c1, c2, c3, c4 = st.columns(4)
    for col, seg in zip([c1, c2, c3, c4], ["Champions", "Loyal", "At-Risk", "Lost"]):
        row = seg_summary[seg_summary["segment"] == seg]
        if not row.empty:
            r = row.iloc[0]
            col.metric(seg, f"{int(r['customers']):,} customers",
                       f"Avg ${r['avg_monetary']:,.0f} / LTV")

    col_l2, col_r2 = st.columns([2, 1])

    with col_l2:
        fig_sc = px.scatter(
            df_rfm, x="recency_days", y="frequency",
            color="segment", size="monetary",
            color_discrete_map=seg_colors,
            hover_data=["customer_name", "region", "monetary"],
            title="RFM Scatter — Recency vs. Frequency (bubble = monetary value)",
            opacity=0.65, size_max=25,
        )
        fig_sc.update_layout(height=400, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_sc, use_container_width=True)

    with col_r2:
        counts  = df_rfm["segment"].value_counts().reset_index()
        counts.columns = ["segment", "count"]
        fig_pie = px.pie(counts, values="count", names="segment", hole=0.5,
                         color="segment", color_discrete_map=seg_colors,
                         title="Segment Distribution")
        fig_pie.update_layout(height=400, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                               margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    # Segment profile bar chart
    profile = df_rfm.groupby("segment")[["recency_days","frequency","monetary"]].mean().reset_index()
    profile_norm = profile.copy()
    for col_n in ["recency_days","frequency","monetary"]:
        mn, mx = profile[col_n].min(), profile[col_n].max()
        profile_norm[col_n] = (profile[col_n] - mn) / (mx - mn + 1e-9)
    profile_norm["recency_days"] = 1 - profile_norm["recency_days"]  # invert: lower recency = better

    fig_prof = px.bar(
        profile_norm.melt(id_vars="segment"),
        x="variable", y="value", color="segment",
        barmode="group",
        color_discrete_map=seg_colors,
        title="Segment Profile (Normalised RFM — higher is better)",
        labels={"variable": "RFM Dimension", "value": "Normalised Score"},
    )
    fig_prof.update_xaxes(tickvals=["recency_days","frequency","monetary"],
                           ticktext=["Recency","Frequency","Monetary"])
    fig_prof.update_layout(height=320, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                            margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_prof, use_container_width=True)

    # Cohort heatmap
    st.subheader("Cohort Retention Matrix")
    cohort_sql = """
    WITH first_order AS (
        SELECT customer_id, strftime('%Y-%m', MIN(order_date)) AS cohort_month
        FROM orders WHERE status='Delivered' GROUP BY customer_id
    ),
    monthly_act AS (
        SELECT DISTINCT o.customer_id, strftime('%Y-%m', o.order_date) AS act_month
        FROM orders o WHERE o.status='Delivered'
    ),
    cohort_act AS (
        SELECT f.cohort_month, ma.customer_id,
            (CAST(strftime('%Y',ma.act_month||'-01') AS INT) -
             CAST(strftime('%Y',f.cohort_month||'-01') AS INT))*12 +
            (CAST(strftime('%m',ma.act_month||'-01') AS INT) -
             CAST(strftime('%m',f.cohort_month||'-01') AS INT)) AS month_offset
        FROM monthly_act ma JOIN first_order f ON ma.customer_id=f.customer_id
    ),
    cohort_sizes AS (
        SELECT cohort_month, COUNT(DISTINCT customer_id) AS sz FROM first_order GROUP BY cohort_month
    )
    SELECT ca.cohort_month, ca.month_offset,
        COUNT(DISTINCT ca.customer_id) AS active,
        cs.sz AS cohort_size,
        ROUND(100.0*COUNT(DISTINCT ca.customer_id)/cs.sz,1) AS retention_pct
    FROM cohort_act ca
    JOIN cohort_sizes cs ON ca.cohort_month=cs.cohort_month
    WHERE ca.month_offset BETWEEN 0 AND 11
    GROUP BY ca.cohort_month, ca.month_offset
    ORDER BY ca.cohort_month, ca.month_offset
    """
    df_cohort = run_query(cohort_sql)
    if not df_cohort.empty:
        pivot_c = df_cohort.pivot_table(
            index="cohort_month", columns="month_offset",
            values="retention_pct", fill_value=None
        )
        fig_heat = px.imshow(
            pivot_c, text_auto=".0f",
            color_continuous_scale="Blues", zmin=0, zmax=100,
            title="Monthly Cohort Retention (%)",
            labels=dict(x="Months Since First Purchase", y="Cohort Month", color="Retention %")
        )
        fig_heat.update_layout(height=500, margin=dict(l=0,r=0,t=40,b=0),
                                coloraxis_colorbar=dict(title="Retention %"))
        st.plotly_chart(fig_heat, use_container_width=True)

    # Top customers table
    st.subheader("Top 20 Customers by Lifetime Value")
    top_cust_sql = """
    SELECT c.customer_name, c.region, c.city,
        COUNT(DISTINCT o.order_id) AS orders,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS lifetime_value,
        ROUND(AVG(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS avg_order_value,
        MAX(o.order_date) AS last_order
    FROM customers c
    JOIN orders      o  ON c.customer_id = o.customer_id
    JOIN order_items oi ON o.order_id    = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY c.customer_id ORDER BY lifetime_value DESC LIMIT 20
    """
    df_top_c = run_query(top_cust_sql)
    df_top_c["lifetime_value"]   = df_top_c["lifetime_value"].map("${:,.2f}".format)
    df_top_c["avg_order_value"]  = df_top_c["avg_order_value"].map("${:,.2f}".format)
    st.dataframe(df_top_c, use_container_width=True, hide_index=True)


# ================================================================== #
#  TAB 3 — PRODUCT ANALYSIS                                            #
# ================================================================== #
with tab3:
    prod_sql = f"""
    SELECT
        p.product_name, p.category, p.unit_price,
        COUNT(DISTINCT o.order_id)                                              AS orders,
        SUM(oi.quantity)                                                        AS units_sold,
        ROUND(SUM(oi.quantity * oi.unit_price*(1-oi.discount)), 2)             AS revenue,
        ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2)  AS gross_profit,
        ROUND(100.0*SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                   /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1) AS margin_pct,
        ROUND(AVG(oi.discount)*100,1)                                           AS avg_discount_pct
    FROM products    p
    JOIN order_items oi ON p.product_id  = oi.product_id
    JOIN orders      o  ON oi.order_id   = o.order_id
    JOIN customers   c  ON o.customer_id = c.customer_id
    WHERE o.status = 'Delivered'
      AND c.region   IN ({",".join(["?"]*len(region_tuple))})
      AND p.category IN ({",".join(["?"]*len(cat_tuple))})
      AND o.order_date BETWEEN ? AND ?
    GROUP BY p.product_id
    ORDER BY revenue DESC
    LIMIT 30
    """
    df_prod = run_query(prod_sql, (*region_tuple, *cat_tuple, str(start_date), str(end_date)))

    st.subheader("Top 15 Products by Revenue")
    top15 = df_prod.head(15)
    fig_p1 = px.bar(top15, y="product_name", x="revenue",
                    color="margin_pct", color_continuous_scale="Blues",
                    orientation="h",
                    hover_data=["category","units_sold","margin_pct","avg_discount_pct"],
                    title="Top 15 Products — Revenue & Margin %",
                    labels={"product_name":"Product","revenue":"Revenue ($)","margin_pct":"Margin %"})
    fig_p1.update_layout(height=480, yaxis=dict(autorange="reversed"),
                          xaxis=dict(tickprefix="$",tickformat=",.0f"),
                          plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                          margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_p1, use_container_width=True)

    col_p1, col_p2 = st.columns(2)

    # Category performance
    cat_sql = f"""
    SELECT p.category,
        COUNT(DISTINCT o.order_id) AS orders,
        SUM(oi.quantity) AS units_sold,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue,
        ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2) AS gross_profit,
        ROUND(100.0*SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                   /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1) AS margin_pct
    FROM products p
    JOIN order_items oi ON p.product_id=oi.product_id
    JOIN orders      o  ON oi.order_id=o.order_id
    JOIN customers   c  ON o.customer_id=c.customer_id
    WHERE o.status='Delivered'
      AND c.region   IN ({",".join(["?"]*len(region_tuple))})
      AND p.category IN ({",".join(["?"]*len(cat_tuple))})
      AND o.order_date BETWEEN ? AND ?
    GROUP BY p.category ORDER BY revenue DESC
    """
    df_cat = run_query(cat_sql, (*region_tuple, *cat_tuple, str(start_date), str(end_date)))

    with col_p1:
        fig_c1 = px.bar(df_cat, x="category", y="margin_pct",
                        color="category", title="Gross Margin % by Category",
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        text="margin_pct")
        fig_c1.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_c1.update_layout(height=350, showlegend=False,
                              yaxis_title="Margin %",
                              plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_c1, use_container_width=True)

    with col_p2:
        fig_c2 = px.scatter(df_cat, x="revenue", y="margin_pct",
                             size="units_sold", color="category",
                             text="category",
                             title="Revenue vs Margin (bubble = units sold)",
                             color_discrete_sequence=px.colors.qualitative.Set2)
        fig_c2.update_traces(textposition="top center", textfont_size=9)
        fig_c2.update_layout(height=350, showlegend=False,
                              xaxis=dict(tickprefix="$",tickformat=",.0f"),
                              yaxis_title="Margin %",
                              plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_c2, use_container_width=True)

    # Price vs discount correlation
    st.subheader("Price vs. Discount Analysis")
    fig_disc = px.scatter(df_prod, x="unit_price", y="avg_discount_pct",
                           size="units_sold", color="category",
                           hover_data=["product_name","revenue"],
                           title="Unit Price vs. Average Discount % (bubble = units sold)",
                           color_discrete_sequence=px.colors.qualitative.Set2)
    fig_disc.update_layout(height=360, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                            xaxis=dict(tickprefix="$"), yaxis_title="Avg Discount %",
                            margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_disc, use_container_width=True)

    # Full product table
    st.subheader("Product Performance Table")
    df_display = df_prod.copy()
    df_display["revenue"]        = df_display["revenue"].map("${:,.2f}".format)
    df_display["gross_profit"]   = df_display["gross_profit"].map("${:,.2f}".format)
    df_display["unit_price"]     = df_display["unit_price"].map("${:.2f}".format)
    df_display["margin_pct"]     = df_display["margin_pct"].map("{:.1f}%".format)
    df_display["avg_discount_pct"] = df_display["avg_discount_pct"].map("{:.1f}%".format)
    st.dataframe(df_display, use_container_width=True, hide_index=True)


# ================================================================== #
#  TAB 4 — SALES FORECAST                                              #
# ================================================================== #
with tab4:
    proc_dir   = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    fc_path    = os.path.join(proc_dir, "sales_forecast.csv")
    met_path   = os.path.join(proc_dir, "model_metrics.csv")

    if not os.path.exists(fc_path):
        st.info("Run `python setup.py` first to generate the forecast.")
    else:
        df_fc  = pd.read_csv(fc_path)
        df_met = pd.read_csv(met_path)

        # Historical actuals
        hist_sql = """
        SELECT strftime('%Y-%m', o.order_date) AS year_month,
               ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.status='Delivered'
        GROUP BY year_month ORDER BY year_month
        """
        df_hist = run_query(hist_sql)

        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(
            x=df_hist["year_month"], y=df_hist["revenue"],
            mode="lines+markers", name="Historical Revenue",
            line=dict(color="#1a6eb5", width=2.5),
            fill="tozeroy", fillcolor="rgba(26,110,181,0.12)"
        ))
        fig_f.add_trace(go.Scatter(
            x=df_fc["year_month"], y=df_fc["forecast"],
            mode="lines+markers", name="Forecast (6-month)",
            line=dict(color="#27ae60", width=2.5, dash="dot"),
            marker=dict(symbol="diamond", size=8)
        ))
        fig_f.add_trace(go.Scatter(
            x=df_fc["year_month"],
            y=df_fc["forecast"] * 1.10,
            mode="lines", line=dict(width=0),
            showlegend=False, name="Upper Band"
        ))
        fig_f.add_trace(go.Scatter(
            x=df_fc["year_month"],
            y=df_fc["forecast"] * 0.90,
            mode="lines", fill="tonexty",
            fillcolor="rgba(39,174,96,0.15)",
            line=dict(width=0),
            name="±10% Confidence Band"
        ))

        fig_f.update_layout(
            title="Revenue Forecast — Next 6 Months",
            height=420, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
            yaxis=dict(tickprefix="$", tickformat=",.0f"),
            legend=dict(orientation="h", y=1.08),
            margin=dict(l=0,r=0,t=60,b=0)
        )
        st.plotly_chart(fig_f, use_container_width=True)

        # Model metrics
        st.subheader("Model Performance Metrics")
        col_m1, col_m2 = st.columns([2, 1])

        with col_m1:
            fig_met = go.Figure()
            for metric, color in [("RMSE","#1a6eb5"),("MAE","#f58220")]:
                fig_met.add_trace(go.Bar(
                    x=df_met["model"], y=df_met[metric],
                    name=metric, marker_color=color, opacity=0.8
                ))
            fig_met.update_layout(barmode="group",
                                   title="RMSE & MAE by Model",
                                   height=320, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                                   yaxis=dict(tickprefix="$", tickformat=",.0f"),
                                   margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig_met, use_container_width=True)

        with col_m2:
            df_met_disp = df_met.copy()
            df_met_disp["RMSE"] = df_met_disp["RMSE"].map("${:,.0f}".format)
            df_met_disp["MAE"]  = df_met_disp["MAE"].map("${:,.0f}".format)
            df_met_disp["MAPE"] = df_met_disp["MAPE"].map("{:.1f}%".format)
            df_met_disp["R2"]   = df_met_disp["R2"].map("{:.3f}".format)
            st.dataframe(df_met_disp[["model","RMSE","MAE","MAPE","R2"]],
                         use_container_width=True, hide_index=True)

        # Forecast table
        st.subheader("6-Month Revenue Forecast")
        df_fc_disp = df_fc.copy()
        df_fc_disp["forecast"] = df_fc_disp["forecast"].map("${:,.0f}".format)
        st.dataframe(df_fc_disp.rename(columns={"year_month":"Month","forecast":"Predicted Revenue"}),
                     use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.caption("Retail Sales Intelligence Dashboard · Built with Streamlit & Plotly · Synthetic Data")
