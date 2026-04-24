"""
Retail Sales Intelligence — Interactive Streamlit Dashboard
Dataset: UCI Online Retail (Dec 2010 – Dec 2011, UK gift wholesaler)

Run with:   streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sqlite3, warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

DB_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "retail.db")
PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# ------------------------------------------------------------------ #
st.set_page_config(page_title="Retail Sales Intelligence",
                   page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.metric-card{background:#1e3a5f;border-radius:10px;padding:18px 22px;
             color:white;text-align:center;}
.metric-card h3{margin:0;font-size:1.8rem;}
.metric-card p{margin:4px 0 0;font-size:.85rem;opacity:.8;}
.stTabs [data-baseweb="tab"]{height:40px;border-radius:6px 6px 0 0;
                              padding:0 20px;font-weight:600;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


@st.cache_data(ttl=300)
def qry(sql, params=()):
    return pd.read_sql_query(sql, get_conn(), params=params)


@st.cache_data(ttl=300)
def load_filters():
    regions    = qry("SELECT DISTINCT region FROM customers ORDER BY region")["region"].tolist()
    categories = qry("SELECT DISTINCT category FROM products ORDER BY category")["category"].tolist()
    dates      = qry("SELECT MIN(order_date) mn, MAX(order_date) mx FROM orders WHERE status='Delivered'")
    return regions, categories, dates.iloc[0]["mn"], dates.iloc[0]["mx"]


# ------------------------------------------------------------------ #
#  Sidebar                                                             #
# ------------------------------------------------------------------ #
st.sidebar.title("📊 Retail Sales Intelligence")
st.sidebar.caption("UCI Online Retail · Dec 2010 – Dec 2011")
st.sidebar.markdown("---")

regions, categories, min_date, max_date = load_filters()

sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
sel_cats    = st.sidebar.multiselect("Category", categories, default=categories)
c1, c2      = st.sidebar.columns(2)
start_date  = c1.date_input("From", value=pd.to_datetime(min_date))
end_date    = c2.date_input("To",   value=pd.to_datetime(max_date))
st.sidebar.markdown("---")
st.sidebar.caption("Real transactional data · 500K+ records")

if not sel_regions or not sel_cats:
    st.warning("Select at least one region and category.")
    st.stop()

rph = ",".join(["?"] * len(sel_regions))
cph = ",".join(["?"] * len(sel_cats))
p   = (*sel_regions, *sel_cats, str(start_date), str(end_date))


# ------------------------------------------------------------------ #
#  KPIs                                                                #
# ------------------------------------------------------------------ #
kpi_sql = f"""
SELECT
    COUNT(DISTINCT o.order_id)                                             AS total_orders,
    COUNT(DISTINCT o.customer_id)                                          AS total_customers,
    ROUND(SUM(oi.quantity * oi.unit_price * (1-oi.discount)), 2)          AS total_revenue,
    ROUND(AVG(sub.val), 2)                                                 AS avg_order_value,
    SUM(oi.quantity)                                                       AS total_units,
    ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-pr.unit_cost))
         /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0)*100,1) AS gross_margin_pct
FROM orders o
JOIN order_items oi ON o.order_id   = oi.order_id
JOIN products    pr ON oi.product_id = pr.product_id
JOIN customers   c  ON o.customer_id = c.customer_id
JOIN (SELECT order_id, SUM(quantity*unit_price*(1-discount)) AS val
      FROM order_items GROUP BY order_id) sub ON o.order_id = sub.order_id
WHERE o.status='Delivered'
  AND c.region   IN ({rph})
  AND pr.category IN ({cph})
  AND o.order_date BETWEEN ? AND ?
"""
kpi = qry(kpi_sql, p).iloc[0]

# ------------------------------------------------------------------ #
#  Header                                                              #
# ------------------------------------------------------------------ #
st.title("📊 Retail Sales Intelligence Dashboard")
st.markdown(f"**Data:** UCI Online Retail (UK Gift Wholesaler, Dec 2010–Dec 2011) &nbsp;|&nbsp; "
            f"**Period:** {start_date} → {end_date} &nbsp;|&nbsp; "
            f"**Regions:** {len(sel_regions)} selected")
st.markdown("---")

cols = st.columns(6)
for col, label, val in [
    (cols[0], "Total Revenue",   f"£{kpi['total_revenue']:,.0f}"),
    (cols[1], "Total Orders",    f"{kpi['total_orders']:,.0f}"),
    (cols[2], "Customers",       f"{kpi['total_customers']:,.0f}"),
    (cols[3], "Avg Order Value", f"£{kpi['avg_order_value']:,.2f}"),
    (cols[4], "Units Sold",      f"{kpi['total_units']:,.0f}"),
    (cols[5], "Gross Margin",    f"{kpi['gross_margin_pct']:.1f}%"),
]:
    col.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>',
                 unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 Overview", "👥 Customers", "📦 Products", "🌍 Geography", "🔮 Forecast"])


# ================================================================== #
#  TAB 1 — OVERVIEW                                                    #
# ================================================================== #
with tab1:
    trend_sql = f"""
    SELECT strftime('%Y-%m', o.order_date) AS year_month, p.category,
        COUNT(DISTINCT o.order_id) AS orders, SUM(oi.quantity) AS units_sold,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue
    FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
    JOIN products pr ON oi.product_id=pr.product_id
    JOIN customers c ON o.customer_id=c.customer_id
    JOIN products p ON oi.product_id=p.product_id
    WHERE o.status='Delivered' AND c.region IN ({rph})
      AND pr.category IN ({cph}) AND o.order_date BETWEEN ? AND ?
    GROUP BY year_month, p.category ORDER BY year_month
    """
    df_trend   = qry(trend_sql, p)
    df_monthly = df_trend.groupby("year_month")[["revenue","orders","units_sold"]].sum().reset_index()

    col_l, col_r = st.columns([3, 1])
    with col_l:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Monthly Revenue (£)", "Monthly Orders"),
                            vertical_spacing=0.08, row_heights=[0.65, 0.35])
        fig.add_trace(go.Scatter(x=df_monthly["year_month"], y=df_monthly["revenue"],
                                  mode="lines+markers", name="Revenue",
                                  line=dict(color="#1a6eb5", width=2.5),
                                  fill="tozeroy", fillcolor="rgba(26,110,181,0.12)"), row=1, col=1)
        fig.add_trace(go.Bar(x=df_monthly["year_month"], y=df_monthly["orders"],
                              name="Orders", marker_color="#f58220", opacity=0.75), row=2, col=1)
        fig.update_layout(height=450, showlegend=False,
                           plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                           margin=dict(l=0,r=0,t=30,b=0))
        fig.update_yaxes(tickprefix="£", tickformat=",.0f", row=1, col=1)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        cat_rev = df_trend.groupby("category")["revenue"].sum().reset_index()
        fig2 = px.pie(cat_rev, values="revenue", names="category", hole=0.55,
                      title="Revenue by Category",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_layout(height=300, margin=dict(l=0,r=0,t=40,b=0),
                            plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc")
        st.plotly_chart(fig2, use_container_width=True)

    # MoM change bar
    df_monthly["mom_pct"] = df_monthly["revenue"].pct_change() * 100
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=df_monthly["year_month"], y=df_monthly["mom_pct"],
        marker_color=df_monthly["mom_pct"].apply(lambda x: "#27ae60" if x >= 0 else "#e74c3c"),
        name="MoM %"
    ))
    fig3.update_layout(title="Month-over-Month Revenue Change (%)",
                        height=280, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                        yaxis_ticksuffix="%", margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig3, use_container_width=True)

    # Stacked area
    pivot = df_trend.pivot_table(index="year_month", columns="category",
                                  values="revenue", fill_value=0).reset_index()
    cat_cols = [c for c in pivot.columns if c != "year_month"]
    fig4 = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, cat in enumerate(cat_cols):
        r,g,b = int(colors[i%8][1:3],16), int(colors[i%8][3:5],16), int(colors[i%8][5:7],16)
        fig4.add_trace(go.Scatter(x=pivot["year_month"], y=pivot[cat], mode="lines",
                                   name=cat, stackgroup="one", line=dict(width=0.5),
                                   fillcolor=f"rgba({r},{g},{b},0.7)"))
    fig4.update_layout(title="Revenue by Category — Stacked Area", height=320,
                        plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                        yaxis=dict(tickprefix="£", tickformat=",.0f"),
                        margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig4, use_container_width=True)


# ================================================================== #
#  TAB 2 — CUSTOMERS                                                   #
# ================================================================== #
with tab2:
    rfm_sql = """
    WITH base AS (
        SELECT c.customer_id, c.customer_name, c.region, c.city,
            COUNT(DISTINCT o.order_id) AS frequency,
            ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS monetary,
            CAST(JULIANDAY('2012-01-01')-JULIANDAY(MAX(o.order_date)) AS INT) AS recency_days
        FROM customers c JOIN orders o ON c.customer_id=o.customer_id
        JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.status='Delivered' GROUP BY c.customer_id
    ), scored AS (
        SELECT *, NTILE(5) OVER (ORDER BY recency_days ASC) AS r_score,
                  NTILE(5) OVER (ORDER BY frequency    ASC) AS f_score,
                  NTILE(5) OVER (ORDER BY monetary     ASC) AS m_score FROM base
    )
    SELECT *, ROUND((r_score+f_score+m_score)/3.0,2) AS rfm_score,
        CASE WHEN (r_score+f_score+m_score)/3.0>=4.0 THEN 'Champions'
             WHEN (r_score+f_score+m_score)/3.0>=3.0 THEN 'Loyal'
             WHEN (r_score+f_score+m_score)/3.0>=2.0 THEN 'At-Risk'
             ELSE 'Lost' END AS segment FROM scored
    """
    df_rfm = qry(rfm_sql)
    seg_colors = {"Champions":"#1a6eb5","Loyal":"#27ae60","At-Risk":"#f58220","Lost":"#e74c3c"}

    st.subheader("RFM Customer Segmentation")
    seg_sum = df_rfm.groupby("segment").agg(
        customers=("customer_id","count"),
        avg_spend=("monetary","mean"),
        total_revenue=("monetary","sum")).reset_index()

    c1,c2,c3,c4 = st.columns(4)
    for col, seg in zip([c1,c2,c3,c4], ["Champions","Loyal","At-Risk","Lost"]):
        row = seg_sum[seg_sum["segment"]==seg]
        if not row.empty:
            r = row.iloc[0]
            col.metric(seg, f"{int(r['customers']):,} customers",
                       f"Avg £{r['avg_spend']:,.0f} spend")

    cl, cr = st.columns([2,1])
    with cl:
        fig_s = px.scatter(df_rfm, x="recency_days", y="frequency",
                            color="segment", size="monetary",
                            color_discrete_map=seg_colors, opacity=0.6, size_max=22,
                            hover_data=["customer_name","region","monetary"],
                            title="RFM Scatter — Recency vs. Frequency")
        fig_s.update_layout(height=400, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                             margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_s, use_container_width=True)

    with cr:
        counts = df_rfm["segment"].value_counts().reset_index()
        counts.columns = ["segment","count"]
        fig_p = px.pie(counts, values="count", names="segment", hole=0.5,
                       color="segment", color_discrete_map=seg_colors,
                       title="Segment Distribution")
        fig_p.update_layout(height=400, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                             margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_p, use_container_width=True)

    # Segment profile
    prof = df_rfm.groupby("segment")[["recency_days","frequency","monetary"]].mean().reset_index()
    prof_n = prof.copy()
    for col_n in ["recency_days","frequency","monetary"]:
        mn, mx = prof[col_n].min(), prof[col_n].max()
        prof_n[col_n] = (prof[col_n]-mn)/(mx-mn+1e-9)
    prof_n["recency_days"] = 1 - prof_n["recency_days"]

    fig_pr = px.bar(prof_n.melt(id_vars="segment"), x="variable", y="value",
                    color="segment", barmode="group", color_discrete_map=seg_colors,
                    title="Segment Profile (Normalised — higher is better)")
    fig_pr.update_xaxes(tickvals=["recency_days","frequency","monetary"],
                         ticktext=["Recency","Frequency","Monetary"])
    fig_pr.update_layout(height=300, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                          margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_pr, use_container_width=True)

    # Cohort heatmap
    st.subheader("Cohort Retention Matrix")
    cohort_sql = """
    WITH fo AS (SELECT customer_id, strftime('%Y-%m',MIN(order_date)) AS cm
                FROM orders WHERE status='Delivered' GROUP BY customer_id),
    ma AS (SELECT DISTINCT o.customer_id, strftime('%Y-%m',o.order_date) AS am
           FROM orders o WHERE o.status='Delivered'),
    ca AS (SELECT f.cm, ma.customer_id,
               (CAST(strftime('%Y',ma.am||'-01') AS INT)-CAST(strftime('%Y',f.cm||'-01') AS INT))*12+
               (CAST(strftime('%m',ma.am||'-01') AS INT)-CAST(strftime('%m',f.cm||'-01') AS INT)) AS mo
           FROM ma JOIN fo f ON ma.customer_id=f.customer_id),
    cs AS (SELECT cm, COUNT(DISTINCT customer_id) AS sz FROM fo GROUP BY cm)
    SELECT ca.cm AS cohort_month, ca.mo AS month_offset,
        COUNT(DISTINCT ca.customer_id) AS active, cs.sz,
        ROUND(100.0*COUNT(DISTINCT ca.customer_id)/cs.sz,1) AS retention_pct
    FROM ca JOIN cs ON ca.cm=cs.cm WHERE ca.mo BETWEEN 0 AND 11
    GROUP BY ca.cm, ca.mo ORDER BY ca.cm, ca.mo
    """
    df_coh = qry(cohort_sql)
    if not df_coh.empty:
        piv_c = df_coh.pivot_table(index="cohort_month", columns="month_offset",
                                    values="retention_pct", fill_value=None)
        fig_h = px.imshow(piv_c, text_auto=".0f", color_continuous_scale="Blues",
                           zmin=0, zmax=100, title="Monthly Cohort Retention (%)",
                           labels=dict(x="Months Since First Purchase",
                                       y="Cohort Month", color="Retention %"))
        fig_h.update_layout(height=480, margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_h, use_container_width=True)

    st.subheader("Top 20 Customers by Lifetime Value")
    top_c_sql = """
    SELECT c.customer_name, c.city AS country, c.region,
        COUNT(DISTINCT o.order_id) AS orders,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS lifetime_value,
        MAX(o.order_date) AS last_order
    FROM customers c JOIN orders o ON c.customer_id=o.customer_id
    JOIN order_items oi ON o.order_id=oi.order_id
    WHERE o.status='Delivered' GROUP BY c.customer_id
    ORDER BY lifetime_value DESC LIMIT 20
    """
    df_tc = qry(top_c_sql)
    df_tc["lifetime_value"] = df_tc["lifetime_value"].map("£{:,.2f}".format)
    st.dataframe(df_tc, use_container_width=True, hide_index=True)


# ================================================================== #
#  TAB 3 — PRODUCTS                                                    #
# ================================================================== #
with tab3:
    prod_sql = f"""
    SELECT p.product_name, p.category, p.unit_price,
        COUNT(DISTINCT o.order_id) AS orders, SUM(oi.quantity) AS units_sold,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue,
        ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2) AS gross_profit,
        ROUND(100.0*SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                   /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1) AS margin_pct
    FROM products p JOIN order_items oi ON p.product_id=oi.product_id
    JOIN orders o ON oi.order_id=o.order_id
    JOIN customers c ON o.customer_id=c.customer_id
    WHERE o.status='Delivered' AND c.region IN ({rph})
      AND p.category IN ({cph}) AND o.order_date BETWEEN ? AND ?
    GROUP BY p.product_id ORDER BY revenue DESC LIMIT 30
    """
    df_prod = qry(prod_sql, p)

    st.subheader("Top 15 Products by Revenue")
    top15 = df_prod.head(15)
    fig_p1 = px.bar(top15, y="product_name", x="revenue", color="margin_pct",
                    color_continuous_scale="Blues", orientation="h",
                    hover_data=["category","units_sold","margin_pct"],
                    title="Top 15 Products — Revenue & Margin %",
                    labels={"product_name":"Product","revenue":"Revenue (£)","margin_pct":"Margin %"})
    fig_p1.update_layout(height=480, yaxis=dict(autorange="reversed"),
                          xaxis=dict(tickprefix="£",tickformat=",.0f"),
                          plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                          margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_p1, use_container_width=True)

    cat_sql = f"""
    SELECT p.category, COUNT(DISTINCT o.order_id) AS orders,
        SUM(oi.quantity) AS units_sold,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue,
        ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2) AS gross_profit,
        ROUND(100.0*SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                   /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1) AS margin_pct
    FROM products p JOIN order_items oi ON p.product_id=oi.product_id
    JOIN orders o ON oi.order_id=o.order_id
    JOIN customers c ON o.customer_id=c.customer_id
    WHERE o.status='Delivered' AND c.region IN ({rph})
      AND p.category IN ({cph}) AND o.order_date BETWEEN ? AND ?
    GROUP BY p.category ORDER BY revenue DESC
    """
    df_cat = qry(cat_sql, p)

    cp1, cp2 = st.columns(2)
    with cp1:
        fig_c1 = px.bar(df_cat, x="category", y="margin_pct", color="category",
                         title="Gross Margin % by Category",
                         color_discrete_sequence=px.colors.qualitative.Set2,
                         text="margin_pct")
        fig_c1.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_c1.update_layout(height=350, showlegend=False, yaxis_title="Margin %",
                              plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_c1, use_container_width=True)

    with cp2:
        fig_c2 = px.scatter(df_cat, x="revenue", y="margin_pct",
                             size="units_sold", color="category", text="category",
                             title="Revenue vs Margin (bubble = units sold)",
                             color_discrete_sequence=px.colors.qualitative.Set2)
        fig_c2.update_traces(textposition="top center", textfont_size=9)
        fig_c2.update_layout(height=350, showlegend=False,
                              xaxis=dict(tickprefix="£",tickformat=",.0f"),
                              yaxis_title="Margin %", plot_bgcolor="#f7f9fc",
                              paper_bgcolor="#f7f9fc", margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_c2, use_container_width=True)

    # Units sold by category
    fig_units = px.bar(df_cat.sort_values("units_sold", ascending=False),
                       x="category", y="units_sold", color="category",
                       title="Units Sold by Category",
                       color_discrete_sequence=px.colors.qualitative.Set2)
    fig_units.update_layout(height=300, showlegend=False,
                             plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                             margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_units, use_container_width=True)

    st.subheader("Full Product Table (Top 30)")
    df_disp = df_prod.copy()
    df_disp["revenue"]      = df_disp["revenue"].map("£{:,.2f}".format)
    df_disp["gross_profit"] = df_disp["gross_profit"].map("£{:,.2f}".format)
    df_disp["unit_price"]   = df_disp["unit_price"].map("£{:.2f}".format)
    df_disp["margin_pct"]   = df_disp["margin_pct"].map("{:.1f}%".format)
    st.dataframe(df_disp, use_container_width=True, hide_index=True)


# ================================================================== #
#  TAB 4 — GEOGRAPHY                                                   #
# ================================================================== #
with tab4:
    st.subheader("Revenue by Country")
    country_sql = """
    SELECT c.city AS country, c.region,
        COUNT(DISTINCT c.customer_id) AS customers,
        COUNT(DISTINCT o.order_id) AS orders,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue,
        ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount))
              /NULLIF(COUNT(DISTINCT c.customer_id),0),2) AS revenue_per_customer
    FROM customers c JOIN orders o ON c.customer_id=o.customer_id
    JOIN order_items oi ON o.order_id=oi.order_id
    WHERE o.status='Delivered'
    GROUP BY c.city ORDER BY revenue DESC LIMIT 20
    """
    df_country = qry(country_sql)

    cl, cr = st.columns([2, 1])
    with cl:
        fig_co = px.bar(df_country, x="revenue", y="country", color="region",
                         orientation="h", title="Top 20 Countries by Revenue",
                         color_discrete_sequence=px.colors.qualitative.Set2,
                         hover_data=["customers","orders"])
        fig_co.update_layout(height=520, yaxis=dict(autorange="reversed"),
                              xaxis=dict(tickprefix="£",tickformat=",.0f"),
                              plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_co, use_container_width=True)

    with cr:
        region_sql = """
        SELECT c.region,
            COUNT(DISTINCT c.customer_id) AS customers,
            ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue
        FROM customers c JOIN orders o ON c.customer_id=o.customer_id
        JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.status='Delivered' GROUP BY c.region ORDER BY revenue DESC
        """
        df_reg = qry(region_sql)
        fig_rp = px.pie(df_reg, values="revenue", names="region", hole=0.5,
                         title="Revenue Share by Region",
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig_rp.update_layout(height=350, margin=dict(l=0,r=0,t=40,b=0),
                              plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc")
        st.plotly_chart(fig_rp, use_container_width=True)

    # Revenue per customer by region
    fig_rpc = px.bar(df_reg, x="region", y=df_reg["revenue"]/df_reg["customers"],
                     color="region", title="Revenue per Customer by Region",
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     labels={"y":"Revenue per Customer (£)"})
    fig_rpc.update_layout(height=300, showlegend=False,
                           yaxis=dict(tickprefix="£",tickformat=",.0f"),
                           plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                           margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_rpc, use_container_width=True)

    st.subheader("Country Detail Table")
    df_ct = df_country.copy()
    df_ct["revenue"]              = df_ct["revenue"].map("£{:,.0f}".format)
    df_ct["revenue_per_customer"] = df_ct["revenue_per_customer"].map("£{:,.0f}".format)
    st.dataframe(df_ct, use_container_width=True, hide_index=True)


# ================================================================== #
#  TAB 5 — FORECAST                                                    #
# ================================================================== #
with tab5:
    fc_path  = os.path.join(PROC_DIR, "sales_forecast.csv")
    met_path = os.path.join(PROC_DIR, "model_metrics.csv")

    if not os.path.exists(fc_path):
        st.info("Run `python setup.py` first to generate the forecast.")
    else:
        df_fc  = pd.read_csv(fc_path)
        df_met = pd.read_csv(met_path)

        hist_sql = """
        SELECT strftime('%Y-%m',o.order_date) AS year_month,
               ROUND(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),2) AS revenue
        FROM orders o JOIN order_items oi ON o.order_id=oi.order_id
        WHERE o.status='Delivered' GROUP BY year_month ORDER BY year_month
        """
        df_hist = qry(hist_sql)

        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=df_hist["year_month"], y=df_hist["revenue"],
                                    mode="lines+markers", name="Historical Revenue",
                                    line=dict(color="#1a6eb5", width=2.5),
                                    fill="tozeroy", fillcolor="rgba(26,110,181,0.12)"))
        fig_f.add_trace(go.Scatter(x=df_fc["year_month"], y=df_fc["forecast"],
                                    mode="lines+markers", name="6-Month Forecast",
                                    line=dict(color="#27ae60", width=2.5, dash="dot"),
                                    marker=dict(symbol="diamond", size=8)))
        fig_f.add_trace(go.Scatter(x=df_fc["year_month"],
                                    y=df_fc["forecast"]*1.10, mode="lines",
                                    line=dict(width=0), showlegend=False))
        fig_f.add_trace(go.Scatter(x=df_fc["year_month"],
                                    y=df_fc["forecast"]*0.90, mode="lines",
                                    fill="tonexty", fillcolor="rgba(39,174,96,0.15)",
                                    line=dict(width=0), name="±10% Band"))
        fig_f.update_layout(title="Revenue Forecast — Historical & 6-Month Projection",
                             height=420, plot_bgcolor="#f7f9fc", paper_bgcolor="#f7f9fc",
                             yaxis=dict(tickprefix="£",tickformat=",.0f"),
                             legend=dict(orientation="h",y=1.08),
                             margin=dict(l=0,r=0,t=60,b=0))
        st.plotly_chart(fig_f, use_container_width=True)

        st.subheader("Model Performance")
        mc1, mc2 = st.columns([2,1])
        with mc1:
            fig_mc = go.Figure()
            for metric, color in [("RMSE","#1a6eb5"),("MAE","#f58220")]:
                fig_mc.add_trace(go.Bar(x=df_met["model"], y=df_met[metric],
                                         name=metric, marker_color=color, opacity=0.8))
            fig_mc.update_layout(barmode="group", title="RMSE & MAE by Model",
                                  height=300, plot_bgcolor="#f7f9fc",
                                  paper_bgcolor="#f7f9fc",
                                  yaxis=dict(tickprefix="£",tickformat=",.0f"),
                                  margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig_mc, use_container_width=True)

        with mc2:
            dm = df_met.copy()
            dm["RMSE"] = dm["RMSE"].map("£{:,.0f}".format)
            dm["MAE"]  = dm["MAE"].map("£{:,.0f}".format)
            dm["MAPE"] = dm["MAPE"].map("{:.1f}%".format)
            dm["R2"]   = dm["R2"].map("{:.3f}".format)
            st.dataframe(dm[["model","RMSE","MAE","MAPE","R2"]],
                         use_container_width=True, hide_index=True)

        st.subheader("6-Month Revenue Forecast")
        dfc = df_fc.copy()
        dfc["forecast"] = dfc["forecast"].map("£{:,.0f}".format)
        st.dataframe(dfc.rename(columns={"year_month":"Month","forecast":"Predicted Revenue"}),
                     use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("UCI Online Retail Dataset · UK Gift Wholesaler · Dec 2010–Dec 2011 · Built with Streamlit & Plotly")
