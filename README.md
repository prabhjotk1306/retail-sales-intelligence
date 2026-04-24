# Retail Sales Intelligence Dashboard

A full-stack Data Analyst portfolio project demonstrating:
**SQL (complex queries) · Python (EDA + ML) · Streamlit Dashboard · Customer Segmentation · Sales Forecasting**

---

## Project Structure

```
retail-sales-intelligence/
├── data/
│   ├── raw/                  # Generated CSVs (customers, products, orders, order_items)
│   └── processed/            # Segmented customers, forecast output, model metrics
├── sql/
│   ├── 01_schema.sql         # Table definitions and indexes
│   ├── 02_rfm_segmentation.sql   # RFM with NTILE, CTEs, window functions
│   ├── 03_cohort_analysis.sql    # Month-over-month cohort retention
│   ├── 04_revenue_trends.sql     # MoM%, YoY%, running totals with LAG/SUM OVER
│   └── 05_product_analysis.sql   # ABC classification, RANK, PERCENT_RANK
├── src/
│   ├── data_generator.py     # Synthetic retail data (~2k customers, 15k orders)
│   ├── database.py           # SQLite layer — schema, loaders, all analytical queries
│   ├── eda.py                # EDA plots (revenue trends, top products, AOV distribution)
│   ├── segmentation.py       # RFM + K-Means (k=4) customer segmentation
│   └── forecasting.py        # Random Forest / Gradient Boosting / Ridge sales forecast
├── dashboard/
│   └── app.py                # Streamlit interactive dashboard (4 tabs)
├── reports/
│   └── static/               # Auto-generated PNG plots (15 charts)
├── setup.py                  # One-command pipeline runner
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python setup.py
```
This will:
- Generate 2,000 customers · 150 products · 15,000 orders · ~35,000 order items
- Build a SQLite database (`data/retail.db`)
- Run EDA and save 7 static plots
- Perform RFM segmentation (K-Means, k=4) and save 5 plots
- Train 4 forecasting models, evaluate them, and save 3 plots + forecast CSV

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Key Analytical Components

### SQL Skills Demonstrated
| Query | Techniques |
|---|---|
| RFM Segmentation | CTEs, `NTILE()`, window functions, `CASE` |
| Cohort Retention | Date arithmetic, multi-level CTEs, self-join pattern |
| Revenue Trends | `LAG()`, `SUM() OVER()`, `PARTITION BY`, YoY / MoM |
| Product Analysis | `RANK()`, `PERCENT_RANK()`, ABC classification, subqueries |

### Machine Learning
- **Customer Segmentation**: StandardScaler → K-Means (k=4) → Champions / Loyal / At-Risk / Lost
- **Sales Forecasting**: Lag features + rolling means + calendar features → 4 models compared (RF, GBM, Ridge, Linear)
- **Evaluation**: MAE, RMSE, R², MAPE on held-out 3-month test set

### Dashboard (Streamlit + Plotly)
| Tab | Content |
|---|---|
| Overview | KPI cards · Revenue trend · Category stacked area · Region breakdown |
| Customer Analysis | RFM scatter · Cohort heatmap · Segment profile · Top 20 LTV customers |
| Product Analysis | Top 15 products · Category margin · Price vs discount scatter · Full table |
| Sales Forecast | 6-month projection · ±10% confidence band · Model comparison table |

---

## Dataset

Synthetic data generated with `Faker` — realistic names, cities, seasonal order patterns, product categories, discount tiers, and shipping modes. No external download required.

---

## Skills Covered (from JD)

- Complex SQL queries (window functions, CTEs, aggregations)
- Python data manipulation (pandas, numpy)
- Machine learning (scikit-learn — K-Means, Random Forest, Gradient Boosting)
- Visualization (matplotlib, seaborn, Plotly)
- Presenting insights (dashboard with business KPIs and narrative charts)
