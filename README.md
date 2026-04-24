# Retail Sales Intelligence Dashboard

A full-stack Data Analyst portfolio project built on **real transactional data** from a UK gift wholesaler (Dec 2010 – Dec 2011).

**Dataset:** UCI Online Retail — 541,909 real transactions, 4,372 customers, 3,665 products, 22,186 invoices across 38 countries.

**Stack:** Python · SQLite · Streamlit · Plotly · scikit-learn · pandas · seaborn

---

## Project Structure

```
retail-sales-intelligence/
├── data/
│   ├── raw/                  # Cleaned CSVs from UCI dataset
│   └── processed/            # Segmented customers, forecast output, model metrics
├── sql/
│   ├── 01_schema.sql         # Table definitions and indexes
│   ├── 02_rfm_segmentation.sql   # RFM with NTILE, CTEs, window functions
│   ├── 03_cohort_analysis.sql    # Month-over-month cohort retention
│   ├── 04_revenue_trends.sql     # MoM%, YoY%, running totals with LAG/SUM OVER
│   └── 05_product_analysis.sql   # ABC classification, RANK, PERCENT_RANK
├── src/
│   ├── data_loader.py        # UCI Online Retail loader & schema mapper
│   ├── database.py           # SQLite layer — schema, loaders, all analytical queries
│   ├── eda.py                # EDA plots (9 charts: trends, products, regions, AOV)
│   ├── segmentation.py       # RFM + K-Means (k=4) customer segmentation
│   └── forecasting.py        # Random Forest / Gradient Boosting / Ridge sales forecast
├── dashboard/
│   └── app.py                # Streamlit + Plotly dashboard (5 tabs)
├── reports/
│   └── static/               # Auto-generated PNG charts (25 total)
├── setup.py                  # One-command pipeline runner
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
The pipeline downloads it automatically. Or manually:
```bash
python -c "
import urllib.request, os
os.makedirs('data/raw', exist_ok=True)
urllib.request.urlretrieve(
  'https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx',
  'data/raw/online_retail.xlsx'
)
"
```

### 3. Run the full pipeline
```bash
python setup.py
```
This will:
- Load and clean 541K real transactions from the Excel file
- Map to a normalized SQLite schema (customers, products, orders, order_items)
- Run EDA and save 9 static charts
- Perform RFM segmentation (K-Means, k=4) and save 5 charts
- Train 4 forecasting models and produce a 6-month forecast
- Save everything to data/ and reports/

### 4. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Dataset

**UCI Online Retail Dataset** — Real transaction data from a UK-based online gift wholesaler.

| Metric | Value |
|---|---|
| Raw transactions | 541,909 |
| Clean transactions (with CustomerID) | 406,789 |
| Unique customers | 4,372 |
| Unique products | 3,665 |
| Invoices | 22,186 |
| Date range | Dec 2010 – Dec 2011 |
| Countries | 38 |
| Total revenue | £8.9M |

---

## Key Analytical Components

### SQL Skills
| Query | Techniques |
|---|---|
| RFM Segmentation | CTEs, `NTILE()`, window functions, `CASE` |
| Cohort Retention | Date arithmetic, multi-level CTEs |
| Revenue Trends | `LAG()`, `SUM() OVER()`, `PARTITION BY`, MoM/YoY |
| Product ABC Analysis | `RANK()`, `PERCENT_RANK()`, subqueries |

### Machine Learning
- **Customer Segmentation** — StandardScaler → K-Means (k=4) → Champions / Loyal / At-Risk / Lost
- **Sales Forecasting** — Lag + rolling-mean + calendar features → 4 models (RF, GBM, Ridge, Linear)
- **Evaluation** — MAE, RMSE, R², MAPE on held-out test set

### Dashboard Tabs
| Tab | Content |
|---|---|
| Overview | KPI cards · Revenue trend · MoM% bar · Category stacked area |
| Customers | RFM scatter · Cohort heatmap · Segment profile · Top 20 LTV |
| Products | Top 15 products · Category margin · Revenue vs margin scatter |
| Geography | Top 20 countries · Revenue by region · Revenue per customer |
| Forecast | 6-month projection · ±10% confidence band · Model comparison |
