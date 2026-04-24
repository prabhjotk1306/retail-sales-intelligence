"""
SQLite database layer — creates schema, loads CSVs, and exposes
all analytical SQL queries as Python methods returning DataFrames.
"""

import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "retail.db")
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


class RetailDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.conn    = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._enable_pragmas()

    def _enable_pragmas(self):
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self.conn.execute("PRAGMA cache_size=-64000;")

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    def create_schema(self):
        ddl = """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id       TEXT PRIMARY KEY,
            customer_name     TEXT NOT NULL,
            email             TEXT,
            city              TEXT,
            region            TEXT,
            registration_date TEXT
        );

        CREATE TABLE IF NOT EXISTS products (
            product_id   TEXT PRIMARY KEY,
            product_name TEXT NOT NULL,
            category     TEXT NOT NULL,
            unit_price   REAL NOT NULL,
            unit_cost    REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id    TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            order_date  TEXT NOT NULL,
            ship_date   TEXT,
            ship_mode   TEXT,
            status      TEXT
        );

        CREATE TABLE IF NOT EXISTS order_items (
            item_id    TEXT PRIMARY KEY,
            order_id   TEXT NOT NULL REFERENCES orders(order_id),
            product_id TEXT NOT NULL REFERENCES products(product_id),
            quantity   INTEGER NOT NULL,
            unit_price REAL    NOT NULL,
            discount   REAL    DEFAULT 0.0
        );

        CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
        CREATE INDEX IF NOT EXISTS idx_orders_date     ON orders(order_date);
        CREATE INDEX IF NOT EXISTS idx_orders_status   ON orders(status);
        CREATE INDEX IF NOT EXISTS idx_items_order     ON order_items(order_id);
        CREATE INDEX IF NOT EXISTS idx_items_product   ON order_items(product_id);
        CREATE INDEX IF NOT EXISTS idx_products_cat    ON products(category);
        """
        self.conn.executescript(ddl)
        self.conn.commit()

    def load_csvs(self, raw_dir: str = RAW_DIR, verbose: bool = True):
        tables = ["customers", "products", "orders", "order_items"]
        for table in tables:
            path = os.path.join(raw_dir, f"{table}.csv")
            df   = pd.read_csv(path, dtype={"customer_id": str, "CustomerID": str})
            df.to_sql(table, self.conn, if_exists="replace", index=False)
            if verbose:
                print(f"  Loaded {table}: {len(df):,} rows")
        self.conn.commit()

    # ------------------------------------------------------------------ #
    #  Analytical Queries                                                  #
    # ------------------------------------------------------------------ #

    def revenue_trends(self) -> pd.DataFrame:
        sql = """
        WITH monthly AS (
            SELECT
                strftime('%Y-%m', o.order_date)           AS year_month,
                strftime('%Y',    o.order_date)           AS year,
                CAST(strftime('%m', o.order_date) AS INT)  AS month,
                COUNT(DISTINCT o.order_id)                 AS total_orders,
                COUNT(DISTINCT o.customer_id)              AS unique_customers,
                SUM(oi.quantity)                           AS units_sold,
                ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.status = 'Delivered'
            GROUP BY year_month
        )
        SELECT *,
            ROUND(revenue - LAG(revenue) OVER (ORDER BY year_month), 2)  AS mom_change,
            ROUND(
                100.0 * (revenue - LAG(revenue) OVER (ORDER BY year_month))
                / NULLIF(LAG(revenue) OVER (ORDER BY year_month), 0), 1
            )                                                              AS mom_pct_change,
            ROUND(SUM(revenue) OVER (ORDER BY year_month), 2)             AS running_total
        FROM monthly
        ORDER BY year_month
        """
        return self.query(sql)

    def revenue_by_category(self) -> pd.DataFrame:
        sql = """
        SELECT
            strftime('%Y-%m', o.order_date) AS year_month,
            p.category,
            COUNT(DISTINCT o.order_id)      AS orders,
            SUM(oi.quantity)                AS units_sold,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
        FROM orders o
        JOIN order_items oi ON o.order_id   = oi.order_id
        JOIN products    p  ON oi.product_id = p.product_id
        WHERE o.status = 'Delivered'
        GROUP BY year_month, p.category
        ORDER BY year_month, revenue DESC
        """
        return self.query(sql)

    def rfm_analysis(self) -> pd.DataFrame:
        sql = """
        WITH rfm_raw AS (
            SELECT
                c.customer_id,
                c.customer_name,
                c.region,
                c.city,
                COUNT(DISTINCT o.order_id)                                          AS frequency,
                ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)     AS monetary,
                CAST(JULIANDAY('2012-01-01') - JULIANDAY(MAX(o.order_date)) AS INT) AS recency_days,
                MAX(o.order_date) AS last_order_date,
                MIN(o.order_date) AS first_order_date
            FROM customers   c
            JOIN orders      o  ON c.customer_id = o.customer_id
            JOIN order_items oi ON o.order_id    = oi.order_id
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
            ROUND((r_score + f_score + m_score) / 3.0, 2) AS rfm_score
        FROM rfm_scored
        ORDER BY rfm_score DESC
        """
        return self.query(sql)

    def cohort_analysis(self) -> pd.DataFrame:
        sql = """
        WITH first_order AS (
            SELECT customer_id,
                   strftime('%Y-%m', MIN(order_date)) AS cohort_month
            FROM orders WHERE status = 'Delivered'
            GROUP BY customer_id
        ),
        monthly_activity AS (
            SELECT DISTINCT o.customer_id,
                            strftime('%Y-%m', o.order_date) AS activity_month
            FROM orders o WHERE o.status = 'Delivered'
        ),
        cohort_activity AS (
            SELECT f.cohort_month, ma.customer_id,
                (
                    (CAST(strftime('%Y', ma.activity_month || '-01') AS INT) -
                     CAST(strftime('%Y', f.cohort_month  || '-01') AS INT)) * 12 +
                    (CAST(strftime('%m', ma.activity_month || '-01') AS INT) -
                     CAST(strftime('%m', f.cohort_month  || '-01') AS INT))
                ) AS month_offset
            FROM monthly_activity ma
            JOIN first_order f ON ma.customer_id = f.customer_id
        ),
        cohort_sizes AS (
            SELECT cohort_month, COUNT(DISTINCT customer_id) AS sz
            FROM first_order GROUP BY cohort_month
        )
        SELECT
            ca.cohort_month,
            ca.month_offset,
            COUNT(DISTINCT ca.customer_id)                                        AS active_customers,
            cs.sz                                                                  AS cohort_size,
            ROUND(100.0 * COUNT(DISTINCT ca.customer_id) / cs.sz, 1)             AS retention_pct
        FROM cohort_activity ca
        JOIN cohort_sizes cs ON ca.cohort_month = cs.cohort_month
        WHERE ca.month_offset BETWEEN 0 AND 11
        GROUP BY ca.cohort_month, ca.month_offset
        ORDER BY ca.cohort_month, ca.month_offset
        """
        return self.query(sql)

    def top_products(self, top_n: int = 20) -> pd.DataFrame:
        sql = f"""
        SELECT
            p.product_id,
            p.product_name,
            p.category,
            p.unit_price,
            COUNT(DISTINCT oi.order_id)                                             AS orders,
            SUM(oi.quantity)                                                        AS units_sold,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)         AS revenue,
            ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost)),2) AS gross_profit,
            ROUND(100.0 * SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                        / NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1) AS margin_pct,
            RANK() OVER (ORDER BY SUM(oi.quantity*oi.unit_price*(1-oi.discount)) DESC) AS revenue_rank
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        JOIN orders   o ON oi.order_id   = o.order_id
        WHERE o.status = 'Delivered'
        GROUP BY p.product_id
        ORDER BY revenue DESC
        LIMIT {top_n}
        """
        return self.query(sql)

    def category_performance(self) -> pd.DataFrame:
        sql = """
        SELECT
            p.category,
            COUNT(DISTINCT p.product_id)                                               AS products,
            COUNT(DISTINCT o.order_id)                                                 AS orders,
            SUM(oi.quantity)                                                            AS units_sold,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)             AS revenue,
            ROUND(SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost)),2)      AS gross_profit,
            ROUND(100.0*SUM(oi.quantity*(oi.unit_price*(1-oi.discount)-p.unit_cost))
                       /NULLIF(SUM(oi.quantity*oi.unit_price*(1-oi.discount)),0),1)    AS margin_pct,
            ROUND(AVG(oi.discount)*100, 2)                                              AS avg_discount_pct
        FROM products    p
        JOIN order_items oi ON p.product_id  = oi.product_id
        JOIN orders      o  ON oi.order_id   = o.order_id
        WHERE o.status = 'Delivered'
        GROUP BY p.category
        ORDER BY revenue DESC
        """
        return self.query(sql)

    def customer_ltv(self) -> pd.DataFrame:
        sql = """
        SELECT
            c.customer_id,
            c.customer_name,
            c.region,
            c.registration_date,
            COUNT(DISTINCT o.order_id)                                          AS total_orders,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)     AS total_spend,
            ROUND(AVG(sub.order_val), 2)                                        AS avg_order_value,
            MAX(o.order_date)                                                   AS last_order_date
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN (
            SELECT order_id, SUM(quantity*unit_price*(1-discount)) AS order_val
            FROM order_items GROUP BY order_id
        ) sub ON o.order_id = sub.order_id
        WHERE o.status = 'Delivered'
        GROUP BY c.customer_id
        ORDER BY total_spend DESC
        """
        return self.query(sql)

    def region_performance(self) -> pd.DataFrame:
        sql = """
        SELECT
            c.region,
            COUNT(DISTINCT c.customer_id)                                          AS customers,
            COUNT(DISTINCT o.order_id)                                             AS orders,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)        AS revenue,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount))
                  / NULLIF(COUNT(DISTINCT c.customer_id), 0), 2)                   AS revenue_per_customer
        FROM customers c
        JOIN orders      o  ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id    = oi.order_id
        WHERE o.status = 'Delivered'
        GROUP BY c.region
        ORDER BY revenue DESC
        """
        return self.query(sql)

    def order_status_summary(self) -> pd.DataFrame:
        sql = """
        SELECT status, COUNT(*) AS orders,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
        FROM orders GROUP BY status ORDER BY orders DESC
        """
        return self.query(sql)

    def top_countries(self, top_n: int = 10) -> pd.DataFrame:
        sql = f"""
        SELECT
            c.city AS country,
            c.region,
            COUNT(DISTINCT c.customer_id)                                      AS customers,
            COUNT(DISTINCT o.order_id)                                         AS orders,
            ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)    AS revenue
        FROM customers c
        JOIN orders      o  ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id    = oi.order_id
        WHERE o.status = 'Delivered'
        GROUP BY c.city
        ORDER BY revenue DESC
        LIMIT {top_n}
        """
        return self.query(sql)

    def close(self):
        self.conn.close()


def build_database(verbose: bool = True) -> "RetailDB":
    db = RetailDB()
    if verbose:
        print("Creating schema...")
    db.create_schema()
    if verbose:
        print("Loading CSVs into SQLite...")
    db.load_csvs(verbose=verbose)
    if verbose:
        print(f"Database ready at: {DB_PATH}")
    return db
