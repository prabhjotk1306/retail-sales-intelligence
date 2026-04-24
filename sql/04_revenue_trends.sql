-- ============================================================
-- Revenue Trends — Monthly, Quarterly, YoY
-- Demonstrates: Running totals, MoM %, YoY %, LAG, SUM OVER()
-- ============================================================

-- Monthly with MoM growth and running total
WITH monthly AS (
    SELECT
        strftime('%Y-%m', o.order_date)           AS year_month,
        strftime('%Y',    o.order_date)           AS year,
        CAST(strftime('%m', o.order_date) AS INT)  AS month,
        COUNT(DISTINCT o.order_id)                 AS total_orders,
        COUNT(DISTINCT o.customer_id)              AS unique_customers,
        SUM(oi.quantity)                           AS units_sold,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)          AS revenue,
        ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost)), 2) AS gross_profit,
        ROUND(AVG(oi.discount) * 100, 2)          AS avg_discount_pct
    FROM orders      o
    JOIN order_items oi ON o.order_id   = oi.order_id
    JOIN products    p  ON oi.product_id = p.product_id
    WHERE o.status = 'Delivered'
    GROUP BY year_month
)
SELECT
    year_month,
    year,
    month,
    total_orders,
    unique_customers,
    units_sold,
    revenue,
    gross_profit,
    ROUND(100.0 * gross_profit / NULLIF(revenue, 0), 1)                         AS gross_margin_pct,
    avg_discount_pct,
    -- Month-over-month absolute and percent change
    ROUND(revenue - LAG(revenue) OVER (ORDER BY year_month), 2)                 AS mom_change,
    ROUND(
        100.0 * (revenue - LAG(revenue) OVER (ORDER BY year_month))
        / NULLIF(LAG(revenue) OVER (ORDER BY year_month), 0), 1
    )                                                                            AS mom_pct_change,
    -- Year-over-year (12-month lag)
    ROUND(
        100.0 * (revenue - LAG(revenue, 12) OVER (ORDER BY year_month))
        / NULLIF(LAG(revenue, 12) OVER (ORDER BY year_month), 0), 1
    )                                                                            AS yoy_pct_change,
    -- Cumulative revenue within the year
    ROUND(SUM(revenue) OVER (PARTITION BY year ORDER BY year_month), 2)         AS ytd_revenue,
    -- All-time running total
    ROUND(SUM(revenue) OVER (ORDER BY year_month), 2)                           AS cumulative_revenue
FROM monthly
ORDER BY year_month;


-- -------------------------------------------------------
-- Quarterly summary
-- -------------------------------------------------------
SELECT
    strftime('%Y', o.order_date)    AS year,
    CASE
        WHEN CAST(strftime('%m', o.order_date) AS INT) BETWEEN 1  AND 3  THEN 'Q1'
        WHEN CAST(strftime('%m', o.order_date) AS INT) BETWEEN 4  AND 6  THEN 'Q2'
        WHEN CAST(strftime('%m', o.order_date) AS INT) BETWEEN 7  AND 9  THEN 'Q3'
        ELSE 'Q4'
    END                             AS quarter,
    COUNT(DISTINCT o.order_id)      AS orders,
    COUNT(DISTINCT o.customer_id)   AS customers,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue,
    ROUND(AVG(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS avg_order_value
FROM orders      o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.status = 'Delivered'
GROUP BY year, quarter
ORDER BY year, quarter;
