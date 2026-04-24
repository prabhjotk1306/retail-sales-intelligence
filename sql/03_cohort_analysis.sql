-- ============================================================
-- Monthly Cohort Retention Analysis
-- Demonstrates: Date functions, self-joins, CTEs, pivoting logic
-- ============================================================

WITH first_order AS (
    -- Identify each customer's acquisition cohort (first purchase month)
    SELECT
        customer_id,
        strftime('%Y-%m', MIN(order_date)) AS cohort_month
    FROM orders
    WHERE status = 'Delivered'
    GROUP BY customer_id
),

monthly_activity AS (
    -- All (customer, month) pairs where they placed a delivered order
    SELECT DISTINCT
        o.customer_id,
        strftime('%Y-%m', o.order_date) AS activity_month
    FROM orders o
    WHERE o.status = 'Delivered'
),

cohort_activity AS (
    -- Tag each activity with the customer's cohort and month offset
    SELECT
        f.cohort_month,
        ma.customer_id,
        (
            (CAST(strftime('%Y', ma.activity_month || '-01') AS INT) -
             CAST(strftime('%Y', f.cohort_month  || '-01') AS INT)) * 12 +
            (CAST(strftime('%m', ma.activity_month || '-01') AS INT) -
             CAST(strftime('%m', f.cohort_month  || '-01') AS INT))
        ) AS month_offset
    FROM monthly_activity ma
    JOIN first_order       f  ON ma.customer_id = f.customer_id
),

cohort_sizes AS (
    -- How many customers were acquired in each cohort month
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_size
    FROM first_order
    GROUP BY cohort_month
)

SELECT
    ca.cohort_month,
    cs.cohort_size,
    ca.month_offset,
    COUNT(DISTINCT ca.customer_id)                                             AS active_customers,
    ROUND(
        100.0 * COUNT(DISTINCT ca.customer_id) / cs.cohort_size, 1
    )                                                                           AS retention_pct,
    -- Revenue from this cohort in this period
    ROUND(
        SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2
    )                                                                           AS cohort_revenue
FROM cohort_activity ca
JOIN cohort_sizes    cs  ON ca.cohort_month = cs.cohort_month
JOIN orders          o   ON ca.customer_id  = o.customer_id
                        AND strftime('%Y-%m', o.order_date) =
                            strftime('%Y-%m',
                                date(ca.cohort_month || '-01', '+' || ca.month_offset || ' months'))
JOIN order_items     oi  ON o.order_id = oi.order_id
WHERE ca.month_offset BETWEEN 0 AND 11
  AND o.status = 'Delivered'
GROUP BY ca.cohort_month, ca.month_offset
ORDER BY ca.cohort_month, ca.month_offset;
