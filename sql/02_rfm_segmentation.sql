-- ============================================================
-- RFM Customer Segmentation
-- Demonstrates: CTEs, Window functions (NTILE, LAG), aggregation
-- ============================================================

WITH rfm_raw AS (
    -- Step 1: Calculate raw R, F, M values per customer
    SELECT
        c.customer_id,
        c.customer_name,
        c.region,
        c.city,
        COUNT(DISTINCT o.order_id)                                              AS frequency,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)         AS monetary,
        CAST(
            JULIANDAY('2025-01-01') - JULIANDAY(MAX(o.order_date))
        AS INT)                                                                  AS recency_days,
        MAX(o.order_date)                                                        AS last_order_date,
        MIN(o.order_date)                                                        AS first_order_date,
        COUNT(DISTINCT strftime('%Y-%m', o.order_date))                         AS active_months
    FROM customers   c
    JOIN orders      o  ON c.customer_id  = o.customer_id
    JOIN order_items oi ON o.order_id     = oi.order_id
    WHERE o.status = 'Delivered'
    GROUP BY c.customer_id, c.customer_name, c.region, c.city
),

rfm_scored AS (
    -- Step 2: Score 1-5 via NTILE window function
    --   Recency:  lower days = higher score (DESC)
    --   Frequency & Monetary: higher = higher score (ASC)
    SELECT *,
        NTILE(5) OVER (ORDER BY recency_days ASC)  AS r_score,  -- NOTE: ASC → recent = 5
        NTILE(5) OVER (ORDER BY frequency    ASC)  AS f_score,
        NTILE(5) OVER (ORDER BY monetary     ASC)  AS m_score
    FROM rfm_raw
),

rfm_final AS (
    -- Step 3: Composite score and segment label
    SELECT *,
        ROUND((r_score + f_score + m_score) / 3.0, 2) AS rfm_score,
        CASE
            WHEN (r_score + f_score + m_score) / 3.0 >= 4.0 THEN 'Champions'
            WHEN (r_score + f_score + m_score) / 3.0 >= 3.0 THEN 'Loyal'
            WHEN (r_score + f_score + m_score) / 3.0 >= 2.0 THEN 'At-Risk'
            ELSE 'Lost'
        END AS segment
    FROM rfm_scored
)

SELECT
    customer_id,
    customer_name,
    region,
    city,
    recency_days,
    frequency,
    ROUND(monetary, 2)        AS lifetime_value,
    last_order_date,
    first_order_date,
    active_months,
    r_score,
    f_score,
    m_score,
    rfm_score,
    segment,
    -- Rank within segment
    RANK() OVER (PARTITION BY segment ORDER BY monetary DESC) AS rank_in_segment
FROM rfm_final
ORDER BY rfm_score DESC, monetary DESC;
