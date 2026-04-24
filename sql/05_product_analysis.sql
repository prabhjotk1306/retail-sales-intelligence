-- ============================================================
-- Product Analysis — Top Products, Category Performance, ABC
-- Demonstrates: RANK, DENSE_RANK, PERCENT_RANK, CASE, subqueries
-- ============================================================

-- Top products with revenue rank, margin, and sell-through
WITH product_stats AS (
    SELECT
        p.product_id,
        p.product_name,
        p.category,
        p.unit_price,
        p.unit_cost,
        COUNT(DISTINCT o.order_id)                                                 AS orders,
        SUM(oi.quantity)                                                            AS units_sold,
        ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)             AS revenue,
        ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost)), 2) AS gross_profit,
        ROUND(AVG(oi.discount) * 100, 2)                                            AS avg_discount_pct,
        COUNT(DISTINCT strftime('%Y-%m', o.order_date))                             AS months_with_sales
    FROM products    p
    JOIN order_items oi ON p.product_id  = oi.product_id
    JOIN orders      o  ON oi.order_id   = o.order_id
    WHERE o.status = 'Delivered'
    GROUP BY p.product_id
),
ranked AS (
    SELECT *,
        ROUND(100.0 * gross_profit / NULLIF(revenue, 0), 1)                    AS margin_pct,
        RANK()         OVER (ORDER BY revenue     DESC)                         AS revenue_rank,
        RANK()         OVER (ORDER BY gross_profit DESC)                        AS profit_rank,
        RANK()         OVER (ORDER BY units_sold  DESC)                         AS volume_rank,
        RANK()         OVER (PARTITION BY category ORDER BY revenue DESC)        AS rank_in_category,
        ROUND(PERCENT_RANK() OVER (ORDER BY revenue) * 100, 1)                  AS revenue_percentile,
        -- ABC Classification by revenue contribution
        CASE
            WHEN SUM(revenue) OVER (ORDER BY revenue DESC) /
                 SUM(revenue) OVER ()  <= 0.80 THEN 'A'
            WHEN SUM(revenue) OVER (ORDER BY revenue DESC) /
                 SUM(revenue) OVER ()  <= 0.95 THEN 'B'
            ELSE 'C'
        END                                                                      AS abc_class
    FROM product_stats
)
SELECT *
FROM ranked
ORDER BY revenue_rank
LIMIT 50;


-- -------------------------------------------------------
-- Category-level performance with cross-category rank
-- -------------------------------------------------------
SELECT
    p.category,
    COUNT(DISTINCT p.product_id)                                                    AS products,
    COUNT(DISTINCT o.order_id)                                                      AS orders,
    SUM(oi.quantity)                                                                 AS units_sold,
    ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2)                  AS revenue,
    ROUND(SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost)), 2)      AS gross_profit,
    ROUND(100.0 * SUM(oi.quantity * (oi.unit_price*(1-oi.discount) - p.unit_cost))
                / NULLIF(SUM(oi.quantity * oi.unit_price*(1-oi.discount)), 0), 1)   AS margin_pct,
    ROUND(AVG(oi.discount) * 100, 2)                                                AS avg_discount_pct,
    RANK() OVER (ORDER BY SUM(oi.quantity * oi.unit_price*(1-oi.discount)) DESC)    AS revenue_rank,
    ROUND(100.0 * SUM(oi.quantity * oi.unit_price*(1-oi.discount)) /
          SUM(SUM(oi.quantity * oi.unit_price*(1-oi.discount))) OVER (), 1)         AS revenue_share_pct
FROM products    p
JOIN order_items oi ON p.product_id  = oi.product_id
JOIN orders      o  ON oi.order_id   = o.order_id
WHERE o.status = 'Delivered'
GROUP BY p.category
ORDER BY revenue DESC;
