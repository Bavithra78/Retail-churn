-- Flattened customer-level view built from raw transactions.
SELECT customer_id,
       COUNT(DISTINCT invoice_no)      AS orders,
       SUM(quantity)                   AS items,
       ROUND(SUM(quantity * unit_price)::numeric, 2) AS revenue,
       MIN(invoice_date)               AS first_purchase,
       MAX(invoice_date)               AS last_purchase
FROM (SELECT DISTINCT * FROM raw_transactions) AS t
WHERE customer_id IS NOT NULL
  AND invoice_no NOT LIKE 'C%'
  AND quantity > 0
  AND unit_price > 0
GROUP BY customer_id
ORDER BY revenue DESC;
