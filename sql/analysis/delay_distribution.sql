-- Computes delivery delay distribution stats for Olist delivered orders.
-- Delay (in days) = delivered_customer_date - estimated_delivery_date.
-- Positive value  : delayed delivery
-- Negative value  : early delivery

SELECT
  COUNT(*) AS delivered_order_count,
  AVG(delay_days) AS avg_delay_days,
  STDDEV_SAMP(delay_days) AS stddev_delay_days,
  MIN(delay_days) AS min_delay_days,
  MAX(delay_days) AS max_delay_days
FROM (
  SELECT
    DATE_DIFF(
      DATE(order_delivered_customer_date),
      DATE(order_estimated_delivery_date),
      DAY
    ) AS delay_days
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_orders`
  WHERE order_status = 'delivered'
    AND order_delivered_customer_date IS NOT NULL
    AND order_estimated_delivery_date IS NOT NULL
);
