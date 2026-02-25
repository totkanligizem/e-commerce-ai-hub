-- Business Question Pack (FAZ 2 extension)
-- This file stores reusable SQL blocks for core operations questions.

-- 1) Which categories are best for fast delivery and low freight?
SELECT
  title AS category_or_product,
  AVG(CAST(REGEXP_EXTRACT(content, r'Avg freight: ([0-9]+\\.?[0-9]*)') AS FLOAT64)) AS avg_freight
FROM `e-commerce-ai-hub-487113.ai_hub_core.product_embeddings`
GROUP BY category_or_product
ORDER BY avg_freight ASC
LIMIT 20;

-- 2) Which customers are top churn intervention candidates?
SELECT
  user_id,
  risk_score,
  predicted_label,
  days_since_last_order,
  gross_revenue_180d
FROM `e-commerce-ai-hub-487113.ai_hub_core.churn_predictions`
QUALIFY ROW_NUMBER() OVER (ORDER BY risk_score DESC) <= 200;

-- 3) Which routes create highest delay risk?
SELECT
  customer_state,
  seller_state,
  ROUND(AVG(predicted_delay_days), 3) AS avg_predicted_delay_days,
  COUNT(*) AS order_cnt
FROM `e-commerce-ai-hub-487113.ai_hub_core.delay_predictions`
GROUP BY customer_state, seller_state
HAVING COUNT(*) >= 20
ORDER BY avg_predicted_delay_days DESC
LIMIT 30;

-- 4) Which model performs better for delay prediction?
SELECT *
FROM `e-commerce-ai-hub-487113.ai_hub_core.delay_model_eval_compare`
ORDER BY rmse ASC;
