-- FAZ 2 - Operational model: delivery delay prediction (regression)

CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_model`
OPTIONS(
  MODEL_TYPE = 'LINEAR_REG',
  INPUT_LABEL_COLS = ['delay_days'],
  DATA_SPLIT_METHOD = 'RANDOM',
  DATA_SPLIT_EVAL_FRACTION = 0.2,
  MAX_ITERATIONS = 30,
  L2_REG = 1.0,
  ENABLE_GLOBAL_EXPLAIN = TRUE
) AS
SELECT
  customer_state,
  seller_state,
  purchase_hour,
  purchase_dayofweek,
  purchase_month,
  approval_lag_hours,
  promised_delivery_days,
  item_count,
  distinct_product_count,
  distinct_seller_count,
  gross_item_value,
  total_freight_value,
  avg_item_price,
  avg_product_weight_g,
  avg_product_volume_cm3,
  total_payment_value,
  max_installments,
  payment_type_count,
  delay_days
FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_delay_training`;


-- Evaluation output (run manually after training if needed)
-- SELECT * FROM ML.EVALUATE(
--   MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_model`
-- );


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.delay_predictions` AS
SELECT
  pred.order_id,
  pred.predicted_delay_days AS predicted_delay_days,
  pred.customer_state,
  pred.seller_state,
  pred.promised_delivery_days,
  pred.item_count,
  pred.total_payment_value,
  CURRENT_TIMESTAMP() AS scored_at
FROM ML.PREDICT(
  MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_model`,
  (
    SELECT
      order_id,
      customer_state,
      seller_state,
      purchase_hour,
      purchase_dayofweek,
      purchase_month,
      approval_lag_hours,
      promised_delivery_days,
      item_count,
      distinct_product_count,
      distinct_seller_count,
      gross_item_value,
      total_freight_value,
      avg_item_price,
      avg_product_weight_g,
      avg_product_volume_cm3,
      total_payment_value,
      max_installments,
      payment_type_count
    FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_delay_training`
  )
) pred;
