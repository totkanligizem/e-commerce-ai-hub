-- FAZ 2 improvement: stronger tail-risk coverage for delivery delay
-- Model 2/2: Boosted Tree Regressor

CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_bt_model`
OPTIONS(
  MODEL_TYPE = 'BOOSTED_TREE_REGRESSOR',
  INPUT_LABEL_COLS = ['delay_days'],
  DATA_SPLIT_METHOD = 'RANDOM',
  DATA_SPLIT_EVAL_FRACTION = 0.2,
  MAX_ITERATIONS = 50,
  SUBSAMPLE = 0.8,
  MIN_TREE_CHILD_WEIGHT = 1,
  EARLY_STOP = TRUE,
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


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.delay_predictions_boosted` AS
SELECT
  pred.order_id,
  pred.predicted_delay_days,
  pred.customer_state,
  pred.seller_state,
  pred.promised_delivery_days,
  pred.item_count,
  pred.total_payment_value,
  CURRENT_TIMESTAMP() AS scored_at
FROM ML.PREDICT(
  MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_bt_model`,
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


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.delay_model_eval_compare` AS
WITH linear_eval AS (
  SELECT
    'delay_prediction_model' AS model_name,
    mean_absolute_error AS mae,
    SQRT(mean_squared_error) AS rmse,
    r2_score
  FROM ML.EVALUATE(
    MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_model`
  )
),
boosted_eval AS (
  SELECT
    'delay_prediction_bt_model' AS model_name,
    mean_absolute_error AS mae,
    SQRT(mean_squared_error) AS rmse,
    r2_score
  FROM ML.EVALUATE(
    MODEL `e-commerce-ai-hub-487113.ai_hub_core.delay_prediction_bt_model`
  )
)
SELECT * FROM linear_eval
UNION ALL
SELECT * FROM boosted_eval;
