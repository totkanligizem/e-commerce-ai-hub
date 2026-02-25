-- FAZ 2 / ML-01 - Customer churn model (BQML logistic regression)

DECLARE min_training_rows INT64 DEFAULT 100;

ASSERT (
  SELECT COUNT(*)
  FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training`
) >= min_training_rows
AS 'Churn training veri sözleşmesi ihlali: vw_churn_training satır sayısı beklenen minimumun altında.';

ASSERT (
  SELECT COUNT(*)
  FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training` t
  LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.thelook_users_clean` u
    ON CAST(u.user_id AS STRING) = CAST(t.user_id AS STRING)
  WHERE u.user_id IS NULL
) = 0
AS 'Churn training veri sözleşmesi ihlali: vw_churn_training içinde TheLook dışı kullanıcı tespit edildi.';

CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.churn_model`
OPTIONS(
  MODEL_TYPE = 'LOGISTIC_REG',
  INPUT_LABEL_COLS = ['churn_label'],
  DATA_SPLIT_METHOD = 'RANDOM',
  DATA_SPLIT_EVAL_FRACTION = 0.2,
  MAX_ITERATIONS = 30,
  AUTO_CLASS_WEIGHTS = TRUE,
  L2_REG = 1.0,
  ENABLE_GLOBAL_EXPLAIN = TRUE
) AS
SELECT
  gender,
  state,
  traffic_source,
  age,
  user_tenure_days,
  order_count_lifetime,
  order_count_90d,
  order_count_180d,
  returned_order_count_lifetime,
  gross_revenue_lifetime,
  gross_revenue_180d,
  avg_item_sale_price,
  returned_item_count_lifetime,
  sessions_90d,
  cart_events_90d,
  purchase_events_90d,
  avg_order_value,
  churn_label
FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training`;


-- Evaluation output (run manually after training if needed)
-- SELECT * FROM ML.EVALUATE(
--   MODEL `e-commerce-ai-hub-487113.ai_hub_core.churn_model`
-- );


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.churn_predictions` AS
SELECT
  pred.user_id,
  pred.predicted_churn_label AS predicted_label,
  COALESCE(
    (SELECT p.prob FROM UNNEST(pred.predicted_churn_label_probs) p WHERE p.label = 1),
    0.0
  ) AS risk_score,
  src.days_since_last_order,
  pred.order_count_90d,
  pred.gross_revenue_180d,
  pred.sessions_90d,
  CURRENT_TIMESTAMP() AS scored_at
FROM ML.PREDICT(
  MODEL `e-commerce-ai-hub-487113.ai_hub_core.churn_model`,
  (
    SELECT
      user_id,
      gender,
      state,
      traffic_source,
      age,
      user_tenure_days,
      order_count_lifetime,
      order_count_90d,
      order_count_180d,
      returned_order_count_lifetime,
      gross_revenue_lifetime,
      gross_revenue_180d,
      avg_item_sale_price,
      returned_item_count_lifetime,
      sessions_90d,
      cart_events_90d,
      purchase_events_90d,
      avg_order_value
    FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training`
  )
) pred
JOIN `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training` src
  ON src.user_id = pred.user_id;
