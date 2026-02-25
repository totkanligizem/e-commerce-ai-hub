-- FAZ 2 improvement: calibration + precision@k tracking for churn model

CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.churn_calibration_report` AS
WITH scored AS (
  SELECT
    p.user_id,
    p.risk_score,
    t.churn_label AS actual_label
  FROM `e-commerce-ai-hub-487113.ai_hub_core.churn_predictions` p
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training` t
    ON t.user_id = p.user_id
),
buckets AS (
  SELECT
    user_id,
    risk_score,
    actual_label,
    NTILE(10) OVER (ORDER BY risk_score DESC) AS bucket_id
  FROM scored
)
SELECT
  bucket_id,
  COUNT(*) AS sample_size,
  ROUND(AVG(risk_score), 6) AS avg_predicted_prob,
  ROUND(AVG(CAST(actual_label AS FLOAT64)), 6) AS actual_positive_rate,
  ROUND(ABS(AVG(risk_score) - AVG(CAST(actual_label AS FLOAT64))), 6) AS calibration_gap,
  CURRENT_TIMESTAMP() AS evaluated_at
FROM buckets
GROUP BY bucket_id
ORDER BY bucket_id;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.churn_precision_at_k` AS
WITH scored AS (
  SELECT
    p.user_id,
    p.risk_score,
    t.churn_label AS actual_label,
    ROW_NUMBER() OVER (ORDER BY p.risk_score DESC) AS rn,
    COUNT(*) OVER () AS total_n
  FROM `e-commerce-ai-hub-487113.ai_hub_core.churn_predictions` p
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training` t
    ON t.user_id = p.user_id
),
k_table AS (
  SELECT 1 AS k_percent UNION ALL
  SELECT 5 UNION ALL
  SELECT 10 UNION ALL
  SELECT 20
)
SELECT
  k.k_percent,
  COUNTIF(s.rn <= CAST(CEIL(s.total_n * (k.k_percent / 100.0)) AS INT64)) AS selected_rows,
  ROUND(
    SAFE_DIVIDE(
      SUM(IF(s.rn <= CAST(CEIL(s.total_n * (k.k_percent / 100.0)) AS INT64), s.actual_label, 0)),
      COUNTIF(s.rn <= CAST(CEIL(s.total_n * (k.k_percent / 100.0)) AS INT64))
    ),
    6
  ) AS precision_at_k,
  CURRENT_TIMESTAMP() AS evaluated_at
FROM scored s
CROSS JOIN k_table k
GROUP BY k.k_percent
ORDER BY k.k_percent;
