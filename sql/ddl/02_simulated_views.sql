-- FAZ 2 - Feature engineering and RAG corpus layer

CREATE OR REPLACE VIEW `e-commerce-ai-hub-487113.ai_hub_core.vw_olist_order_financials` AS
WITH item_features AS (
  SELECT
    oi.order_id,
    COUNT(*) AS item_count,
    COUNT(DISTINCT oi.product_id) AS distinct_product_count,
    COUNT(DISTINCT oi.seller_id) AS distinct_seller_count,
    SUM(oi.price) AS gross_item_value,
    SUM(oi.freight_value) AS total_freight_value,
    AVG(oi.price) AS avg_item_price,
    AVG(p.product_weight_g) AS avg_product_weight_g,
    AVG(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS avg_product_volume_cm3
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_order_items` oi
  LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.olist_products` p
    ON p.product_id = oi.product_id
  GROUP BY oi.order_id
),
payment_features AS (
  SELECT
    order_id,
    SUM(payment_value) AS total_payment_value,
    MAX(payment_installments) AS max_installments,
    COUNT(DISTINCT payment_type) AS payment_type_count
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_order_payments`
  GROUP BY order_id
),
seller_features AS (
  SELECT
    oi.order_id,
    ANY_VALUE(s.seller_state) AS seller_state
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_order_items` oi
  LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.olist_sellers` s
    ON s.seller_id = oi.seller_id
  GROUP BY oi.order_id
)
SELECT
  o.order_id,
  o.customer_id,
  c.customer_unique_id,
  c.customer_state,
  COALESCE(sf.seller_state, 'NA') AS seller_state,
  EXTRACT(HOUR FROM o.order_purchase_timestamp) AS purchase_hour,
  EXTRACT(DAYOFWEEK FROM o.order_purchase_timestamp) AS purchase_dayofweek,
  EXTRACT(MONTH FROM o.order_purchase_timestamp) AS purchase_month,
  IF(
    o.order_approved_at IS NOT NULL,
    TIMESTAMP_DIFF(o.order_approved_at, o.order_purchase_timestamp, HOUR),
    NULL
  ) AS approval_lag_hours,
  DATE_DIFF(DATE(o.order_estimated_delivery_date), DATE(o.order_purchase_timestamp), DAY) AS promised_delivery_days,
  IFNULL(i.item_count, 0) AS item_count,
  IFNULL(i.distinct_product_count, 0) AS distinct_product_count,
  IFNULL(i.distinct_seller_count, 0) AS distinct_seller_count,
  IFNULL(i.gross_item_value, 0.0) AS gross_item_value,
  IFNULL(i.total_freight_value, 0.0) AS total_freight_value,
  IFNULL(i.avg_item_price, 0.0) AS avg_item_price,
  IFNULL(i.avg_product_weight_g, 0.0) AS avg_product_weight_g,
  IFNULL(i.avg_product_volume_cm3, 0.0) AS avg_product_volume_cm3,
  IFNULL(p.total_payment_value, 0.0) AS total_payment_value,
  IFNULL(p.max_installments, 0) AS max_installments,
  IFNULL(p.payment_type_count, 0) AS payment_type_count,
  DATE_DIFF(
    DATE(o.order_delivered_customer_date),
    DATE(o.order_estimated_delivery_date),
    DAY
  ) AS delay_days
FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_orders` o
LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.olist_customers` c
  ON c.customer_id = o.customer_id
LEFT JOIN item_features i
  ON i.order_id = o.order_id
LEFT JOIN payment_features p
  ON p.order_id = o.order_id
LEFT JOIN seller_features sf
  ON sf.order_id = o.order_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL
  AND o.order_purchase_timestamp IS NOT NULL;


CREATE OR REPLACE VIEW `e-commerce-ai-hub-487113.ai_hub_core.vw_delay_training` AS
SELECT
  order_id,
  customer_unique_id,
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
FROM `e-commerce-ai-hub-487113.ai_hub_core.vw_olist_order_financials`
WHERE delay_days BETWEEN -60 AND 120
  AND promised_delivery_days BETWEEN 1 AND 120
  AND item_count > 0
  AND total_payment_value >= 0;


CREATE OR REPLACE VIEW `e-commerce-ai-hub-487113.ai_hub_core.vw_churn_training` AS
WITH anchor AS (
  -- Feature cutoff date. We keep a 90-day future window for churn labeling.
  SELECT DATE_SUB(DATE(MAX(created_at)), INTERVAL 120 DAY) AS asof_date
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_orders_clean`
),
historical_orders AS (
  SELECT
    o.*,
    a.asof_date
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_orders_clean` o
  CROSS JOIN anchor a
  WHERE DATE(o.created_at) < a.asof_date
),
future_orders AS (
  SELECT
    o.user_id,
    COUNT(*) AS orders_next_90d
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_orders_clean` o
  CROSS JOIN anchor a
  WHERE DATE(o.created_at) >= a.asof_date
    AND DATE(o.created_at) < DATE_ADD(a.asof_date, INTERVAL 90 DAY)
  GROUP BY o.user_id
),
orders_agg AS (
  SELECT
    user_id,
    COUNT(*) AS order_count_lifetime,
    COUNTIF(DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 90 DAY)) AS order_count_90d,
    COUNTIF(DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 180 DAY)) AS order_count_180d,
    COUNTIF(is_returned = 1) AS returned_order_count_lifetime,
    MAX(created_at) AS last_order_ts,
    SUM(num_of_item) AS total_items_lifetime
  FROM historical_orders
  GROUP BY user_id
),
historical_items AS (
  SELECT
    oi.*,
    a.asof_date
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_order_items_clean` oi
  CROSS JOIN anchor a
  WHERE DATE(oi.created_at) < a.asof_date
),
items_agg AS (
  SELECT
    user_id,
    SUM(sale_price) AS gross_revenue_lifetime,
    SUM(
      IF(
        DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 180 DAY),
        sale_price,
        0
      )
    ) AS gross_revenue_180d,
    AVG(sale_price) AS avg_item_sale_price,
    COUNTIF(is_returned = 1) AS returned_item_count_lifetime
  FROM historical_items
  GROUP BY user_id
),
historical_events AS (
  SELECT
    e.*,
    a.asof_date
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_events_clean` e
  CROSS JOIN anchor a
  WHERE DATE(e.created_at) < a.asof_date
),
events_agg AS (
  SELECT
    user_id,
    COUNT(DISTINCT IF(
      DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 90 DAY),
      session_id,
      NULL
    )) AS sessions_90d,
    COUNTIF(
      DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 90 DAY)
      AND event_type = 'cart'
    ) AS cart_events_90d,
    COUNTIF(
      DATE(created_at) >= DATE_SUB(asof_date, INTERVAL 90 DAY)
      AND event_type = 'purchase'
    ) AS purchase_events_90d
  FROM historical_events
  GROUP BY user_id
)
SELECT
  u.user_id,
  u.gender,
  u.state,
  u.traffic_source,
  u.age,
  DATE_DIFF(a.asof_date, DATE(u.created_at), DAY) AS user_tenure_days,
  COALESCE(o.order_count_lifetime, 0) AS order_count_lifetime,
  COALESCE(o.order_count_90d, 0) AS order_count_90d,
  COALESCE(o.order_count_180d, 0) AS order_count_180d,
  COALESCE(o.returned_order_count_lifetime, 0) AS returned_order_count_lifetime,
  DATE_DIFF(a.asof_date, DATE(o.last_order_ts), DAY) AS days_since_last_order,
  COALESCE(i.gross_revenue_lifetime, 0.0) AS gross_revenue_lifetime,
  COALESCE(i.gross_revenue_180d, 0.0) AS gross_revenue_180d,
  COALESCE(i.avg_item_sale_price, 0.0) AS avg_item_sale_price,
  COALESCE(i.returned_item_count_lifetime, 0) AS returned_item_count_lifetime,
  COALESCE(e.sessions_90d, 0) AS sessions_90d,
  COALESCE(e.cart_events_90d, 0) AS cart_events_90d,
  COALESCE(e.purchase_events_90d, 0) AS purchase_events_90d,
  SAFE_DIVIDE(COALESCE(i.gross_revenue_lifetime, 0.0), NULLIF(o.order_count_lifetime, 0)) AS avg_order_value,
  IF(COALESCE(f.orders_next_90d, 0) = 0, 1, 0) AS churn_label
FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_users_clean` u
CROSS JOIN anchor a
LEFT JOIN orders_agg o
  ON o.user_id = u.user_id
LEFT JOIN items_agg i
  ON i.user_id = u.user_id
LEFT JOIN events_agg e
  ON e.user_id = u.user_id
LEFT JOIN future_orders f
  ON f.user_id = u.user_id
WHERE COALESCE(o.order_count_lifetime, 0) > 0;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.rag_product_corpus` AS
WITH olist_docs AS (
  SELECT
    CONCAT('olist_', p.product_id) AS doc_id,
    'olist' AS source_dataset,
    p.product_id AS source_entity_id,
    COALESCE(t.product_category_name_english, p.product_category_name, 'unknown category') AS title,
    CONCAT(
      'Dataset: Olist. ',
      'Category: ', COALESCE(t.product_category_name_english, p.product_category_name, 'unknown'), '. ',
      'Average price: ', CAST(ROUND(IFNULL(stats.avg_price, 0.0), 2) AS STRING), '. ',
      'Average freight: ', CAST(ROUND(IFNULL(stats.avg_freight, 0.0), 2) AS STRING), '. ',
      'Total sold items: ', CAST(IFNULL(stats.sold_items, 0) AS STRING), '. ',
      'Avg weight(g): ', CAST(IFNULL(p.product_weight_g, 0) AS STRING), '. ',
      'Dimensions(cm): ', CAST(IFNULL(p.product_length_cm, 0) AS STRING), 'x',
      CAST(IFNULL(p.product_height_cm, 0) AS STRING), 'x',
      CAST(IFNULL(p.product_width_cm, 0) AS STRING), '.'
    ) AS content
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_products` p
  LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.product_category_name_translation` t
    ON t.product_category_name = p.product_category_name
  LEFT JOIN (
    SELECT
      product_id,
      COUNT(*) AS sold_items,
      AVG(price) AS avg_price,
      AVG(freight_value) AS avg_freight
    FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_order_items`
    GROUP BY product_id
  ) stats
    ON stats.product_id = p.product_id
),
thelook_docs AS (
  SELECT
    CONCAT('thelook_', CAST(p.product_id AS STRING)) AS doc_id,
    'thelook' AS source_dataset,
    CAST(p.product_id AS STRING) AS source_entity_id,
    p.product_name AS title,
    CONCAT(
      'Dataset: TheLook. ',
      'Department: ', p.department, '. ',
      'Category: ', p.category, '. ',
      'Brand: ', p.brand, '. ',
      'Retail price: ', CAST(ROUND(p.retail_price, 2) AS STRING), '. ',
      'Cost: ', CAST(ROUND(p.cost, 2) AS STRING), '. ',
      'Sold items: ', CAST(IFNULL(stats.sold_items, 0) AS STRING), '. ',
      'Average sale price: ', CAST(ROUND(IFNULL(stats.avg_sale_price, 0.0), 2) AS STRING), '.'
    ) AS content
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_products_clean` p
  LEFT JOIN (
    SELECT
      product_id,
      COUNT(*) AS sold_items,
      AVG(sale_price) AS avg_sale_price
    FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_order_items_clean`
    GROUP BY product_id
  ) stats
    ON stats.product_id = p.product_id
)
SELECT
  doc_id,
  source_dataset,
  source_entity_id,
  title,
  content,
  CURRENT_TIMESTAMP() AS updated_at
FROM olist_docs
UNION ALL
SELECT
  doc_id,
  source_dataset,
  source_entity_id,
  title,
  content,
  CURRENT_TIMESTAMP() AS updated_at
FROM thelook_docs
WHERE LENGTH(content) > 40;
