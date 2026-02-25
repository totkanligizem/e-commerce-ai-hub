-- FAZ 2 - Clean core layer (TheLook -> ai_hub_core)
-- NOTE:
-- 1) Raw datasets stay untouched: olist_ecommerce, thelook_ecommerce.
-- 2) We materialize clean tables into ai_hub_core for modeling.
-- 3) Scope is US-first, aligned with project requirement.

CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.thelook_users_clean` AS
WITH normalized AS (
  SELECT
    CAST(id AS INT64) AS user_id,
    COALESCE(NULLIF(INITCAP(TRIM(first_name)), ''), 'Unknown') AS first_name,
    COALESCE(NULLIF(INITCAP(TRIM(last_name)), ''), 'Unknown') AS last_name,
    LOWER(TRIM(email)) AS email,
    SAFE_CAST(age AS INT64) AS age,
    UPPER(SUBSTR(TRIM(gender), 1, 1)) AS gender,
    NULLIF(TRIM(state), '') AS state,
    NULLIF(TRIM(city), '') AS city,
    NULLIF(TRIM(postal_code), '') AS postal_code,
    CASE
      WHEN LOWER(TRIM(country)) IN ('united states', 'usa', 'us', 'u.s.', 'u.s.a') THEN 'United States'
      WHEN LOWER(TRIM(country)) IN ('brasil', 'brazil') THEN 'Brazil'
      WHEN LOWER(TRIM(country)) = 'españa' THEN 'Spain'
      ELSE INITCAP(TRIM(country))
    END AS country,
    SAFE_CAST(latitude AS FLOAT64) AS latitude,
    SAFE_CAST(longitude AS FLOAT64) AS longitude,
    LOWER(TRIM(traffic_source)) AS traffic_source,
    TIMESTAMP_TRUNC(created_at, SECOND) AS created_at
  FROM `e-commerce-ai-hub-487113.thelook_ecommerce.users`
  WHERE id IS NOT NULL
),
dedup AS (
  SELECT
    *,
    ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY created_at DESC, email DESC) AS rn
  FROM normalized
)
SELECT
  user_id,
  first_name,
  last_name,
  email,
  age,
  gender,
  state,
  city,
  postal_code,
  country,
  latitude,
  longitude,
  traffic_source,
  created_at
FROM dedup
WHERE rn = 1
  AND country = 'United States'
  AND age BETWEEN 13 AND 100;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.thelook_orders_clean` AS
WITH base AS (
  SELECT
    CAST(o.order_id AS INT64) AS order_id,
    CAST(o.user_id AS INT64) AS user_id,
    LOWER(TRIM(o.status)) AS order_status,
    UPPER(SUBSTR(TRIM(o.gender), 1, 1)) AS gender,
    TIMESTAMP_TRUNC(o.created_at, SECOND) AS created_at,
    TIMESTAMP_TRUNC(o.shipped_at, SECOND) AS shipped_at,
    TIMESTAMP_TRUNC(o.delivered_at, SECOND) AS delivered_at,
    TIMESTAMP_TRUNC(o.returned_at, SECOND) AS returned_at,
    SAFE_CAST(o.num_of_item AS INT64) AS num_of_item
  FROM `e-commerce-ai-hub-487113.thelook_ecommerce.orders` o
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.thelook_users_clean` u
    ON u.user_id = o.user_id
  WHERE o.order_id IS NOT NULL
    AND o.created_at IS NOT NULL
),
dedup AS (
  SELECT
    *,
    ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY created_at DESC, returned_at DESC) AS rn
  FROM base
)
SELECT
  order_id,
  user_id,
  order_status,
  gender,
  created_at,
  shipped_at,
  delivered_at,
  returned_at,
  COALESCE(num_of_item, 0) AS num_of_item,
  IF(returned_at IS NOT NULL OR order_status = 'returned', 1, 0) AS is_returned,
  GREATEST(
    DATE_DIFF(
      DATE(COALESCE(delivered_at, returned_at, created_at)),
      DATE(created_at),
      DAY
    ),
    0
  ) AS order_lifecycle_days
FROM dedup
WHERE rn = 1;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.thelook_products_clean` AS
WITH dedup AS (
  SELECT
    CAST(id AS INT64) AS product_id,
    COALESCE(NULLIF(TRIM(category), ''), 'unknown') AS category,
    COALESCE(NULLIF(TRIM(name), ''), 'unknown product') AS product_name,
    COALESCE(NULLIF(TRIM(brand), ''), 'unknown brand') AS brand,
    COALESCE(NULLIF(TRIM(department), ''), 'unknown') AS department,
    SAFE_CAST(cost AS FLOAT64) AS cost,
    SAFE_CAST(retail_price AS FLOAT64) AS retail_price,
    SAFE_CAST(distribution_center_id AS INT64) AS distribution_center_id,
    ROW_NUMBER() OVER (PARTITION BY id ORDER BY retail_price DESC, cost DESC) AS rn
  FROM `e-commerce-ai-hub-487113.thelook_ecommerce.products`
  WHERE id IS NOT NULL
)
SELECT
  product_id,
  category,
  product_name,
  brand,
  department,
  IFNULL(cost, 0.0) AS cost,
  IFNULL(retail_price, 0.0) AS retail_price,
  distribution_center_id
FROM dedup
WHERE rn = 1
  AND retail_price >= 0
  AND cost >= 0;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.thelook_order_items_clean` AS
WITH base AS (
  SELECT
    CAST(oi.id AS INT64) AS order_item_id,
    CAST(oi.order_id AS INT64) AS order_id,
    CAST(oi.user_id AS INT64) AS user_id,
    CAST(oi.product_id AS INT64) AS product_id,
    CAST(oi.inventory_item_id AS INT64) AS inventory_item_id,
    LOWER(TRIM(oi.status)) AS order_item_status,
    TIMESTAMP_TRUNC(oi.created_at, SECOND) AS created_at,
    TIMESTAMP_TRUNC(oi.shipped_at, SECOND) AS shipped_at,
    TIMESTAMP_TRUNC(oi.delivered_at, SECOND) AS delivered_at,
    TIMESTAMP_TRUNC(oi.returned_at, SECOND) AS returned_at,
    SAFE_CAST(oi.sale_price AS FLOAT64) AS sale_price
  FROM `e-commerce-ai-hub-487113.thelook_ecommerce.order_items` oi
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.thelook_orders_clean` o
    ON o.order_id = oi.order_id
  WHERE oi.id IS NOT NULL
),
dedup AS (
  SELECT
    *,
    ROW_NUMBER() OVER (PARTITION BY order_item_id ORDER BY created_at DESC, delivered_at DESC) AS rn
  FROM base
)
SELECT
  order_item_id,
  order_id,
  user_id,
  product_id,
  inventory_item_id,
  order_item_status,
  created_at,
  shipped_at,
  delivered_at,
  returned_at,
  IFNULL(sale_price, 0.0) AS sale_price,
  IF(returned_at IS NOT NULL OR order_item_status = 'returned', 1, 0) AS is_returned,
  IF(
    shipped_at IS NOT NULL,
    GREATEST(DATE_DIFF(DATE(shipped_at), DATE(created_at), DAY), 0),
    NULL
  ) AS order_to_ship_days,
  IF(
    shipped_at IS NOT NULL AND delivered_at IS NOT NULL,
    GREATEST(DATE_DIFF(DATE(delivered_at), DATE(shipped_at), DAY), 0),
    NULL
  ) AS ship_to_delivery_days
FROM dedup
WHERE rn = 1
  AND sale_price >= 0;


CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.thelook_events_clean` AS
WITH base AS (
  SELECT
    CAST(e.id AS INT64) AS event_id,
    CAST(e.user_id AS INT64) AS user_id,
    SAFE_CAST(e.sequence_number AS INT64) AS sequence_number,
    CAST(e.session_id AS STRING) AS session_id,
    TIMESTAMP_TRUNC(e.created_at, SECOND) AS created_at,
    NULLIF(TRIM(e.city), '') AS city,
    NULLIF(TRIM(e.state), '') AS state,
    NULLIF(TRIM(e.postal_code), '') AS postal_code,
    LOWER(TRIM(e.browser)) AS browser,
    LOWER(TRIM(e.traffic_source)) AS traffic_source,
    COALESCE(NULLIF(TRIM(e.uri), ''), '/') AS uri,
    LOWER(TRIM(e.event_type)) AS event_type
  FROM `e-commerce-ai-hub-487113.thelook_ecommerce.events` e
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.thelook_users_clean` u
    ON u.user_id = e.user_id
  WHERE e.id IS NOT NULL
    AND e.created_at IS NOT NULL
),
dedup AS (
  SELECT
    *,
    ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY created_at DESC, sequence_number DESC) AS rn
  FROM base
)
SELECT
  event_id,
  user_id,
  sequence_number,
  session_id,
  created_at,
  city,
  state,
  postal_code,
  browser,
  traffic_source,
  uri,
  event_type
FROM dedup
WHERE rn = 1;
