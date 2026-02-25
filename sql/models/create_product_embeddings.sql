-- FAZ 2 / RAG-01
-- Build 50-100 hero product embeddings with Vertex text-embedding-004
-- Output table: ai_hub_core.product_embeddings

CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_embedding_remote`
REMOTE WITH CONNECTION `e-commerce-ai-hub-487113.EU.vertex_ai_conn`
OPTIONS (ENDPOINT = 'text-embedding-004');

CREATE OR REPLACE TABLE `e-commerce-ai-hub-487113.ai_hub_core.product_embeddings` AS
WITH hero_olist AS (
  SELECT
    CONCAT('olist_', p.product_id) AS product_key,
    'olist' AS source_dataset,
    COALESCE(
      ANY_VALUE(t.product_category_name_english),
      ANY_VALUE(p.product_category_name),
      'unknown'
    ) AS title,
    CONCAT(
      'Olist hero product. Category: ',
      COALESCE(
        ANY_VALUE(t.product_category_name_english),
        ANY_VALUE(p.product_category_name),
        'unknown'
      ),
      '. Sold items: ', CAST(COUNT(*) AS STRING),
      '. Avg price: ', CAST(ROUND(AVG(oi.price), 2) AS STRING),
      '. Avg freight: ', CAST(ROUND(AVG(oi.freight_value), 2) AS STRING),
      '. Avg weight(g): ', CAST(ROUND(AVG(COALESCE(p.product_weight_g, 0)), 2) AS STRING)
    ) AS content,
    COUNT(*) AS hero_score,
    ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC, AVG(oi.price) DESC) AS hero_rank
  FROM `e-commerce-ai-hub-487113.ai_hub_core.olist_order_items` oi
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.olist_products` p
    ON p.product_id = oi.product_id
  LEFT JOIN `e-commerce-ai-hub-487113.ai_hub_core.product_category_name_translation` t
    ON t.product_category_name = p.product_category_name
  GROUP BY product_key, source_dataset
  QUALIFY hero_rank <= 50
),
hero_thelook AS (
  SELECT
    CONCAT('thelook_', CAST(p.product_id AS STRING)) AS product_key,
    'thelook' AS source_dataset,
    ANY_VALUE(p.product_name) AS title,
    CONCAT(
      'TheLook hero product. Department: ', ANY_VALUE(p.department),
      '. Category: ', ANY_VALUE(p.category),
      '. Brand: ', ANY_VALUE(p.brand),
      '. Sold items: ', CAST(COUNT(*) AS STRING),
      '. Revenue: ', CAST(ROUND(SUM(oi.sale_price), 2) AS STRING),
      '. Avg sale price: ', CAST(ROUND(AVG(oi.sale_price), 2) AS STRING)
    ) AS content,
    COUNT(*) AS hero_score,
    ROW_NUMBER() OVER (ORDER BY SUM(oi.sale_price) DESC, COUNT(*) DESC) AS hero_rank
  FROM `e-commerce-ai-hub-487113.ai_hub_core.thelook_order_items_clean` oi
  JOIN `e-commerce-ai-hub-487113.ai_hub_core.thelook_products_clean` p
    ON p.product_id = oi.product_id
  GROUP BY product_key, source_dataset
  QUALIFY hero_rank <= 50
),
hero_products AS (
  SELECT product_key, source_dataset, title, content, hero_score, hero_rank FROM hero_olist
  UNION ALL
  SELECT product_key, source_dataset, title, content, hero_score, hero_rank FROM hero_thelook
)
SELECT
  hp.product_key,
  hp.source_dataset,
  hp.title,
  hp.content,
  hp.hero_score,
  hp.hero_rank,
  ml_generate_embedding_result AS embedding,
  CURRENT_TIMESTAMP() AS embedded_at
FROM ML.GENERATE_EMBEDDING(
  MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_embedding_remote`,
  TABLE hero_products,
  STRUCT(TRUE AS flatten_json_output)
) hp;
