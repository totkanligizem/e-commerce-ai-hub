-- FAZ 2 - Vertex remote models for BigQuery SQL
-- Prerequisite:
--   Connection exists: `e-commerce-ai-hub-487113.EU.vertex_ai_conn`

CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_flash_remote`
REMOTE WITH CONNECTION `e-commerce-ai-hub-487113.EU.vertex_ai_conn`
OPTIONS (ENDPOINT = 'gemini-2.5-flash');


CREATE OR REPLACE MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_embedding_remote`
REMOTE WITH CONNECTION `e-commerce-ai-hub-487113.EU.vertex_ai_conn`
OPTIONS (ENDPOINT = 'text-embedding-004');


-- Quick smoke-test for SQL-side retrieval + generation (run manually)
-- WITH query_embed AS (
--   SELECT ml_generate_embedding_result AS embedding
--   FROM ML.GENERATE_EMBEDDING(
--     MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_embedding_remote`,
--     (SELECT 'Kargo gecikmesini azaltmak icin hafif urun kategorileri oner' AS content),
--     STRUCT(TRUE AS flatten_json_output)
--   )
-- ),
-- top_docs AS (
--   SELECT
--     title,
--     content,
--     1 - ML.DISTANCE(embedding, (SELECT embedding FROM query_embed), 'COSINE') AS similarity
--   FROM `e-commerce-ai-hub-487113.ai_hub_core.product_embeddings`
--   ORDER BY similarity DESC
--   LIMIT 5
-- )
-- SELECT
--   JSON_VALUE(ml_generate_text_result, '$.candidates[0].content.parts[0].text') AS answer
-- FROM ML.GENERATE_TEXT(
--   MODEL `e-commerce-ai-hub-487113.ai_hub_core.vertex_flash_remote`,
--   (
--     SELECT CONCAT(
--       'Soru: Kargo gecikmesini azaltmak icin hafif urun kategorileri oner. ',
--       'Baglam: ',
--       STRING_AGG(CONCAT(title, ': ', content), '\n')
--     ) AS prompt
--     FROM top_docs
--   ),
--   STRUCT(256 AS max_output_tokens)
-- );
