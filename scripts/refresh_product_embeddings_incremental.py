#!/usr/bin/env python3
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
import sys

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id


def _ensure_watermark_table(client: bigquery.Client, project_id: str, dataset_id: str, location: str) -> None:
    query = f"""
    CREATE TABLE IF NOT EXISTS `{project_id}.{dataset_id}.embedding_refresh_watermark` (
      pipeline_name STRING,
      last_processed_ts TIMESTAMP,
      updated_at TIMESTAMP
    )
    """
    client.query(query, location=location).result()


def _get_watermark(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    location: str,
    pipeline_name: str,
) -> datetime:
    query = f"""
    SELECT
      COALESCE(MAX(last_processed_ts), TIMESTAMP("1970-01-01 00:00:00+00")) AS last_processed_ts
    FROM `{project_id}.{dataset_id}.embedding_refresh_watermark`
    WHERE pipeline_name = @pipeline_name
    """
    job = client.query(
        query,
        location=location,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("pipeline_name", "STRING", pipeline_name)]
        ),
    )
    rows = list(job.result())
    if not rows:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    value = rows[0]["last_processed_ts"]
    if value is None:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    return value


def _upsert_watermark(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    location: str,
    pipeline_name: str,
    watermark_ts: datetime,
) -> None:
    query = f"""
    MERGE `{project_id}.{dataset_id}.embedding_refresh_watermark` t
    USING (
      SELECT
        @pipeline_name AS pipeline_name,
        @watermark_ts AS last_processed_ts,
        CURRENT_TIMESTAMP() AS updated_at
    ) s
    ON t.pipeline_name = s.pipeline_name
    WHEN MATCHED THEN
      UPDATE SET
        last_processed_ts = s.last_processed_ts,
        updated_at = s.updated_at
    WHEN NOT MATCHED THEN
      INSERT (pipeline_name, last_processed_ts, updated_at)
      VALUES (s.pipeline_name, s.last_processed_ts, s.updated_at)
    """
    client.query(
        query,
        location=location,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("pipeline_name", "STRING", pipeline_name),
                bigquery.ScalarQueryParameter("watermark_ts", "TIMESTAMP", watermark_ts),
            ]
        ),
    ).result()


def _get_embedding_source_counts(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    location: str,
) -> tuple[int, int]:
    query = f"""
    SELECT
      LOWER(COALESCE(source_dataset, 'unknown')) AS source_dataset,
      COUNT(*) AS row_count
    FROM `{project_id}.{dataset_id}.product_embeddings`
    GROUP BY source_dataset
    """
    rows = list(client.query(query, location=location).result())
    total = 0
    thelook = 0
    for row in rows:
        source = str(row["source_dataset"]).lower()
        count = int(row["row_count"])
        total += count
        if source == "thelook":
            thelook = count
    return total, thelook


def _compute_thelook_quota(
    *,
    current_total: int,
    current_thelook: int,
    batch_size: int,
    min_thelook_ratio: float,
) -> int:
    if batch_size <= 0:
        return 0
    ratio = max(0.0, min(1.0, float(min_thelook_ratio)))
    target_total = current_total + batch_size
    required_thelook_total = int(math.ceil(target_total * ratio))
    deficit = max(0, required_thelook_total - current_thelook)
    return max(0, min(batch_size, deficit))


def main() -> None:
    config = load_config()
    project_id = resolve_project_id(config)
    dataset_id = resolve_dataset_id(config)
    location = ((config.get("bigquery") or {}).get("location") or "EU")
    refresh_cfg = config.get("embedding_refresh") or {}
    quality_cfg = ((config.get("quality_contracts") or {}).get("rag") or {})
    min_thelook_ratio = float(quality_cfg.get("min_thelook_embedding_ratio", 0.20))

    batch_size = int(refresh_cfg.get("batch_size", 250))
    max_docs = int(refresh_cfg.get("max_documents_per_run", 1000))
    pipeline_name = "product_embeddings_incremental"

    client = bigquery.Client(project=project_id)
    _ensure_watermark_table(client=client, project_id=project_id, dataset_id=dataset_id, location=location)
    last_watermark = _get_watermark(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        location=location,
        pipeline_name=pipeline_name,
    )

    remaining = max_docs
    total_upserted = 0
    max_seen_update = last_watermark

    while remaining > 0:
        this_batch = min(batch_size, remaining)
        current_total, current_thelook = _get_embedding_source_counts(
            client=client,
            project_id=project_id,
            dataset_id=dataset_id,
            location=location,
        )
        thelook_quota = _compute_thelook_quota(
            current_total=current_total,
            current_thelook=current_thelook,
            batch_size=this_batch,
            min_thelook_ratio=min_thelook_ratio,
        )

        query = f"""
        CREATE TEMP TABLE candidate_base AS
        SELECT
          doc_id AS product_key,
          LOWER(COALESCE(source_dataset, 'unknown')) AS source_dataset,
          title,
          content,
          COALESCE(SAFE_CAST(updated_at AS TIMESTAMP), CURRENT_TIMESTAMP()) AS source_updated_at,
          NULL AS hero_score,
          NULL AS hero_rank
        FROM `{project_id}.{dataset_id}.rag_product_corpus`
        WHERE doc_id IS NOT NULL
          AND (
            doc_id NOT IN (
              SELECT product_key FROM `{project_id}.{dataset_id}.product_embeddings`
            )
            OR COALESCE(SAFE_CAST(updated_at AS TIMESTAMP), TIMESTAMP("1970-01-01 00:00:00+00")) > (
              SELECT COALESCE(MAX(embedded_at), TIMESTAMP("1970-01-01 00:00:00+00"))
              FROM `{project_id}.{dataset_id}.product_embeddings` e
              WHERE e.product_key = doc_id
            )
            OR COALESCE(SAFE_CAST(updated_at AS TIMESTAMP), TIMESTAMP("1970-01-01 00:00:00+00")) > @watermark
          );

        CREATE TEMP TABLE thelook_pick AS
        SELECT *
        FROM candidate_base
        WHERE source_dataset = 'thelook'
        ORDER BY source_updated_at ASC, product_key ASC
        LIMIT {thelook_quota};

        CREATE TEMP TABLE candidates AS
        SELECT *
        FROM thelook_pick
        UNION ALL
        SELECT *
        FROM (
          SELECT cb.*
          FROM candidate_base cb
          LEFT JOIN thelook_pick tp
            ON tp.product_key = cb.product_key
          WHERE tp.product_key IS NULL
          ORDER BY cb.source_updated_at ASC, cb.product_key ASC
          LIMIT {this_batch}
        )
        LIMIT {this_batch};

        MERGE `{project_id}.{dataset_id}.product_embeddings` t
        USING (
          SELECT
            c.product_key,
            c.source_dataset,
            c.title,
            c.content,
            c.hero_score,
            c.hero_rank,
            ml_generate_embedding_result AS embedding,
            CURRENT_TIMESTAMP() AS embedded_at,
            c.source_updated_at AS source_updated_at
          FROM ML.GENERATE_EMBEDDING(
            MODEL `{project_id}.{dataset_id}.vertex_embedding_remote`,
            TABLE candidates,
            STRUCT(TRUE AS flatten_json_output)
          ) c
        ) s
        ON t.product_key = s.product_key
        WHEN MATCHED THEN
          UPDATE SET
            source_dataset = s.source_dataset,
            title = s.title,
            content = s.content,
            hero_score = s.hero_score,
            hero_rank = s.hero_rank,
            embedding = s.embedding,
            embedded_at = s.embedded_at
        WHEN NOT MATCHED THEN
          INSERT (product_key, source_dataset, title, content, hero_score, hero_rank, embedding, embedded_at)
          VALUES (product_key, source_dataset, title, content, hero_score, hero_rank, embedding, embedded_at);

        SELECT
          COUNT(*) AS inserted_count,
          COUNTIF(source_dataset = 'thelook') AS inserted_thelook_count,
          MAX(source_updated_at) AS max_source_updated_at
        FROM candidates;
        """
        job = client.query(
            query,
            location=location,
            job_config=bigquery.QueryJobConfig(
                query_parameters=[bigquery.ScalarQueryParameter("watermark", "TIMESTAMP", last_watermark)]
            ),
        )
        results = list(job.result())
        inserted = int(results[-1]["inserted_count"]) if results else 0
        inserted_thelook = int(results[-1]["inserted_thelook_count"]) if results else 0
        max_src_ts = results[-1]["max_source_updated_at"] if results else None

        total_upserted += inserted
        remaining -= this_batch

        if inserted == 0:
            break

        if max_src_ts is not None:
            max_seen_update = max(max_seen_update, max_src_ts)
            last_watermark = max_seen_update

        print(
            f"Batch upserted={inserted}, thelook={inserted_thelook}, "
            f"quota={thelook_quota}, remaining_budget={remaining}"
        )

    _upsert_watermark(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        location=location,
        pipeline_name=pipeline_name,
        watermark_ts=max_seen_update,
    )

    final_total, final_thelook = _get_embedding_source_counts(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        location=location,
    )
    final_ratio = (final_thelook / final_total) if final_total > 0 else 0.0

    print("Incremental embedding refresh completed.")
    print(f"Total upserted rows: {total_upserted}")
    print(f"Watermark (UTC): {max_seen_update.isoformat()}")
    print(f"Embedding source ratio (thelook): {final_thelook}/{final_total} = {final_ratio:.4f}")


if __name__ == "__main__":
    main()
