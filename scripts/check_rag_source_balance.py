#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id


def _count_by_source(
    client: bigquery.Client,
    project_id: str,
    dataset_id: str,
    table_name: str,
    location: str,
) -> dict[str, int]:
    query = f"""
    SELECT
      LOWER(COALESCE(source_dataset, 'unknown')) AS source_dataset,
      COUNT(*) AS row_count
    FROM `{project_id}.{dataset_id}.{table_name}`
    GROUP BY source_dataset
    """
    rows = list(client.query(query, location=location).result())
    out: dict[str, int] = {}
    for row in rows:
        out[str(row["source_dataset"])] = int(row["row_count"])
    return out


def _ratio(counts: dict[str, int], key: str) -> float:
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return 0.0
    return float(int(counts.get(key, 0)) / total)


def main() -> None:
    config = load_config()
    project_id = resolve_project_id(config)
    dataset_id = resolve_dataset_id(config)
    location = ((config.get("bigquery") or {}).get("location") or "EU")
    tables = ((config.get("bigquery") or {}).get("tables") or {})
    corpus_table = tables.get("rag_corpus", "rag_product_corpus")
    embedding_table = tables.get("rag_embeddings", "product_embeddings")
    qc = (config.get("quality_contracts") or {}).get("rag") or {}
    min_corpus_ratio = float(qc.get("min_thelook_corpus_ratio", 0.20))
    min_embedding_ratio = float(qc.get("min_thelook_embedding_ratio", 0.20))
    fail_on_breach = bool(qc.get("fail_on_breach", True))

    client = bigquery.Client(project=project_id)
    corpus_counts = _count_by_source(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        table_name=corpus_table,
        location=location,
    )
    embedding_counts = _count_by_source(
        client=client,
        project_id=project_id,
        dataset_id=dataset_id,
        table_name=embedding_table,
        location=location,
    )

    corpus_ratio = _ratio(corpus_counts, "thelook")
    embedding_ratio = _ratio(embedding_counts, "thelook")

    print("RAG source balance check")
    print(f"- Corpus table: {project_id}.{dataset_id}.{corpus_table}")
    print(f"- Embedding table: {project_id}.{dataset_id}.{embedding_table}")
    print(f"- Corpus source counts: {corpus_counts}")
    print(f"- Embedding source counts: {embedding_counts}")
    print(f"- TheLook corpus ratio: {corpus_ratio:.4f} (threshold {min_corpus_ratio:.4f})")
    print(f"- TheLook embedding ratio: {embedding_ratio:.4f} (threshold {min_embedding_ratio:.4f})")

    violations: list[str] = []
    if corpus_ratio < min_corpus_ratio:
        violations.append("TheLook corpus oranı eşik altında.")
    if embedding_ratio < min_embedding_ratio:
        violations.append("TheLook embedding oranı eşik altında.")

    if violations:
        print("Status: WARN")
        for item in violations:
            print(f"- {item}")
        if fail_on_breach:
            raise SystemExit(1)
    else:
        print("Status: OK")


if __name__ == "__main__":
    main()
