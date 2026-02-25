#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id


def main() -> None:
    config = load_config()
    project_id = resolve_project_id(config)
    dataset_id = resolve_dataset_id(config)
    location = ((config.get("bigquery") or {}).get("location") or "EU")
    contract = (config.get("quality_contracts") or {}).get("churn") or {}
    min_training_rows = int(contract.get("min_training_rows", 100))
    require_thelook_coverage = bool(contract.get("require_thelook_user_coverage", True))

    client = bigquery.Client(project=project_id)
    query = f"""
    WITH base AS (
      SELECT
        COUNT(*) AS training_rows
      FROM `{project_id}.{dataset_id}.vw_churn_training`
    ),
    outside_scope AS (
      SELECT
        COUNT(*) AS outside_user_count
      FROM `{project_id}.{dataset_id}.vw_churn_training` t
      LEFT JOIN `{project_id}.{dataset_id}.thelook_users_clean` u
        ON CAST(u.user_id AS STRING) = CAST(t.user_id AS STRING)
      WHERE u.user_id IS NULL
    )
    SELECT
      b.training_rows,
      o.outside_user_count
    FROM base b
    CROSS JOIN outside_scope o
    """
    row = list(client.query(query, location=location).result())[0]
    training_rows = int(row["training_rows"] or 0)
    outside_user_count = int(row["outside_user_count"] or 0)

    print("Churn training contract check")
    print(f"- Training rows: {training_rows}")
    print(f"- Outside TheLook user rows: {outside_user_count}")
    print(f"- Min training rows: {min_training_rows}")
    print(f"- Require TheLook coverage: {require_thelook_coverage}")

    if training_rows < min_training_rows:
        raise SystemExit("Contract breach: vw_churn_training row count below minimum.")
    if require_thelook_coverage and outside_user_count > 0:
        raise SystemExit("Contract breach: vw_churn_training contains users outside TheLook clean user set.")
    print("Status: OK")


if __name__ == "__main__":
    main()
