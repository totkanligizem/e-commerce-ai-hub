#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-e-commerce-ai-hub-487113}"
LOCATION="${LOCATION:-EU}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

run_sql_file() {
  local sql_file="$1"
  echo ""
  echo ">>> Running: ${sql_file}"
  bq --project_id="${PROJECT_ID}" --location="${LOCATION}" query --nouse_legacy_sql < "${sql_file}"
}

run_sql_file "${ROOT_DIR}/sql/ddl/01_raw_tables.sql"
run_sql_file "${ROOT_DIR}/sql/ddl/02_simulated_views.sql"
run_sql_file "${ROOT_DIR}/sql/models/create_delay_model.sql"
run_sql_file "${ROOT_DIR}/sql/models/create_delay_boosted_model.sql"
run_sql_file "${ROOT_DIR}/sql/models/create_churn_model.sql"
run_sql_file "${ROOT_DIR}/sql/models/create_remote_model.sql"
run_sql_file "${ROOT_DIR}/sql/models/create_product_embeddings.sql"
run_sql_file "${ROOT_DIR}/sql/analysis/churn_calibration.sql"

echo ""
echo "FAZ 2 SQL pipeline completed."
