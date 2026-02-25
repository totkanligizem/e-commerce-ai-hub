#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -z "${GCP_PROJECT_ID:-}" || -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]]; then
  echo "Skipping SQL dry-run: GCP_PROJECT_ID or GOOGLE_APPLICATION_CREDENTIALS is not set."
  exit 0
fi

LOCATION="${BQ_LOCATION:-EU}"

run_dry() {
  local sql_file="$1"
  echo "Dry-run: ${sql_file}"
  bq --project_id="${GCP_PROJECT_ID}" --location="${LOCATION}" query --dry_run --nouse_legacy_sql < "${sql_file}" >/dev/null
}

while IFS= read -r file; do
  run_dry "$file"
done < <(find "${ROOT_DIR}/sql" -type f -name "*.sql" | sort)

echo "SQL dry-run finished."
