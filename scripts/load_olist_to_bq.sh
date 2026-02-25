#!/usr/bin/env bash
set -euo pipefail

# Usage (example):
# PROJECT_ID="your-project-id" \
# DATASET_ID="ai_hub_core" \
# LOCATION="EU" \
# KEY_FILE="/absolute/path/to/service-account.json" \
# CSV_DIR="/absolute/path/to/olist/csv/folder" \
# bash scripts/load_olist_to_bq.sh

PROJECT_ID="${PROJECT_ID:-e-commerce-ai-hub-487113}"
DATASET_ID="${DATASET_ID:-ai_hub_core}"
LOCATION="${LOCATION:-EU}"
KEY_FILE="${KEY_FILE:-}"
CSV_DIR="${CSV_DIR:-}"

if [[ ! -f "$KEY_FILE" ]]; then
  echo "ERROR: Service account key not found. Set KEY_FILE to an absolute JSON path." >&2
  exit 1
fi

if [[ ! -d "$CSV_DIR" ]]; then
  echo "ERROR: CSV directory not found. Set CSV_DIR to the Olist CSV folder." >&2
  exit 1
fi

gcloud auth activate-service-account --key-file="$KEY_FILE" >/dev/null
gcloud config set project "$PROJECT_ID" >/dev/null

if ! bq --project_id="$PROJECT_ID" --location="$LOCATION" ls "$DATASET_ID" >/dev/null 2>&1; then
  echo "Creating dataset: ${PROJECT_ID}:${DATASET_ID}"
  bq --project_id="$PROJECT_ID" --location="$LOCATION" mk --dataset "$DATASET_ID"
fi

load_table() {
  local table="$1"
  local file="$2"
  local src_path="${CSV_DIR}/${file}"

  if [[ ! -f "$src_path" ]]; then
    echo "WARN: Missing file, skipping: $src_path"
    return 0
  fi

  echo "Loading ${file} -> ${DATASET_ID}.${table}"

  local extra_flags=()
  # This file is known to contain malformed quoted comments.
  if [[ "$file" == "olist_order_reviews_dataset.csv" ]]; then
    extra_flags+=(--allow_quoted_newlines --max_bad_records=20000)
  fi

  bq --project_id="$PROJECT_ID" --location="$LOCATION" load \
    --replace \
    --autodetect \
    --source_format=CSV \
    --skip_leading_rows=1 \
    "${extra_flags[@]}" \
    "${DATASET_ID}.${table}" \
    "$src_path"
}

# Deterministic order
load_table "olist_customers" "olist_customers_dataset.csv"
load_table "olist_geolocation" "olist_geolocation_dataset.csv"
load_table "olist_order_items" "olist_order_items_dataset.csv"
load_table "olist_order_payments" "olist_order_payments_dataset.csv"
load_table "olist_order_reviews" "olist_order_reviews_dataset.csv"
load_table "olist_orders" "olist_orders_dataset.csv"
load_table "olist_products" "olist_products_dataset.csv"
load_table "olist_sellers" "olist_sellers_dataset.csv"
load_table "product_category_name_translation" "product_category_name_translation.csv"

echo "Done: Olist CSV files loaded into ${PROJECT_ID}.${DATASET_ID}"
