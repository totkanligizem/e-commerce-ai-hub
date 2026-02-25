#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo ">>> Running FAZ 2 SQL pipeline"
"${ROOT_DIR}/scripts/run_phase2_sql.sh"

echo ""
echo ">>> Running security preflight checks"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/security_preflight_check.py"

echo ""
echo ">>> Validating churn training data contract"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/assert_churn_training_contract.py"

echo ""
echo ">>> Running ML-02 delay simulation (gamma)"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/simulate_delay_gamma.py"

echo ""
echo ">>> Running delay simulation drift validation"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/validate_delay_simulation.py"

echo ""
echo ">>> Running incremental embedding refresh"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/refresh_product_embeddings_incremental.py"

echo ""
echo ">>> Running RAG source balance checks"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/check_rag_source_balance.py"

echo ""
echo ">>> Running RAG quality evaluation"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/generate_rag_eval_set.py"
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/evaluate_rag_quality.py"

echo ""
echo "FAZ 2 full pipeline completed."
