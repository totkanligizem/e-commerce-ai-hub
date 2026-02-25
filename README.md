# E-Commerce: AI Hub

A production-style **AI decision platform for e-commerce operations and merchandising**.

The project combines:
- predictive modeling for **customer churn** and **delivery delay**,
- grounded **RAG-based assistant workflows**,
- and a Streamlit control center for day-to-day decisions.

It is designed to answer practical business questions with measurable outputs, not only model scores.

---

## 1) Business Problem and Scope

E-commerce teams typically struggle with three disconnected layers:
1. Prediction (who is likely to churn, which order may be delayed)
2. Explanation (why this risk exists)
3. Action (what to do right now)

**AI Hub** unifies these layers into a single operational workflow:
- data foundation in BigQuery,
- predictive + generative intelligence,
- action-oriented UX for operations and product teams.

---

## 2) What the Platform Delivers

### 2.1 Predictive Intelligence
- **Churn prediction** on TheLook behavior and transaction features
- **Delay prediction** on Olist logistics features
- Model comparison, calibration, drift and ranking diagnostics

### 2.2 Generative Intelligence (RAG)
- Hybrid retrieval (semantic + lexical)
- Source-aware grounding and context filtering
- Guardrails for out-of-scope and low-context conditions

### 2.3 Operational Decision Support
- Sentinel action engine that converts risk scores into structured action plans
- Geo risk lens for delivery hotspots
- Product/fashion analytics for assortment and pricing support
- Dual assistant profiles for business-specific interaction patterns

---

## 3) Core Product Modules

### 3.1 Operations Center
- KPI cards and threshold controls
- Automated daily summary and report export
- Data freshness diagnostics
- Risk dashboards (summary, operations, geo, product/fashion, action center)

### 3.2 Model Quality Monitor
- Delay model comparison (`MAE`, `RMSE`, `R²`)
- Precision@K trend
- Churn calibration table
- Simulation drift (`PSI`, `KS`)
- RAG evaluation summary + run trend cards

### 3.3 AI Assistant
- **Concierge (Product/Fashion)**: ID-free recommendations and merchandising Q&A
- **Operations (Risk/Order)**: risk/order-oriented assistance
- Top-K, source mode, topic lock, conversation memory controls
- Source citations and rationale blocks

### 3.4 Sentinel Action Center
- Risk-label assignment
- Reason extraction from numeric context
- Action recommendation generation
- Confidence and impact scoring
- Expected outcome window
- Optional map focus handoff for selected delivery cases

---

## 4) Data and Modeling Domains

### 4.1 Data Domains
- **Olist**: logistics and order delivery behavior
- **TheLook**: user behavior, fashion products, order-item signals

### 4.2 Logical Separation (important)
- **Delay domain** remains Olist-centered
- **Churn domain** remains TheLook-centered

This separation reduces cross-domain leakage and keeps operational interpretation coherent.

### 4.3 Main BigQuery Assets
- Training views:
  - `vw_churn_training`
  - `vw_delay_training`
- Prediction tables:
  - `churn_predictions`
  - `delay_predictions`
  - `delay_predictions_boosted`
- Evaluation/QA tables:
  - `churn_calibration_report`
  - `churn_precision_at_k`
  - `delay_model_eval_compare`
  - `delay_simulation_validation`
  - `rag_eval_results`
  - `rag_eval_summary`
- RAG assets:
  - `rag_product_corpus`
  - `product_embeddings`

---

## 5) Model and AI Stack

### 5.1 Predictive Models (BigQuery ML)
- Churn: `LOGISTIC_REG`
- Delay:
  - `LINEAR_REG`
  - `BOOSTED_TREE_REGRESSOR`

### 5.2 Vertex / LLM Models
- Assistant LLM: `gemini-2.5-flash`
- Complex query/translation model: `gemini-2.5-pro`
- Embeddings: `text-embedding-004`

### 5.3 Retrieval Strategy
- Local hybrid retrieval (semantic + lexical)
- BigQuery semantic fallback
- Quality filters (minimum sales constraints, title balance, overlap checks)

---

## 6) Repository Structure

```text
ai-hub-cloud/
├── config/
│   ├── gcp_config.yaml
│   └── prompt_templates.yaml
├── docs/
│   └── STREAMLIT_OPERATIONS_RUNBOOK.md
├── sql/
│   ├── ddl/
│   ├── models/
│   └── analysis/
├── scripts/
│   ├── run_phase2_sql.sh
│   ├── run_phase2_all.sh
│   ├── security_preflight_check.py
│   ├── assert_churn_training_contract.py
│   ├── simulate_delay_gamma.py
│   ├── validate_delay_simulation.py
│   ├── refresh_product_embeddings_incremental.py
│   ├── check_rag_source_balance.py
│   ├── generate_rag_eval_set.py
│   ├── evaluate_rag_quality.py
│   └── sql_dry_run.sh
├── src/
│   ├── backend/
│   │   ├── bq_client.py
│   │   ├── ops_chatbot.py
│   │   ├── vector_search.py
│   │   ├── local_hybrid_search.py
│   │   ├── sentinel_agent.py
│   │   ├── policies.py
│   │   ├── security.py
│   │   ├── settings.py
│   │   └── vertex_agent.py
│   └── frontend/
│       └── app.py
├── tests/
│   └── unit/
├── requirements.txt
└── README.md
```

---

## 7) Quick Start

### 7.1 Prerequisites
- Python 3.10+
- `gcloud` CLI
- `bq` CLI
- GCP project with BigQuery + Vertex AI permissions
- Service account credentials available locally (outside committed secrets)

### 7.2 Install

```bash
cd /path/to/ai-hub-cloud
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 7.3 Environment

```bash
cp .env.example .env
```

Set `.env` values (minimum):

```bash
GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/service-account.json"
GCP_PROJECT_ID="your-project-id"
GCP_REGION="europe-west1"
GCP_LLM_MODEL="gemini-2.5-flash"
BQ_LOCATION="EU"
```

---

## 8) Run Pipeline and App

### 8.1 Preflight + Unit Tests

```bash
python scripts/security_preflight_check.py
pytest -q tests/unit
```

### 8.2 SQL and Modeling Pipeline

```bash
export PROJECT_ID="your-project-id"
export LOCATION="EU"
bash scripts/run_phase2_sql.sh
```

### 8.3 Full Pipeline (recommended)

```bash
bash scripts/run_phase2_all.sh
```

### 8.4 Embeddings and RAG Eval Refresh (optional but recommended)

```bash
python scripts/refresh_product_embeddings_incremental.py
python scripts/evaluate_rag_quality.py
```

### 8.5 Start Streamlit

```bash
streamlit run src/frontend/app.py --server.port 8502
```

Open:
- `http://localhost:8502`

---

## 9) Quality Gates

- Churn data contract:
  - SQL assertions in `sql/models/create_churn_model.sql`
  - Python check: `scripts/assert_churn_training_contract.py`
- RAG source-balance check:
  - `scripts/check_rag_source_balance.py`
- Drift thresholds:
  - configured in `config/gcp_config.yaml`
- RAG evaluation set and scoring:
  - `scripts/generate_rag_eval_set.py`
  - `scripts/evaluate_rag_quality.py`

---

## 10) Security and Secret Hygiene

### Never commit
- `.env`
- service-account JSON files
- private keys/tokens
- local machine-specific paths

### Current safeguards
- service-account-first auth policy
- secret artifacts ignored in `.gitignore`
- security preflight script before runs

---

## 11) Performance Notes

The dashboard is optimized for practical latency, but runtime still depends on:
- BigQuery table freshness
- query size and active tab load
- LLM call rate/timeout patterns

For detailed operational tuning, use:
- `docs/STREAMLIT_OPERATIONS_RUNBOOK.md`

---

## 12) Troubleshooting

### UI interactions feel slow
- run only the active analysis tab flow
- refresh stale pipeline outputs
- restart Streamlit process

### Chat response quality is weak
- validate profile (Concierge vs Operations)
- validate source mode (TheLook / All / Olist)
- refresh embeddings and rerun RAG eval

### Sentinel panel has sparse churn rows at high threshold
- reduce churn threshold (e.g., to `0.60`) to widen action view

---

## 13) CI

Current CI workflow runs:
- unit tests (`pytest -q tests/unit`)
- SQL dry-run (`scripts/sql_dry_run.sh`)

---

## 14) Contribution and Release Notes

If you plan to publish externally:
1. keep repo private until secret/path scan is clean,
2. verify data freshness warnings are resolved,
3. confirm model quality and RAG evaluation tables are up to date,
4. push from `main` after checklist pass.

---

## 15) License

No license file is included by default. Add one before open-source distribution if needed.
