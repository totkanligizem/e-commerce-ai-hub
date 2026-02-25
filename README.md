# E-Commerce: AI Hub

End-to-end e-commerce analytics and AI decision-support platform built on BigQuery + Vertex AI + Streamlit.

This repository combines FAZ 1 + FAZ 2 + FAZ 3 into one production-style prototype:

- Predictive Ops: delivery delay + churn scoring
- Grounded RAG: hybrid retrieval (semantic + lexical) with quality guardrails
- Sentinel: risk diagnosis + action plan + confidence mapping
- Streamlit Cockpit: operations, geo, fashion, action center, model quality
- Dual chatbot profiles: Concierge (product/fashion) and Operations (risk/order)

---

## 1) What Is New in the Latest Streamlit Revision

- Assistant profile switch in UI:
  - `Concierge (Ürün/Moda)`
  - `Operasyon (Risk/Sipariş)`
- Intent-aware routing and source mode behavior:
  - Fashion/product intents auto-prioritize TheLook when appropriate
  - Order/risk intents route to operations flow
- Sentinel flow hardening:
  - Threshold fallback (`Eşiği 0.60 için dene`) now uses safe pending-state pattern
  - Selected delay order can open geo map with focus/scroll handoff
- Chat UX improvements:
  - Neutral avatars (`assistant=🧠`, `user=🧩`)
  - Better follow-up flow and context-aware suggestion buttons
  - Structured recommendation answers with rationale + sources
- Model quality panel expanded and stabilized:
  - Delay model comparison
  - Precision@K
  - Churn calibration
  - Simulation drift (PSI/KS)
  - RAG evaluation summary + trend cards

---

## 2) Capability Overview

### 2.1 Churn (TheLook)

- Training view: `vw_churn_training`
- Model: `churn_model` (`LOGISTIC_REG`)
- Outputs:
  - `churn_predictions`
  - `churn_calibration_report`
  - `churn_precision_at_k`

### 2.2 Delay (Olist)

- Training view: `vw_delay_training`
- Models:
  - `delay_prediction_model` (`LINEAR_REG`)
  - `delay_prediction_bt_model` (`BOOSTED_TREE_REGRESSOR`)
- Outputs:
  - `delay_predictions`
  - `delay_predictions_boosted`
  - `delay_model_eval_compare`

### 2.3 Simulation QA

- Delay simulation on TheLook orders using Olist-based delay distribution
- Drift validation table:
  - `delay_simulation_validation` (PSI/KS status)

### 2.4 RAG + Assistant

- Corpus table:
  - `rag_product_corpus` (Olist + TheLook union)
- Embedding table:
  - `product_embeddings`
- Retrieval:
  - Local hybrid search + BigQuery semantic fallback
  - Reranker support (configurable)
- Chat profiles:
  - Concierge: ID-free product/fashion assistance
  - Operations: risk/order workflows with optional `order_id` / `user_id`

### 2.5 Sentinel

- Domain-aware risk interpretation (`churn` / `delay`)
- Policy-driven action recommendation
- Unified confidence mapping with calibration/drift awareness
- Narrative output format:
  1. Risk label
  2. Reason
  3. Action plan
  4. Confidence
  5. Impact level
  6. Expected outcome window

---

## 3) Architecture

### 3.1 Data & Serving Layers

- Raw datasets (read-only):
  - `olist_ecommerce`
  - `thelook_ecommerce`
- Serving dataset:
  - `ai_hub_core`

### 3.2 Core Models

- LLM (`remote_llm`): `gemini-2.5-flash`
- Complex translation/query reformulation (`remote_complex_llm`): `gemini-2.5-pro`
- Embedding: `text-embedding-004`

### 3.3 High-Level Flow

```text
Raw CSV/BQ Sources -> Clean Tables/Views -> BQML Models -> Predictions/QA Tables
                                              |
                                              v
                                     RAG Corpus + Embeddings
                                              |
                                              v
                           Streamlit (Ops + Quality + Concierge + Sentinel)
```

---

## 4) Repository Structure

```text
ai-hub-cloud/
├── config/
│   ├── gcp_config.yaml
│   └── prompt_templates.yaml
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
│   └── evaluate_rag_quality.py
├── src/
│   ├── backend/
│   │   ├── bq_client.py
│   │   ├── ops_chatbot.py
│   │   ├── vector_search.py
│   │   ├── local_hybrid_search.py
│   │   ├── sentinel_agent.py
│   │   ├── policies.py
│   │   ├── security.py
│   │   └── vertex_agent.py
│   └── frontend/
│       └── app.py
├── tests/unit/
├── requirements.txt
└── README.md
```

---

## 5) Streamlit Dashboard Modules

### 5.1 Operasyon Merkezi

- KPI cards
- Daily automated summary + TXT export
- Data freshness panel
- Display modes:
  - `Özet Kartlar`
  - `Operasyon Grafikleri`
  - `Coğrafi Görünüm`
  - `Ürün/Moda Analizi`
  - `Aksiyon Merkezi`

### 5.2 Model Kalite İzleme

- Delay model comparison
- Precision@K
- Churn calibration table
- Simulation drift table
- RAG evaluation summary
- N-run trend cards

### 5.3 Yapay Zeka Asistanı

- Profile selector:
  - Concierge (product/fashion)
  - Operations (risk/order)
- Controls:
  - Top-K slider
  - Source mode (`TheLook`, `All`, `Olist`)
  - Topic lock
  - Conversation reset
- Output:
  - Answer
  - Confidence + mode metadata
  - Source list / context drilldown
  - Follow-up suggestion buttons

---

## 6) Chatbot Behavior (Current)

### Concierge Profile

- Works without requiring IDs
- Best for:
  - Product recommendations
  - Fashion/category questions
  - Outfit requests (style/season/palette cues)
- Returns structured recommendation style with reasons and sources

### Operations Profile

- Best for:
  - Delay/churn/risk operational questions
  - Order tracking when `order_id` / `user_id` is provided
- Integrates naturally with Sentinel decisioning context

### Guardrails

- Out-of-scope keyword policy
- Domain intent checks
- Semantic intent classifier support
- Retrieval quality filters (low-sales suppression, source balance, grounding overlap)

---

## 7) Setup

### 7.1 Requirements

- Python 3.10+
- `gcloud`, `bq`
- BigQuery + Vertex AI permissions
- Service account credential file outside repository

### 7.2 Installation

```bash
cd /absolute/path/to/ai-hub-cloud
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 7.3 Environment

```bash
cp .env.example .env
```

Set `.env`:

```bash
GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/service-account.json"
GCP_PROJECT_ID="your-project-id"
GCP_REGION="europe-west1"
GCP_LLM_MODEL="gemini-2.5-flash"
GCP_TRANSLATION_MODEL="gemini-2.5-pro"
BQ_LOCATION="EU"
```

---

## 8) Runbook

Detailed operational guide (performance + chatbot + sentinel tuning):

- `/Users/gizemtotkanli/projects/ai-hub-cloud/docs/STREAMLIT_OPERATIONS_RUNBOOK.md`

### 8.1 Quick Checks

```bash
python scripts/security_preflight_check.py
pytest -q tests/unit
```

### 8.2 SQL + Model Pipeline

```bash
export PROJECT_ID="your-project-id"
export LOCATION="EU"
bash scripts/run_phase2_sql.sh
```

### 8.3 Full Pipeline (Recommended)

```bash
bash scripts/run_phase2_all.sh
```

### 8.4 Streamlit

```bash
streamlit run src/frontend/app.py --server.port 8502
```

Open:

- `http://localhost:8502`

---

## 9) Data Contracts and Quality Gates

- Churn contract:
  - SQL assertions in `sql/models/create_churn_model.sql`
  - Python check: `scripts/assert_churn_training_contract.py`
- RAG source balance:
  - `scripts/check_rag_source_balance.py`
- Drift gate:
  - PSI/KS thresholds configured in `config/gcp_config.yaml`
- RAG quality evaluation:
  - `scripts/generate_rag_eval_set.py`
  - `scripts/evaluate_rag_quality.py`

---

## 10) Security and Secret Hygiene

- `allow_api_key: false` policy support in config
- ADC/service-account-first auth mode
- Credential artifacts ignored in `.gitignore`
- Security preflight script before runs

Never commit:

- `.env`
- service account JSON
- private keys/tokens
- local machine paths/IP traces

---

## 11) Push-Safe Checklist

Run before commit/push:

```bash
cd /absolute/path/to/ai-hub-cloud
git status --short
git ls-files '*.json'

rg -n --hidden --glob '!.git/*' --glob '!venv/*' --glob '!.venv/*' --glob '!README.md' --glob '!.env.example' \
'BEGIN PRIVATE KEY|PRIVATE KEY-----|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16}|gserviceaccount\\.com|xox[baprs]-|sk-[A-Za-z0-9]{20,}'

rg -n --hidden --glob '!.git/*' --glob '!venv/*' --glob '!.venv/*' --glob '!README.md' --glob '!.env.example' \
'/Users/|C:\\\\Users\\\\|192\\.168\\.|127\\.0\\.0\\.1|10\\.[0-9]+\\.[0-9]+\\.[0-9]+'
```

---

## 12) Troubleshooting

### Slow UI refresh after click

- Streamlit reruns the script on interaction
- BigQuery fetches are dominant latency source
- Use:
  - active tab workflow
  - cache-friendly usage
  - smaller ad-hoc query scopes

### Sentinel threshold action error

- Fixed via pending-state update pattern (`ops_churn_threshold_pending`)
- If UI behaves unexpectedly:
  - refresh browser
  - clear Streamlit cache

### Chat quality feels weak

- Check assistant profile is correct
- Check source mode
- Increase `Top-K`
- Re-run embedding refresh pipeline
- Validate RAG eval and source balance scripts

---

## 13) CI

GitHub Actions (`.github/workflows/ci.yml`) runs:

- unit tests (`pytest -q tests/unit`)
- SQL dry-run script (`scripts/sql_dry_run.sh`)

---

## 14) Productionization Notes

Before live deployment:

- tighten IAM and service account scope
- set budget and quota alerts
- add secret scanning in CI/CD
- introduce audit logging + governance controls
- define SLOs for latency, freshness, and model quality thresholds
