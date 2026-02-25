from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.backend.bq_client import BigQueryClient
from src.backend.ops_chatbot import OpsChatbotService


def _has_runtime_credentials() -> bool:
    project_id = os.getenv("GCP_PROJECT_ID")
    creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    return bool(project_id and creds and Path(creds).exists())


def _integration_enabled() -> bool:
    return os.getenv("RUN_INTEGRATION_TESTS", "0").strip() == "1"


@pytest.mark.skipif(
    not (_integration_enabled() and _has_runtime_credentials()),
    reason=(
        "Integration smoke requires RUN_INTEGRATION_TESTS=1 plus "
        "GCP_PROJECT_ID and GOOGLE_APPLICATION_CREDENTIALS."
    ),
)
def test_bq_smoke_metrics_shape() -> None:
    bq = BigQueryClient()
    metrics = bq.get_ops_dashboard_metrics(churn_threshold=0.65, delay_threshold=3.0)
    required = {
        "high_risk_users",
        "avg_risk_score",
        "delay_risk_orders",
        "p95_predicted_delay_days",
        "delay_model_source",
    }
    assert required.issubset(metrics.keys())


@pytest.mark.skipif(
    not (_integration_enabled() and _has_runtime_credentials()),
    reason=(
        "Integration smoke requires RUN_INTEGRATION_TESTS=1 plus "
        "GCP_PROJECT_ID and GOOGLE_APPLICATION_CREDENTIALS."
    ),
)
def test_chatbot_guardrail_smoke() -> None:
    bot = OpsChatbotService()
    result = bot.chat("Rakip fiyatları nedir?")
    assert result.get("mode") == "guardrail"
    assert "Bu bilgiye sahip değilim" in (result.get("answer") or "")
