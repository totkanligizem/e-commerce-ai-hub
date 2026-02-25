from __future__ import annotations

import os
from pathlib import Path

import vertexai
import yaml
from dotenv import load_dotenv
from vertexai.generative_models import GenerativeModel

from src.backend.sentinel_agent import SentinelAgent
from src.backend.vector_search import VertexRAGService

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "gcp_config.yaml"


def _read_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_project_region(config: dict) -> tuple[str, str]:
    project_id = os.getenv("GCP_PROJECT_ID")
    region = os.getenv("GCP_REGION")

    # Supports both flat and nested config styles.
    if not project_id:
        project_id = config.get("project_id") or (config.get("project") or {}).get("project_id")
    if not region:
        region = config.get("region") or (config.get("project") or {}).get("region") or "europe-west1"

    if not project_id:
        raise ValueError("GCP project id not found. Set GCP_PROJECT_ID or config/gcp_config.yaml.")

    return project_id, region


def _resolve_model_name(config: dict) -> str:
    return (
        os.getenv("GCP_LLM_MODEL")
        or (config.get("models") or {}).get("remote_llm")
        or "gemini-2.5-flash"
    )


def say_hello_to_gemini(prompt: str = "Merhaba") -> str:
    """Sends a simple greeting to Gemini and returns the response text."""
    load_dotenv(override=True)
    config = _read_config()
    project_id, region = _resolve_project_region(config)
    model_name = _resolve_model_name(config)

    vertexai.init(project=project_id, location=region)
    model = GenerativeModel(model_name)
    response = model.generate_content(prompt)

    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text


def answer_with_rag(question: str, top_k: int = 5) -> dict:
    """Retrieves relevant product context and asks Gemini 2.5 Flash."""
    rag = VertexRAGService()
    return rag.answer(question=question, top_k=top_k)


def answer_with_hybrid_rag(question: str, top_k: int = 5) -> dict:
    """Alias for FAZ 2 RAG-02 local hybrid retrieval flow."""
    return answer_with_rag(question=question, top_k=top_k)


def sentinel_churn_brief(row: dict) -> dict:
    """Generate Sentinel action brief for a churn row."""
    return SentinelAgent().analyze_churn(row=row)


def sentinel_delay_brief(row: dict) -> dict:
    """Generate Sentinel action brief for a delay-risk row."""
    return SentinelAgent().analyze_delay(row=row)


if __name__ == "__main__":
    print(say_hello_to_gemini("Merhaba"))
