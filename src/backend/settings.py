from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gcp_config.yaml"
PROMPT_PATH = ROOT / "config" / "prompt_templates.yaml"

load_dotenv(ROOT / ".env", override=False)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config() -> dict[str, Any]:
    return _read_yaml(CONFIG_PATH)


def load_prompt_templates() -> dict[str, Any]:
    return _read_yaml(PROMPT_PATH)


def resolve_project_id(config: dict[str, Any]) -> str:
    project_id = (
        os.getenv("GCP_PROJECT_ID")
        or config.get("project_id")
        or (config.get("project") or {}).get("project_id")
    )
    if not project_id:
        raise ValueError("GCP project id bulunamadi. .env veya config/gcp_config.yaml kontrol edin.")
    return project_id


def resolve_region(config: dict[str, Any]) -> str:
    return (
        os.getenv("GCP_REGION")
        or config.get("region")
        or (config.get("project") or {}).get("region")
        or "europe-west1"
    )


def resolve_dataset_id(config: dict[str, Any]) -> str:
    return (
        config.get("dataset_id")
        or (config.get("bigquery") or {}).get("dataset_id")
        or "ai_hub_core"
    )
