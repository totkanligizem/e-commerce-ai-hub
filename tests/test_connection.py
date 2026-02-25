import os
from pathlib import Path

from dotenv import load_dotenv
from google.cloud import bigquery
import vertexai
from vertexai.generative_models import GenerativeModel
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "gcp_config.yaml"

load_dotenv(ROOT / ".env", override=True)


def _read_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_settings(config: dict) -> tuple[str, str, str]:
    project_id = (
        os.getenv("GCP_PROJECT_ID")
        or config.get("project_id")
        or (config.get("project") or {}).get("project_id")
    )
    region = (
        os.getenv("GCP_REGION")
        or config.get("region")
        or (config.get("project") or {}).get("region")
        or "europe-west1"
    )
    model_name = (
        os.getenv("GCP_LLM_MODEL")
        or (config.get("models") or {}).get("remote_llm")
        or "gemini-2.5-flash"
    )

    if not project_id:
        raise ValueError("Project id bulunamadı. .env veya config/gcp_config.yaml kontrol edin.")

    return project_id, region, model_name


config = _read_config()
PROJECT_ID, REGION, MODEL_NAME = _resolve_settings(config)

print(f"--- Bağlantı Testi Başlıyor: project={PROJECT_ID}, region={REGION}, model={MODEL_NAME} ---")


def test_bigquery() -> None:
    print("\n[1/2] BigQuery Test Ediliyor...")
    try:
        client = bigquery.Client(project=PROJECT_ID)
        datasets = list(client.list_datasets())
        print(f"✅ Başarılı! Bulunan Dataset Sayısı: {len(datasets)}")
        if datasets:
            print(f"   - İlk Dataset: {datasets[0].dataset_id}")
    except Exception as e:
        print(f"❌ BigQuery Hatası: {e}")


def test_vertex_ai() -> None:
    print("\n[2/2] Vertex AI (Gemini) Test Ediliyor...")
    try:
        vertexai.init(project=PROJECT_ID, location=REGION)
        model = GenerativeModel(MODEL_NAME)
        response = model.generate_content("Merhaba")
        print(f"✅ Başarılı! Model Yanıtı:\n   '{(response.text or '').strip()}'")
    except Exception as e:
        print(f"❌ Vertex AI Hatası: {e}")


if __name__ == "__main__":
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not cred_path:
        print("UYARI: GOOGLE_APPLICATION_CREDENTIALS ayarlanmamış!")
    elif not Path(cred_path).exists():
        print(f"UYARI: GOOGLE_APPLICATION_CREDENTIALS dosyası bulunamadı: {cred_path}")

    test_bigquery()
    test_vertex_ai()
