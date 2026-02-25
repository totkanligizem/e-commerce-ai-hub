from pathlib import Path
import os

from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel

# .env'i zorla yükle (terminalde başka env varsa ezsin)
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

project_id = os.getenv("GCP_PROJECT_ID")
region = os.getenv("GCP_REGION", "europe-west1")
model_name = os.getenv("GCP_LLM_MODEL", "gemini-2.5-flash")
cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

print("PROJECT:", project_id)
print("REGION :", region)
print("MODEL  :", model_name)
print("CREDS  :", cred_path)

if not project_id:
    raise ValueError("GCP_PROJECT_ID yok")
if not cred_path or not Path(cred_path).exists():
    raise FileNotFoundError(f"Credential dosyası yok: {cred_path}")

vertexai.init(project=project_id, location=region)
model = GenerativeModel(model_name)

prompt = "Merhaba, bağlantı testi yapıyorum. Türkiye'nin başkenti neresidir?"
response = model.generate_content(prompt)

print("\nPROMPT:")
print(prompt)
print("\nRESPONSE:")
print((response.text or "").strip())
