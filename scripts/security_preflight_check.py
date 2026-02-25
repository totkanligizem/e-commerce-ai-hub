#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.security import validate_auth_mode
from src.backend.settings import load_config


def main() -> None:
    config = load_config()
    warnings = validate_auth_mode(config)

    print("Security preflight check")
    print(f"- GCP_PROJECT_ID: {os.getenv('GCP_PROJECT_ID')}")
    print(f"- GOOGLE_APPLICATION_CREDENTIALS: {os.getenv('GOOGLE_APPLICATION_CREDENTIALS')}")
    print(f"- GEMINI_API_KEY set: {'yes' if os.getenv('GEMINI_API_KEY') else 'no'}")

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")
        if os.getenv("GEMINI_API_KEY"):
            print("- Kritik: GEMINI_API_KEY tespit edildi. Sızıntı riski varsa derhal key rotate edin.")
            print("- Öneri: Üretimde yalnızca Service Account (ADC) + IAM least privilege kullanın.")
    else:
        print("\nNo policy warnings.")


if __name__ == "__main__":
    main()
