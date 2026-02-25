from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)

from src.backend.sentinel_agent import SentinelAgent


if __name__ == "__main__":
    sentinel = SentinelAgent()

    churn_row = {
        "user_id": 41202,
        "risk_score": 0.6125,
        "predicted_label": 1,
        "days_since_last_order": 658,
        "order_count_90d": 0,
        "gross_revenue_180d": 0,
        "sessions_90d": 0,
    }
    delay_row = {
        "order_id": "4d7dc7fe5a388ead18c9355d74c49998",
        "predicted_delay_days": 13.0496,
        "customer_state": "MA",
        "seller_state": "MA",
        "promised_delivery_days": 3,
    }

    print("=== Sentinel Churn ===")
    print(sentinel.analyze_churn(churn_row)["narrative"])
    print("\n=== Sentinel Delay ===")
    print(sentinel.analyze_delay(delay_row)["narrative"])
