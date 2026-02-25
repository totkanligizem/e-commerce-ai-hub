from src.backend.policies import get_churn_decision, get_delay_decision


def _config() -> dict:
    return {
        "policies": {
            "churn": {
                "thresholds": [
                    {"min_score": 0.75, "label": "Kritik", "action": "A"},
                    {"min_score": 0.65, "label": "Yuksek", "action": "B"},
                    {"min_score": 0.55, "label": "Orta", "action": "C"},
                    {"min_score": 0.00, "label": "Dusuk", "action": "D"},
                ]
            },
            "delay": {
                "thresholds": [
                    {"min_days": 8.0, "label": "Kritik", "action": "X"},
                    {"min_days": 5.0, "label": "Yuksek", "action": "Y"},
                    {"min_days": 3.0, "label": "Orta", "action": "Z"},
                    {"min_days": 0.0, "label": "Dusuk", "action": "W"},
                ]
            },
        }
    }


def test_churn_policy_band_mapping() -> None:
    cfg = _config()
    assert get_churn_decision(cfg, 0.80).label == "Kritik"
    assert get_churn_decision(cfg, 0.70).label == "Yuksek"
    assert get_churn_decision(cfg, 0.60).label == "Orta"
    assert get_churn_decision(cfg, 0.10).label == "Dusuk"


def test_delay_policy_band_mapping() -> None:
    cfg = _config()
    assert get_delay_decision(cfg, 10.0).label == "Kritik"
    assert get_delay_decision(cfg, 6.0).label == "Yuksek"
    assert get_delay_decision(cfg, 3.5).label == "Orta"
    assert get_delay_decision(cfg, 1.0).label == "Dusuk"
