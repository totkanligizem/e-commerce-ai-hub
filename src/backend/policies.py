from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RiskDecision:
    label: str
    action: str


def _sorted_rules(rules: list[dict[str, Any]], threshold_key: str) -> list[dict[str, Any]]:
    return sorted(rules, key=lambda r: float(r.get(threshold_key, 0.0)), reverse=True)


def get_churn_decision(config: dict[str, Any], risk_score: float) -> RiskDecision:
    rules = (((config.get("policies") or {}).get("churn") or {}).get("thresholds") or [])
    for rule in _sorted_rules(rules, "min_score"):
        if risk_score >= float(rule.get("min_score", 0.0)):
            return RiskDecision(
                label=str(rule.get("label", "Bilinmiyor")),
                action=str(rule.get("action", "Aksiyon tanımlı değil.")),
            )
    return RiskDecision(label="Bilinmiyor", action="Aksiyon tanımlı değil.")


def get_delay_decision(config: dict[str, Any], predicted_delay_days: float) -> RiskDecision:
    rules = (((config.get("policies") or {}).get("delay") or {}).get("thresholds") or [])
    for rule in _sorted_rules(rules, "min_days"):
        if predicted_delay_days >= float(rule.get("min_days", 0.0)):
            return RiskDecision(
                label=str(rule.get("label", "Bilinmiyor")),
                action=str(rule.get("action", "Aksiyon tanımlı değil.")),
            )
    return RiskDecision(label="Bilinmiyor", action="Aksiyon tanımlı değil.")
