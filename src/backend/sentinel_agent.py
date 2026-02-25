from __future__ import annotations

import os
import time
from typing import Any

import vertexai
from vertexai.generative_models import GenerativeModel

from src.backend.bq_client import BigQueryClient
from src.backend.policies import get_churn_decision, get_delay_decision
from src.backend.security import record_request_event, throttle_requests
from src.backend.settings import (
    load_config,
    load_prompt_templates,
    resolve_project_id,
    resolve_region,
)


class SentinelAgent:
    """Predictive Ops / Data-to-Text assistant for risk interpretation."""

    def __init__(self) -> None:
        self.config = load_config()
        prompts = load_prompt_templates()

        self.project_id = resolve_project_id(self.config)
        self.region = resolve_region(self.config)
        self.model_name = (
            os.getenv("GCP_LLM_MODEL")
            or (self.config.get("models") or {}).get("remote_llm")
            or "gemini-2.5-flash"
        )
        self.system_instruction = (
            ((prompts.get("sentinel_agent") or {}).get("system_instruction") or "").strip()
        )

        guard = (self.config.get("guardrails") or {}).get("sentinel") or {}
        rag_guard = (self.config.get("guardrails") or {}).get("rag") or {}
        self.max_output_tokens = int(guard.get("max_output_tokens", 240))
        self.temperature = float(guard.get("temperature", 0.1))
        self.timeout_seconds = int(guard.get("timeout_seconds", 20))
        self.retry_attempts = int(guard.get("retry_attempts", rag_guard.get("retry_attempts", 3)))
        self.retry_backoff = float(guard.get("retry_backoff_seconds", rag_guard.get("retry_backoff_seconds", 1.25)))
        self.max_requests_per_minute = int(
            guard.get("max_requests_per_minute", rag_guard.get("max_requests_per_minute", 30))
        )

        vertexai.init(project=self.project_id, location=self.region)
        self.model = GenerativeModel(self.model_name, system_instruction=self.system_instruction)
        self.bq = BigQueryClient()
        self.delay_rmse_map = self._load_delay_rmse_map()
        self.churn_calibration_profile = self._load_churn_calibration_profile()
        self.delay_drift_penalty = self._load_delay_drift_penalty()
        quality_cfg = self.config.get("quality_contracts") or {}
        sentinel_cfg = quality_cfg.get("sentinel") or {}
        self.confidence_mapping_version = str(sentinel_cfg.get("confidence_mapping_version", "unified_v1"))

    def _load_delay_rmse_map(self) -> dict[str, float]:
        mapping: dict[str, float] = {}
        try:
            df = self.bq.get_delay_model_comparison()
        except Exception:
            return mapping
        if df.empty:
            return mapping
        for _, row in df.iterrows():
            model_name = str(row.get("model_name") or "").strip().lower()
            rmse = float(row.get("rmse") or 0.0)
            if model_name and rmse > 0:
                mapping[model_name] = rmse
        return mapping

    def _load_churn_calibration_profile(self) -> list[dict[str, float]]:
        profile: list[dict[str, float]] = []
        try:
            df = self.bq.get_churn_calibration()
        except Exception:
            return profile
        if df.empty:
            return profile
        pred_col = "avg_predicted_prob" if "avg_predicted_prob" in df.columns else "avg_pred_prob"
        actual_col = "actual_positive_rate"
        gap_col = "calibration_gap"
        if pred_col not in df.columns or actual_col not in df.columns:
            return profile
        for _, row in df.iterrows():
            pred = float(row.get(pred_col) or 0.0)
            actual = float(row.get(actual_col) or 0.0)
            gap = float(row.get(gap_col) or abs(pred - actual))
            profile.append({"pred": pred, "actual": actual, "gap": gap})
        profile.sort(key=lambda r: r["pred"])
        return profile

    def _load_delay_drift_penalty(self) -> float:
        try:
            df = self.bq.get_simulation_validation()
        except Exception:
            return 0.0
        if df.empty:
            return 0.0
        row = df.iloc[0]
        status = str(row.get("status") or "OK").upper()
        psi = float(row.get("psi") or 0.0)
        ks = float(row.get("ks_stat") or 0.0)
        psi_thr = float(row.get("psi_threshold") or 0.2)
        ks_thr = float(row.get("ks_threshold") or 0.15)
        if status == "ALERT":
            return 0.25
        psi_over = max(0.0, psi - psi_thr)
        ks_over = max(0.0, ks - ks_thr)
        return self._clamp01((psi_over * 0.8) + (ks_over * 1.2))

    def _generate(self, prompt: str) -> str:
        last_error: Exception | None = None
        started = time.perf_counter()
        for attempt in range(1, self.retry_attempts + 1):
            try:
                throttle_requests(self.max_requests_per_minute)
                response = self.model.generate_content(
                    prompt,
                    generation_config={
                        "max_output_tokens": self.max_output_tokens,
                        "temperature": self.temperature,
                    },
                    request_options={"timeout": float(max(1, getattr(self, "timeout_seconds", 12)))},
                )
                record_request_event(
                    success=True,
                    retries=max(0, attempt - 1),
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    timed_out=False,
                )
                return (response.text or "").strip()
            except Exception as exc:
                last_error = exc
                if attempt >= self.retry_attempts:
                    break
                time.sleep(self.retry_backoff * attempt)
        if last_error is not None:
            error_text = str(last_error).lower()
            is_timeout = ("timeout" in error_text) or ("deadline" in error_text)
            record_request_event(
                success=False,
                retries=max(0, self.retry_attempts - 1),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                timed_out=is_timeout,
            )
            raise last_error
        return ""

    @staticmethod
    def _is_valid_narrative(text: str) -> bool:
        if not text:
            return False
        stripped = text.strip()
        return len(stripped) >= 40 and ("Risk etiketi" in stripped or "1)" in stripped)

    @staticmethod
    def _impact_level_from_label(label: str) -> str:
        key = str(label or "").strip().lower()
        if key in {"kritik", "critical"}:
            return "Yuksek"
        if key in {"yuksek", "high"}:
            return "Orta-Yuksek"
        if key in {"orta", "medium"}:
            return "Orta"
        return "Dusuk"

    @staticmethod
    def _expected_window(domain: str, label: str) -> str:
        key = str(label or "").strip().lower()
        domain_key = str(domain or "").strip().lower()
        if domain_key == "delay":
            if key == "kritik":
                return "0-24 saat"
            if key == "yuksek":
                return "24-48 saat"
            if key == "orta":
                return "2-5 gun"
            return "5-7 gun izleme"
        if key == "kritik":
            return "24 saat"
        if key == "yuksek":
            return "1-3 gun"
        if key == "orta":
            return "3-7 gun"
        return "7-14 gun izleme"

    @staticmethod
    def _normalize_narrative(
        *,
        narrative: str,
        confidence: float,
        impact_level: str,
        expected_window: str,
    ) -> str:
        lines = [ln.strip() for ln in (narrative or "").splitlines() if ln.strip()]
        cleaned = [
            ln
            for ln in lines
            if "guven skoru" not in ln.lower()
            and "etki seviyesi" not in ln.lower()
            and "beklenen sonuc penceresi" not in ln.lower()
        ]
        cleaned.append(f"4) Guven skoru: {confidence:.2f}")
        cleaned.append(f"5) Etki seviyesi: {impact_level}")
        cleaned.append(f"6) Beklenen sonuc penceresi: {expected_window}")
        return "\n".join(cleaned)

    @staticmethod
    def _clamp01(value: float) -> float:
        return min(max(float(value), 0.0), 1.0)

    def _lookup_churn_gap(self, risk_score: float) -> float:
        if not self.churn_calibration_profile:
            return 0.0
        nearest = min(self.churn_calibration_profile, key=lambda r: abs(float(r["pred"]) - float(risk_score)))
        return float(nearest.get("gap") or 0.0)

    def _unified_confidence(
        self,
        *,
        raw_signal: float,
        calibration_gap: float = 0.0,
        model_error_scale: float = 0.0,
        drift_penalty: float = 0.0,
        return_components: bool = False,
    ) -> float | dict[str, Any]:
        signal = self._clamp01(raw_signal)
        gap_penalty = self._clamp01(calibration_gap)
        err_penalty = self._clamp01(model_error_scale)
        drift = self._clamp01(drift_penalty)
        reliability = self._clamp01(1.0 - (0.45 * gap_penalty) - (0.35 * err_penalty) - (0.20 * drift))
        confidence = 0.30 + (0.50 * signal) + (0.20 * reliability)
        clamped = self._clamp01(confidence)
        if not return_components:
            return clamped
        return {
            "mapping_version": self.confidence_mapping_version,
            "signal_score": round(signal, 4),
            "reliability_score": round(reliability, 4),
            "calibration_gap": round(gap_penalty, 4),
            "model_error_scale": round(err_penalty, 4),
            "drift_penalty": round(drift, 4),
            "confidence": round(clamped, 4),
        }

    def _calibrated_churn_confidence(self, row: dict[str, Any], risk_score: float) -> tuple[float, dict[str, Any]]:
        calibrated = row.get("calibrated_risk_score")
        calibrated_value: float | None = None
        try:
            if calibrated is not None:
                calibrated_value = self._clamp01(float(calibrated))
        except Exception:
            calibrated_value = None
        if calibrated_value is None:
            calibrated_value = self._clamp01(risk_score)
        gap = abs(calibrated_value - self._clamp01(risk_score))
        if gap <= 1e-6:
            gap = self._lookup_churn_gap(risk_score)
        payload = self._unified_confidence(
            raw_signal=calibrated_value,
            calibration_gap=gap,
            model_error_scale=0.0,
            drift_penalty=0.0,
            return_components=True,
        )
        if not isinstance(payload, dict):
            payload = {}
        confidence = float((payload or {}).get("confidence") or 0.0)
        return confidence, payload

    def _calibrated_delay_confidence(self, row: dict[str, Any], delay_days: float) -> tuple[float, dict[str, Any]]:
        model_hint = str(row.get("model_source") or "").lower()
        if "boosted" in model_hint:
            rmse = self.delay_rmse_map.get("delay_prediction_bt_model")
        elif "delay_predictions" in model_hint:
            rmse = self.delay_rmse_map.get("delay_prediction_model")
        else:
            rmse = (
                self.delay_rmse_map.get("delay_prediction_bt_model")
                or self.delay_rmse_map.get("delay_prediction_model")
                or 7.5
            )
        rmse = float(rmse or 7.5)
        delay = max(float(delay_days), 0.0)
        raw_signal = self._clamp01(delay / (delay + max(rmse, 0.1)))
        model_error_scale = self._clamp01(rmse / max(delay + rmse, 0.1))
        payload = self._unified_confidence(
            raw_signal=raw_signal,
            calibration_gap=0.0,
            model_error_scale=model_error_scale,
            drift_penalty=self.delay_drift_penalty,
            return_components=True,
        )
        if not isinstance(payload, dict):
            payload = {}
        confidence = float((payload or {}).get("confidence") or 0.0)
        return confidence, payload

    def analyze_churn(self, row: dict[str, Any]) -> dict[str, Any]:
        risk_score = float(row.get("risk_score", 0.0))
        decision = get_churn_decision(self.config, risk_score=risk_score)
        confidence, confidence_details = self._calibrated_churn_confidence(row=row, risk_score=risk_score)
        impact_level = self._impact_level_from_label(decision.label)
        expected_window = self._expected_window("churn", decision.label)

        prompt = (
            "CHURN RISK KAYDI:\n"
            f"- user_id: {row.get('user_id')}\n"
            f"- risk_score: {risk_score:.4f}\n"
            f"- predicted_label: {row.get('predicted_label')}\n"
            f"- days_since_last_order: {row.get('days_since_last_order')}\n"
            f"- order_count_90d: {row.get('order_count_90d')}\n"
            f"- gross_revenue_180d: {row.get('gross_revenue_180d')}\n"
            f"- sessions_90d: {row.get('sessions_90d')}\n\n"
            f"Politika etiketi: {decision.label}\n"
            f"Politika aksiyonu: {decision.action}\n"
            "Yanitini belirlenen formatta ver."
        )

        try:
            narrative = self._generate(prompt=prompt)
            if not self._is_valid_narrative(narrative):
                raise RuntimeError("Low quality sentinel output.")
        except Exception:
            narrative = (
                f"1) Risk etiketi: {decision.label}\n"
                f"2) Gerekce: Risk skoru {risk_score:.3f} oldugu icin bu segment onceliklidir.\n"
                f"3) Aksiyon plani:\n- {decision.action}\n"
                f"4) Guven skoru: {confidence:.2f}\n"
                f"5) Etki seviyesi: {impact_level}\n"
                f"6) Beklenen sonuc penceresi: {expected_window}"
            )
        narrative = self._normalize_narrative(
            narrative=narrative,
            confidence=confidence,
            impact_level=impact_level,
            expected_window=expected_window,
        )
        return {
            "agent": "sentinel",
            "domain": "churn",
            "risk_label": decision.label,
            "recommended_action": decision.action,
            "impact_level": impact_level,
            "expected_outcome_window": expected_window,
            "confidence": round(confidence, 4),
            "confidence_details": confidence_details,
            "narrative": narrative,
        }

    def analyze_delay(self, row: dict[str, Any]) -> dict[str, Any]:
        delay_days = float(row.get("predicted_delay_days", 0.0))
        decision = get_delay_decision(self.config, predicted_delay_days=delay_days)
        confidence, confidence_details = self._calibrated_delay_confidence(row=row, delay_days=delay_days)
        impact_level = self._impact_level_from_label(decision.label)
        expected_window = self._expected_window("delay", decision.label)

        prompt = (
            "DELAY RISK KAYDI:\n"
            f"- order_id: {row.get('order_id')}\n"
            f"- predicted_delay_days: {delay_days:.4f}\n"
            f"- customer_state: {row.get('customer_state')}\n"
            f"- seller_state: {row.get('seller_state')}\n"
            f"- promised_delivery_days: {row.get('promised_delivery_days')}\n\n"
            f"Politika etiketi: {decision.label}\n"
            f"Politika aksiyonu: {decision.action}\n"
            "Yanitini belirlenen formatta ver."
        )

        try:
            narrative = self._generate(prompt=prompt)
            if not self._is_valid_narrative(narrative):
                raise RuntimeError("Low quality sentinel output.")
        except Exception:
            narrative = (
                f"1) Risk etiketi: {decision.label}\n"
                f"2) Gerekce: Tahmini gecikme {delay_days:.2f} gun oldugu icin teslimat riski artmistir.\n"
                f"3) Aksiyon plani:\n- {decision.action}\n"
                f"4) Guven skoru: {confidence:.2f}\n"
                f"5) Etki seviyesi: {impact_level}\n"
                f"6) Beklenen sonuc penceresi: {expected_window}"
            )
        narrative = self._normalize_narrative(
            narrative=narrative,
            confidence=confidence,
            impact_level=impact_level,
            expected_window=expected_window,
        )
        return {
            "agent": "sentinel",
            "domain": "delay",
            "risk_label": decision.label,
            "recommended_action": decision.action,
            "impact_level": impact_level,
            "expected_outcome_window": expected_window,
            "confidence": round(confidence, 4),
            "confidence_details": confidence_details,
            "narrative": narrative,
        }
