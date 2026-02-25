from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Lock
from typing import Any


_RATE_LOCK = Lock()
_LAST_REQUEST_TS = 0.0
_REQUEST_COUNT = 0
_RETRY_COUNT = 0
_ERROR_COUNT = 0
_TIMEOUT_COUNT = 0
_TOTAL_LATENCY_MS = 0.0
_LATENCY_SAMPLES = 0


def validate_auth_mode(config: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    sec_cfg = config.get("security") or {}
    allow_api_key = bool(sec_cfg.get("allow_api_key", False))
    require_credentials_file = bool(sec_cfg.get("require_credentials_file", True))

    if not allow_api_key and os.getenv("GEMINI_API_KEY"):
        warnings.append("GEMINI_API_KEY tespit edildi. Policy geregi Service Account (ADC) tercih edilmelidir.")

    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if require_credentials_file and (not cred_path or not Path(cred_path).exists()):
        warnings.append("GOOGLE_APPLICATION_CREDENTIALS bulunamadi veya dosya yolu gecersiz.")

    return warnings


def throttle_requests(max_requests_per_minute: int) -> None:
    global _LAST_REQUEST_TS, _REQUEST_COUNT
    if max_requests_per_minute <= 0:
        return

    min_interval = 60.0 / float(max_requests_per_minute)
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TS
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        _LAST_REQUEST_TS = time.monotonic()
        _REQUEST_COUNT += 1


def record_request_event(
    *,
    success: bool,
    retries: int = 0,
    latency_ms: float | None = None,
    timed_out: bool = False,
) -> None:
    global _RETRY_COUNT, _ERROR_COUNT, _TIMEOUT_COUNT, _TOTAL_LATENCY_MS, _LATENCY_SAMPLES
    with _RATE_LOCK:
        _RETRY_COUNT += max(0, int(retries))
        if not success:
            _ERROR_COUNT += 1
        if timed_out:
            _TIMEOUT_COUNT += 1
        if latency_ms is not None:
            _TOTAL_LATENCY_MS += max(0.0, float(latency_ms))
            _LATENCY_SAMPLES += 1


def get_request_telemetry() -> dict[str, float]:
    with _RATE_LOCK:
        request_count = max(1, int(_REQUEST_COUNT))
        avg_latency_ms = (_TOTAL_LATENCY_MS / _LATENCY_SAMPLES) if _LATENCY_SAMPLES > 0 else 0.0
        return {
            "request_count": float(_REQUEST_COUNT),
            "last_request_monotonic": float(_LAST_REQUEST_TS),
            "retry_count": float(_RETRY_COUNT),
            "error_count": float(_ERROR_COUNT),
            "timeout_count": float(_TIMEOUT_COUNT),
            "error_rate": float(_ERROR_COUNT) / float(request_count),
            "timeout_rate": float(_TIMEOUT_COUNT) / float(request_count),
            "avg_latency_ms": float(avg_latency_ms),
        }
