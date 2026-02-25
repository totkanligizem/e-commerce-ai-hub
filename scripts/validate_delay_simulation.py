#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import sys

from google.cloud import bigquery
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)

from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id


def _psi(expected: np.ndarray, actual: np.ndarray, bins: np.ndarray) -> float:
    exp_hist, _ = np.histogram(expected, bins=bins)
    act_hist, _ = np.histogram(actual, bins=bins)

    exp_pct = exp_hist / max(exp_hist.sum(), 1)
    act_pct = act_hist / max(act_hist.sum(), 1)

    exp_pct = np.clip(exp_pct, 1e-6, None)
    act_pct = np.clip(act_pct, 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    points = np.sort(np.unique(np.concatenate([a_sorted, b_sorted])))
    if points.size == 0:
        return 0.0

    cdf_a = np.searchsorted(a_sorted, points, side="right") / max(len(a_sorted), 1)
    cdf_b = np.searchsorted(b_sorted, points, side="right") / max(len(b_sorted), 1)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def main() -> None:
    config = load_config()
    project_id = resolve_project_id(config)
    dataset_id = resolve_dataset_id(config)
    location = ((config.get("bigquery") or {}).get("location") or "EU")
    drift_cfg = (config.get("guardrails") or {}).get("drift") or {}
    psi_threshold = float(drift_cfg.get("psi_alert_threshold", 0.2))
    ks_threshold = float(drift_cfg.get("ks_alert_threshold", 0.15))

    client = bigquery.Client(project=project_id)

    real_query = f"""
    SELECT delay_days
    FROM `{project_id}.{dataset_id}.vw_delay_training`
    WHERE delay_days IS NOT NULL
    """
    sim_query = f"""
    SELECT simulated_delay AS delay_days
    FROM `{project_id}.{dataset_id}.thelook_orders_simulated_delay`
    WHERE simulated_delay IS NOT NULL
    """
    real_df = client.query(real_query, location=location).to_dataframe()
    sim_df = client.query(sim_query, location=location).to_dataframe()

    if real_df.empty or sim_df.empty:
        raise RuntimeError("Validation failed: missing real/simulated delay data.")

    real = np.clip(real_df["delay_days"].astype(float).to_numpy(), 0, 60)
    simulated = np.clip(sim_df["delay_days"].astype(float).to_numpy(), 0, 60)
    bins = np.linspace(0, 60, 13)

    psi_value = _psi(expected=real, actual=simulated, bins=bins)
    ks_value = _ks_statistic(real, simulated)

    status = "OK"
    if psi_value >= psi_threshold or ks_value >= ks_threshold:
        status = "ALERT"

    out_df = pd.DataFrame(
        [
            {
                "validation_ts": pd.Timestamp.utcnow(),
                "psi": float(psi_value),
                "ks_stat": float(ks_value),
                "psi_threshold": psi_threshold,
                "ks_threshold": ks_threshold,
                "status": status,
                "real_sample_size": int(len(real)),
                "sim_sample_size": int(len(simulated)),
            }
        ]
    )

    table_id = f"{project_id}.{dataset_id}.delay_simulation_validation"
    job_cfg = bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
    client.load_table_from_dataframe(out_df, table_id, job_config=job_cfg, location=location).result()

    print("Delay simulation validation completed.")
    print(f"status={status} psi={psi_value:.6f} ks={ks_value:.6f}")


if __name__ == "__main__":
    main()
