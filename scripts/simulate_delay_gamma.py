#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from google.cloud import bigquery


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "gcp_config.yaml"
load_dotenv(ROOT / ".env", override=True)


def _read_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_runtime(config: dict) -> tuple[str, str, str]:
    project_id = (
        os.getenv("GCP_PROJECT_ID")
        or config.get("project_id")
        or (config.get("project") or {}).get("project_id")
    )
    if not project_id:
        raise ValueError("GCP project id not found. Set GCP_PROJECT_ID or config/gcp_config.yaml.")

    location = (
        os.getenv("BQ_LOCATION")
        or (config.get("bigquery") or {}).get("location")
        or "EU"
    )
    dataset_id = (
        config.get("dataset_id")
        or (config.get("bigquery") or {}).get("dataset_id")
        or "ai_hub_core"
    )
    return project_id, location, dataset_id


def _fit_gamma_moments(delay_values: pd.Series) -> tuple[float, float, float, float]:
    positive = delay_values[delay_values > 0].astype(float)
    if positive.empty:
        raise ValueError("Gamma fit failed: positive delay sample is empty.")

    mean_delay = float(positive.mean())
    std_delay = float(positive.std(ddof=1))
    variance = max(std_delay * std_delay, 1e-9)

    shape = max((mean_delay * mean_delay) / variance, 1e-6)
    scale = max(variance / max(mean_delay, 1e-9), 1e-6)
    return shape, scale, mean_delay, std_delay


def main() -> None:
    config = _read_config()
    project_id, location, dataset_id = _resolve_runtime(config)
    seed = int(os.getenv("SIMULATION_SEED", "42"))

    client = bigquery.Client(project=project_id)

    olist_delay_query = f"""
    SELECT delay_days
    FROM `{project_id}.{dataset_id}.vw_delay_training`
    WHERE delay_days IS NOT NULL
    """
    delay_df = client.query(olist_delay_query, location=location).to_dataframe()
    if delay_df.empty:
        raise RuntimeError("No rows returned from vw_delay_training.")

    delay_series = pd.to_numeric(delay_df["delay_days"], errors="coerce").fillna(0.0)
    no_delay_share = float((delay_series <= 0).mean())
    delay_share = max(0.0, min(1.0, 1.0 - no_delay_share))
    shape, scale, mean_delay, std_delay = _fit_gamma_moments(delay_series)

    thelook_orders_query = f"""
    SELECT *
    FROM `{project_id}.{dataset_id}.thelook_orders_clean`
    """
    orders_df = client.query(thelook_orders_query, location=location).to_dataframe()
    if orders_df.empty:
        raise RuntimeError("No rows returned from thelook_orders_clean.")

    rng = np.random.default_rng(seed)
    sampled_delay = rng.gamma(shape=shape, scale=scale, size=len(orders_df))
    has_delay_mask = rng.random(len(orders_df)) < delay_share

    simulated_delay = np.zeros(len(orders_df), dtype=np.float64)
    simulated_delay[has_delay_mask] = np.maximum(1.0, np.rint(sampled_delay[has_delay_mask]))

    orders_df["simulated_delay"] = np.clip(simulated_delay, 0, 60).astype("int64")
    orders_df["simulated_delay_source"] = "olist_zeroinflated_gamma_moments"
    orders_df["simulated_delay_seed"] = seed

    created_at_ts = pd.to_datetime(orders_df["created_at"], utc=True, errors="coerce")
    orders_df["simulated_delivered_at"] = created_at_ts + pd.to_timedelta(
        orders_df["simulated_delay"], unit="D"
    )

    params_df = pd.DataFrame(
        [
            {
                "shape": shape,
                "scale": scale,
                "mean_delay": mean_delay,
                "std_delay": std_delay,
                "no_delay_share": no_delay_share,
                "delay_share": delay_share,
                "positive_sample_size": int((delay_df["delay_days"] > 0).sum()),
                "seed": seed,
                "updated_at": pd.Timestamp.utcnow(),
            }
        ]
    )

    orders_table = f"{project_id}.{dataset_id}.thelook_orders_simulated_delay"
    params_table = f"{project_id}.{dataset_id}.olist_delay_gamma_params"

    load_cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    client.load_table_from_dataframe(
        orders_df, orders_table, job_config=load_cfg, location=location
    ).result()
    client.load_table_from_dataframe(
        params_df, params_table, job_config=load_cfg, location=location
    ).result()

    print("ML-02 delay simulation completed.")
    print(f"Project: {project_id}, Dataset: {dataset_id}, Location: {location}")
    print(f"Rows written: {len(orders_df)} -> {orders_table}")
    print(
        "Gamma params: "
        f"shape={shape:.6f}, scale={scale:.6f}, mean={mean_delay:.6f}, std={std_delay:.6f}"
    )
    print(f"Delay mix: no_delay_share={no_delay_share:.4f}, delay_share={delay_share:.4f}")


if __name__ == "__main__":
    main()
