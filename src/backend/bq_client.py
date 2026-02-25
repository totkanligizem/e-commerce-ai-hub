from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import os
from typing import Any

from google.cloud import bigquery
import pandas as pd

from src.backend.policies import get_churn_decision, get_delay_decision
from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id


class BigQueryClient:
    """BigQuery access layer for dashboard and QA queries."""

    def __init__(self) -> None:
        self.config = load_config()
        self.project_id = resolve_project_id(self.config)
        self.dataset_id = resolve_dataset_id(self.config)

        self.tables = ((self.config.get("bigquery") or {}).get("tables") or {})
        self.models = self.config.get("models") or {}
        self.client = bigquery.Client(project=self.project_id)
        self._column_cache: dict[str, set[str]] = {}
        self._last_query_errors: list[dict[str, Any]] = []
        self._memo_cache: dict[str, tuple[datetime, Any]] = {}
        self._geo_state_centroids_cache: pd.DataFrame | None = None
        self._geo_state_centroids_cached_at: datetime | None = None

    def _table_ref(self, table_name: str) -> str:
        return f"`{self.project_id}.{self.dataset_id}.{table_name}`"

    def _table_columns(self, table_name: str) -> set[str]:
        if table_name in self._column_cache:
            return self._column_cache[table_name]
        query = f"""
        SELECT column_name
        FROM `{self.project_id}.{self.dataset_id}.INFORMATION_SCHEMA.COLUMNS`
        WHERE table_name = @table_name
        """
        df = self._query(
            query,
            params=[bigquery.ScalarQueryParameter("table_name", "STRING", table_name)],
        )
        cols = set(df["column_name"].astype(str).tolist()) if not df.empty else set()
        self._column_cache[table_name] = cols
        return cols

    @staticmethod
    def _first_existing_column(columns: set[str], candidates: list[str]) -> str | None:
        for col in candidates:
            if col in columns:
                return col
        return None

    def _resolve_delay_prediction_table(self, min_delay_threshold: float | None = None) -> str:
        cache_key = (
            "delay_table::none"
            if min_delay_threshold is None
            else f"delay_table::{float(min_delay_threshold):.2f}"
        )
        cached = self._memo_get(cache_key, ttl_seconds=300)
        if isinstance(cached, str) and cached:
            return cached

        preferred = self.tables.get("delay_predictions_boosted", "delay_predictions_boosted")
        fallback = self.tables.get("delay_predictions", "delay_predictions")

        if min_delay_threshold is None:
            for table_name in [preferred, fallback]:
                count_query = f"SELECT COUNT(*) AS c FROM {self._table_ref(table_name)}"
                df = self._query(count_query)
                if not df.empty and int(df.iloc[0]["c"]) > 0:
                    self._memo_set(cache_key, table_name)
                    return table_name
            self._memo_set(cache_key, preferred)
            return preferred

        candidates: list[tuple[str, int, int]] = []
        for idx, table_name in enumerate([preferred, fallback]):
            stats_query = f"""
            SELECT
              COUNT(*) AS total_count,
              COUNTIF(predicted_delay_days >= @min_delay) AS risky_count
            FROM {self._table_ref(table_name)}
            """
            df = self._query(
                stats_query,
                params=[bigquery.ScalarQueryParameter("min_delay", "FLOAT64", float(min_delay_threshold))],
            )
            if df.empty:
                continue
            total_count = int(df.iloc[0].get("total_count") or 0)
            risky_count = int(df.iloc[0].get("risky_count") or 0)
            if total_count <= 0:
                continue
            # idx keeps preference order in tie case (boosted first).
            candidates.append((table_name, risky_count, -idx))

        if candidates:
            candidates.sort(key=lambda t: (t[1], t[2]), reverse=True)
            resolved = candidates[0][0]
            self._memo_set(cache_key, resolved)
            return resolved
        self._memo_set(cache_key, preferred)
        return preferred

    def _delay_model_label(self, table_name: str) -> str:
        boosted = self.tables.get("delay_predictions_boosted", "delay_predictions_boosted")
        linear = self.tables.get("delay_predictions", "delay_predictions")
        if table_name == boosted:
            return f"Boosted Tree Regressor ({boosted})"
        if table_name == linear:
            return f"Linear Regression ({linear})"
        return table_name

    def _expected_refresh_minutes(self, source_name: str, table_name: str) -> int:
        embedding_table = self.tables.get("rag_embeddings", "product_embeddings")
        refresh_cfg = self.config.get("embedding_refresh") or {}
        schedule = str(refresh_cfg.get("schedule") or "daily").strip().lower()
        incremental_hours = int(refresh_cfg.get("incremental_hours") or 24)
        if schedule == "weekly":
            schedule_minutes = 7 * 24 * 60
        elif schedule == "hourly":
            schedule_minutes = 60
        else:
            schedule_minutes = 24 * 60
        embedding_minutes = max(schedule_minutes, max(1, incremental_hours) * 60)

        daily_tables = {
            self.tables.get("churn_predictions", "churn_predictions"),
            self.tables.get("delay_predictions", "delay_predictions"),
            self.tables.get("delay_predictions_boosted", "delay_predictions_boosted"),
            self.tables.get("rag_eval_summary", "rag_eval_summary"),
            self.tables.get("delay_sim_validation", "delay_simulation_validation"),
        }
        if table_name == embedding_table:
            return max(60, embedding_minutes)
        if table_name in daily_tables:
            return 24 * 60

        source_low = (source_name or "").lower()
        if "embedding" in source_low:
            return max(60, embedding_minutes)
        return 24 * 60

    def _record_query_error(self, query_name: str, exc: Exception) -> None:
        self._last_query_errors.append(
            {
                "query_name": query_name or "unknown_query",
                "error": str(exc),
                "observed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._last_query_errors = self._last_query_errors[-30:]

    def get_recent_query_errors(self, limit: int = 5) -> list[dict[str, Any]]:
        return list(self._last_query_errors[-max(1, int(limit)) :])

    def _memo_get(self, key: str, ttl_seconds: int) -> Any | None:
        entry = self._memo_cache.get(str(key))
        if not entry:
            return None
        observed_at, payload = entry
        if (datetime.now(timezone.utc) - observed_at) > timedelta(seconds=max(1, int(ttl_seconds))):
            self._memo_cache.pop(str(key), None)
            return None
        if isinstance(payload, pd.DataFrame):
            return payload.copy()
        return deepcopy(payload)

    def _memo_set(self, key: str, value: Any, max_items: int = 256) -> None:
        payload = value.copy() if isinstance(value, pd.DataFrame) else deepcopy(value)
        self._memo_cache[str(key)] = (datetime.now(timezone.utc), payload)
        if len(self._memo_cache) > max(32, int(max_items)):
            oldest_key = min(self._memo_cache.keys(), key=lambda k: self._memo_cache[k][0])
            self._memo_cache.pop(oldest_key, None)

    def _get_olist_state_centroids(self, cache_ttl_minutes: int = 720) -> pd.DataFrame:
        now = datetime.now(timezone.utc)
        if (
            self._geo_state_centroids_cache is not None
            and self._geo_state_centroids_cached_at is not None
            and (now - self._geo_state_centroids_cached_at) <= timedelta(minutes=max(1, int(cache_ttl_minutes)))
        ):
            return self._geo_state_centroids_cache.copy()

        query = f"""
        SELECT
          geolocation_state AS state_code,
          AVG(geolocation_lat) AS lat,
          AVG(geolocation_lng) AS lon
        FROM {self._table_ref('olist_geolocation')}
        WHERE geolocation_state IS NOT NULL
        GROUP BY geolocation_state
        """
        df = self._query(query, query_name="get_olist_state_centroids")
        if df.empty:
            self._geo_state_centroids_cache = pd.DataFrame()
            self._geo_state_centroids_cached_at = now
            return pd.DataFrame()

        work = df.copy()
        work["state_code"] = work["state_code"].astype(str).str.strip().str.upper()
        work = work.dropna(subset=["lat", "lon"]).drop_duplicates(subset=["state_code"], keep="first")
        self._geo_state_centroids_cache = work
        self._geo_state_centroids_cached_at = now
        return work.copy()

    def _query(
        self,
        query: str,
        params: list[bigquery.ScalarQueryParameter] | None = None,
        query_name: str = "unknown_query",
    ) -> pd.DataFrame:
        try:
            job_config = None
            if params:
                job_config = bigquery.QueryJobConfig(query_parameters=params)
            return self.client.query(query, job_config=job_config).to_dataframe()
        except Exception as exc:
            print(f"BigQuery query failed ({query_name}): {exc}")
            self._record_query_error(query_name=query_name, exc=exc)
            return pd.DataFrame()

    def get_high_risk_customers(self, threshold: float = 0.7, limit: int = 100) -> pd.DataFrame:
        table = self.tables.get("churn_predictions", "churn_predictions")
        calibration_table = self.tables.get("churn_calibration", "churn_calibration_report")
        query = f"""
        WITH scored AS (
          SELECT
            user_id,
            predicted_label,
            risk_score,
            days_since_last_order,
            order_count_90d,
            gross_revenue_180d,
            sessions_90d,
            scored_at,
            NTILE(10) OVER (ORDER BY risk_score DESC) AS bucket_id
          FROM {self._table_ref(table)}
        ),
        calibration_latest AS (
          SELECT
            bucket_id,
            actual_positive_rate
          FROM {self._table_ref(calibration_table)}
          QUALIFY ROW_NUMBER() OVER (
            PARTITION BY bucket_id
            ORDER BY evaluated_at DESC
          ) = 1
        )
        SELECT
          s.user_id,
          s.predicted_label,
          s.risk_score,
          c.actual_positive_rate AS calibrated_risk_score,
          s.days_since_last_order,
          s.order_count_90d,
          s.gross_revenue_180d,
          s.sessions_90d,
          s.scored_at
        FROM scored s
        LEFT JOIN calibration_latest c
          ON c.bucket_id = s.bucket_id
        WHERE s.risk_score >= @threshold
        ORDER BY s.risk_score DESC
        LIMIT @limit
        """
        df = self._query(
            query,
            params=[
                bigquery.ScalarQueryParameter("threshold", "FLOAT64", threshold),
                bigquery.ScalarQueryParameter("limit", "INT64", int(limit)),
            ],
        )
        if df.empty:
            return df
        df = df.copy()
        df["risk_band"] = df["risk_score"].apply(lambda s: get_churn_decision(self.config, float(s)).label)
        df["recommended_action"] = df["risk_score"].apply(
            lambda s: get_churn_decision(self.config, float(s)).action
        )
        return df

    def get_delay_risk_orders(
        self,
        threshold_days: float = 3.0,
        limit: int = 100,
        table_name: str | None = None,
    ) -> pd.DataFrame:
        preferred_table = table_name or self._resolve_delay_prediction_table(min_delay_threshold=threshold_days)
        fallback_table = self.tables.get("delay_predictions", "delay_predictions")

        def _fetch(table_name: str) -> pd.DataFrame:
            query = f"""
        SELECT
          order_id,
          predicted_delay_days,
          customer_state,
          seller_state,
          promised_delivery_days,
          item_count,
          total_payment_value,
          scored_at
        FROM {self._table_ref(table_name)}
        WHERE predicted_delay_days >= @threshold
        ORDER BY predicted_delay_days DESC
        LIMIT @limit
        """
            return self._query(
                query,
                params=[
                    bigquery.ScalarQueryParameter("threshold", "FLOAT64", threshold_days),
                    bigquery.ScalarQueryParameter("limit", "INT64", int(limit)),
                ],
                query_name=f"get_delay_risk_orders::{table_name}",
            )

        df = _fetch(preferred_table)
        model_source = preferred_table
        if df.empty and fallback_table != preferred_table:
            df = _fetch(fallback_table)
            model_source = fallback_table
        if df.empty:
            return df
        df = df.copy()
        df["model_source"] = model_source
        df["risk_band"] = df["predicted_delay_days"].apply(
            lambda d: get_delay_decision(self.config, float(d)).label
        )
        df["recommended_action"] = df["predicted_delay_days"].apply(
            lambda d: get_delay_decision(self.config, float(d)).action
        )
        return df

    def get_ops_dashboard_metrics(self, churn_threshold: float = 0.65, delay_threshold: float = 3.0) -> dict[str, Any]:
        cache_key = f"ops_metrics::{float(churn_threshold):.3f}::{float(delay_threshold):.2f}"
        cached = self._memo_get(cache_key, ttl_seconds=90)
        if isinstance(cached, dict):
            return cached

        churn_table = self.tables.get("churn_predictions", "churn_predictions")
        delay_table = self._resolve_delay_prediction_table(min_delay_threshold=delay_threshold)

        churn_query = f"""
        SELECT
          COUNT(*) AS total_scored_users,
          COUNTIF(risk_score >= @threshold) AS high_risk_users,
          ROUND(AVG(risk_score), 4) AS avg_risk_score,
          ROUND(APPROX_QUANTILES(risk_score, 100)[OFFSET(95)], 4) AS p95_risk_score
        FROM {self._table_ref(churn_table)}
        """
        delay_query = f"""
        SELECT
          COUNT(*) AS total_scored_orders,
          COUNTIF(GREATEST(predicted_delay_days, 0.0) >= @threshold) AS delay_risk_orders,
          COUNTIF(predicted_delay_days > 0) AS positive_delay_orders,
          SAFE_DIVIDE(COUNTIF(predicted_delay_days > 0), COUNT(*)) AS positive_delay_ratio,
          ROUND(AVG(GREATEST(predicted_delay_days, 0.0)), 4) AS avg_predicted_delay_days,
          ROUND(APPROX_QUANTILES(GREATEST(predicted_delay_days, 0.0), 100)[OFFSET(95)], 4) AS p95_predicted_delay_days,
          ROUND(AVG(predicted_delay_days), 4) AS avg_predicted_delay_days_raw,
          ROUND(APPROX_QUANTILES(predicted_delay_days, 100)[OFFSET(95)], 4) AS p95_predicted_delay_days_raw
        FROM {self._table_ref(delay_table)}
        """
        churn_df = self._query(
            churn_query,
            params=[bigquery.ScalarQueryParameter("threshold", "FLOAT64", float(churn_threshold))],
            query_name="get_ops_dashboard_metrics::churn",
        )
        delay_df = self._query(
            delay_query,
            params=[bigquery.ScalarQueryParameter("threshold", "FLOAT64", float(delay_threshold))],
            query_name=f"get_ops_dashboard_metrics::delay::{delay_table}",
        )

        metrics: dict[str, Any] = {
            "total_scored_users": 0,
            "high_risk_users": 0,
            "avg_risk_score": 0.0,
            "p95_risk_score": 0.0,
            "total_scored_orders": 0,
            "delay_risk_orders": 0,
            "positive_delay_orders": 0,
            "positive_delay_ratio": 0.0,
            "avg_predicted_delay_days": 0.0,
            "p95_predicted_delay_days": 0.0,
            "avg_predicted_delay_days_raw": 0.0,
            "p95_predicted_delay_days_raw": 0.0,
            "delay_model_source": delay_table,
            "delay_model_source_label": self._delay_model_label(delay_table),
            "delay_model_last_update_utc": None,
            "delay_model_version": "-",
        }
        if not churn_df.empty:
            row = churn_df.iloc[0]
            metrics["total_scored_users"] = int(row.get("total_scored_users") or 0)
            metrics["high_risk_users"] = int(row.get("high_risk_users") or 0)
            metrics["avg_risk_score"] = float(row.get("avg_risk_score") or 0.0)
            metrics["p95_risk_score"] = float(row.get("p95_risk_score") or 0.0)
        if not delay_df.empty:
            row = delay_df.iloc[0]
            metrics["total_scored_orders"] = int(row.get("total_scored_orders") or 0)
            metrics["delay_risk_orders"] = int(row.get("delay_risk_orders") or 0)
            metrics["positive_delay_orders"] = int(row.get("positive_delay_orders") or 0)
            metrics["positive_delay_ratio"] = float(row.get("positive_delay_ratio") or 0.0)
            metrics["avg_predicted_delay_days"] = float(row.get("avg_predicted_delay_days") or 0.0)
            metrics["p95_predicted_delay_days"] = float(row.get("p95_predicted_delay_days") or 0.0)
            metrics["avg_predicted_delay_days_raw"] = float(row.get("avg_predicted_delay_days_raw") or 0.0)
            metrics["p95_predicted_delay_days_raw"] = float(row.get("p95_predicted_delay_days_raw") or 0.0)

        model_stats = self._table_update_stats(
            table_name=delay_table,
            timestamp_candidates=["scored_at", "updated_at", "validation_ts", "created_at"],
        )
        metrics["delay_model_last_update_utc"] = model_stats.get("last_update")
        ts = pd.to_datetime(metrics["delay_model_last_update_utc"], utc=True, errors="coerce")
        if pd.notna(ts):
            metrics["delay_model_version"] = f"v{ts.strftime('%Y%m%d%H%M')}"
        self._memo_set(cache_key, metrics)
        return metrics

    def get_churn_risk_distribution(self) -> pd.DataFrame:
        table = self.tables.get("churn_predictions", "churn_predictions")
        query = f"""
        SELECT
          CASE
            WHEN risk_score >= 0.75 THEN 'Kritik'
            WHEN risk_score >= 0.65 THEN 'Yuksek'
            WHEN risk_score >= 0.55 THEN 'Orta'
            ELSE 'Dusuk'
          END AS risk_band,
          COUNT(*) AS user_count,
          ROUND(AVG(risk_score), 4) AS avg_risk_score
        FROM {self._table_ref(table)}
        GROUP BY risk_band
        ORDER BY
          CASE risk_band
            WHEN 'Kritik' THEN 1
            WHEN 'Yuksek' THEN 2
            WHEN 'Orta' THEN 3
            ELSE 4
          END
        """
        return self._query(query)

    def get_delay_distribution(self, limit: int = 5000, table_name: str | None = None) -> pd.DataFrame:
        table = table_name or self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        query = f"""
        SELECT
          GREATEST(predicted_delay_days, 0.0) AS predicted_delay_days,
          predicted_delay_days AS predicted_delay_days_raw,
          customer_state,
          seller_state,
          scored_at
        FROM {self._table_ref(table)}
        WHERE predicted_delay_days IS NOT NULL
        ORDER BY scored_at DESC
        LIMIT @limit
        """
        df = self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
            query_name=f"get_delay_distribution::{table}",
        )
        if not df.empty:
            df = df.copy()
            df["model_source"] = table
        return df

    def get_delay_state_routes(
        self,
        limit: int = 20,
        min_orders: int = 20,
        table_name: str | None = None,
    ) -> pd.DataFrame:
        table = table_name or self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        query = f"""
        SELECT
          customer_state,
          seller_state,
          COUNT(*) AS order_count,
          ROUND(AVG(GREATEST(predicted_delay_days, 0.0)), 3) AS avg_predicted_delay_days
        FROM {self._table_ref(table)}
        GROUP BY customer_state, seller_state
        HAVING order_count >= @min_orders
        ORDER BY avg_predicted_delay_days DESC, order_count DESC
        LIMIT @limit
        """
        df = self._query(
            query,
            params=[
                bigquery.ScalarQueryParameter("min_orders", "INT64", int(min_orders)),
                bigquery.ScalarQueryParameter("limit", "INT64", int(limit)),
            ],
            query_name=f"get_delay_state_routes::{table}",
        )
        if not df.empty:
            df = df.copy()
            df["model_source"] = table
        return df

    def get_delay_state_map(
        self,
        min_orders: int = 20,
        limit: int = 27,
        table_name: str | None = None,
        focus_states: list[str] | None = None,
    ) -> pd.DataFrame:
        table = table_name or self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        focus_states = [
            str(state).strip().upper()
            for state in (focus_states or [])
            if str(state or "").strip()
        ]
        fetch_limit = max(int(limit) * 3, int(limit) + len(focus_states))
        query = f"""
        WITH delay_by_state AS (
          SELECT
            customer_state AS state_code,
            COUNT(*) AS order_count,
            ROUND(AVG(GREATEST(predicted_delay_days, 0.0)), 3) AS avg_predicted_delay_days
          FROM {self._table_ref(table)}
          WHERE customer_state IS NOT NULL
          GROUP BY state_code
          HAVING order_count >= @min_orders
             OR state_code IN UNNEST(@focus_states)
        )
        SELECT
          state_code,
          order_count,
          avg_predicted_delay_days
        FROM delay_by_state
        ORDER BY order_count DESC, avg_predicted_delay_days DESC
        LIMIT @fetch_limit
        """
        delay_df = self._query(
            query,
            params=[
                bigquery.ScalarQueryParameter("min_orders", "INT64", int(min_orders)),
                bigquery.ScalarQueryParameter("fetch_limit", "INT64", int(fetch_limit)),
                bigquery.ArrayQueryParameter("focus_states", "STRING", focus_states),
            ],
            query_name=f"get_delay_state_map::{table}",
        )
        if delay_df.empty:
            return delay_df

        geo_df = self._get_olist_state_centroids()
        if geo_df.empty:
            return pd.DataFrame()

        merged = delay_df.merge(geo_df, on="state_code", how="inner")
        if merged.empty:
            return merged

        merged = merged.sort_values(
            by=["order_count", "avg_predicted_delay_days"],
            ascending=[False, False],
        ).head(int(limit))
        merged["model_source"] = table
        return merged.reset_index(drop=True)

    def get_delay_route_heatmap(
        self,
        min_orders: int = 20,
        limit: int = 120,
        table_name: str | None = None,
    ) -> pd.DataFrame:
        table = table_name or self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        query = f"""
        SELECT
          seller_state,
          customer_state,
          COUNT(*) AS order_count,
          ROUND(AVG(GREATEST(predicted_delay_days, 0.0)), 3) AS avg_predicted_delay_days
        FROM {self._table_ref(table)}
        WHERE seller_state IS NOT NULL
          AND customer_state IS NOT NULL
        GROUP BY seller_state, customer_state
        HAVING order_count >= @min_orders
        ORDER BY avg_predicted_delay_days DESC, order_count DESC
        LIMIT @limit
        """
        df = self._query(
            query,
            params=[
                bigquery.ScalarQueryParameter("min_orders", "INT64", int(min_orders)),
                bigquery.ScalarQueryParameter("limit", "INT64", int(limit)),
            ],
            query_name=f"get_delay_route_heatmap::{table}",
        )
        if not df.empty:
            df = df.copy()
            df["model_source"] = table
        return df

    def get_churn_value_segments(self, limit: int = 20) -> pd.DataFrame:
        query = f"""
        SELECT
          t.traffic_source,
          COUNT(*) AS user_count,
          ROUND(AVG(p.risk_score), 4) AS avg_risk_score,
          ROUND(AVG(t.days_since_last_order), 2) AS avg_days_since_last_order,
          ROUND(SUM(t.gross_revenue_180d), 2) AS gross_revenue_180d
        FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))} p
        JOIN {self._table_ref('vw_churn_training')} t
          ON t.user_id = p.user_id
        GROUP BY t.traffic_source
        ORDER BY gross_revenue_180d DESC
        LIMIT @limit
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
        )

    def get_churn_policy_snapshot(self) -> pd.DataFrame:
        query = f"""
        SELECT
          risk_score,
          days_since_last_order,
          gross_revenue_180d
        FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))}
        """
        df = self._query(query)
        if df.empty:
            return df
        df = df.copy()
        df["risk_band"] = df["risk_score"].apply(lambda s: get_churn_decision(self.config, float(s)).label)
        return (
            df.groupby("risk_band", as_index=False)
            .agg(
                customer_count=("risk_score", "count"),
                avg_days_since_last_order=("days_since_last_order", "mean"),
                avg_revenue_180d=("gross_revenue_180d", "mean"),
            )
            .assign(
                avg_days_since_last_order=lambda d: d["avg_days_since_last_order"].round(2),
                avg_revenue_180d=lambda d: d["avg_revenue_180d"].round(2),
            )
            .sort_values("customer_count", ascending=False)
        )

    def get_delay_model_comparison(self) -> pd.DataFrame:
        table = self.tables.get("model_eval_compare", "delay_model_eval_compare")
        query = f"""
        SELECT *
        FROM {self._table_ref(table)}
        ORDER BY rmse ASC
        """
        return self._query(query)

    def get_churn_calibration(self) -> pd.DataFrame:
        table = self.tables.get("churn_calibration", "churn_calibration_report")
        query = f"""
        SELECT *
        FROM {self._table_ref(table)}
        ORDER BY bucket_id
        """
        return self._query(query, query_name="get_churn_calibration")

    def get_churn_quality_metrics(self) -> dict[str, float]:
        cache_key = "quality::churn_metrics"
        cached = self._memo_get(cache_key, ttl_seconds=900)
        if isinstance(cached, dict):
            return cached

        churn_model_name = self.models.get("churn_model") or "churn_model"
        model_ref = f"`{self.project_id}.{self.dataset_id}.{churn_model_name}`"
        eval_query = f"""
        SELECT
          CAST(IFNULL(roc_auc, 0.0) AS FLOAT64) AS roc_auc,
          CAST(IFNULL(log_loss, 0.0) AS FLOAT64) AS log_loss
        FROM ML.EVALUATE(MODEL {model_ref})
        """
        eval_df = self._query(eval_query, query_name="get_churn_quality_metrics::ml_evaluate")
        roc_auc = float(eval_df.iloc[0]["roc_auc"]) if not eval_df.empty else 0.0
        log_loss = float(eval_df.iloc[0]["log_loss"]) if not eval_df.empty else 0.0

        brier_ece_query = f"""
        WITH scored AS (
          SELECT
            p.user_id,
            CAST(p.risk_score AS FLOAT64) AS risk_score,
            CAST(t.churn_label AS FLOAT64) AS churn_label,
            NTILE(10) OVER (ORDER BY p.risk_score) AS bucket_id
          FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))} p
          JOIN {self._table_ref('vw_churn_training')} t
            ON t.user_id = p.user_id
        ),
        agg AS (
          SELECT
            bucket_id,
            AVG(risk_score) AS avg_pred,
            AVG(churn_label) AS avg_actual,
            COUNT(*) AS n
          FROM scored
          GROUP BY bucket_id
        ),
        totals AS (
          SELECT SUM(n) AS total_n FROM agg
        )
        SELECT
          (SELECT AVG(POW(risk_score - churn_label, 2)) FROM scored) AS brier_score,
          (SELECT SUM(ABS(avg_pred - avg_actual) * n) / NULLIF((SELECT total_n FROM totals), 0) FROM agg) AS ece
        """
        stat_df = self._query(brier_ece_query, query_name="get_churn_quality_metrics::brier_ece")
        brier_score = float(stat_df.iloc[0]["brier_score"]) if not stat_df.empty else 0.0
        ece = float(stat_df.iloc[0]["ece"]) if not stat_df.empty else 0.0

        pr_auc_query = f"""
        WITH scored AS (
          SELECT
            CAST(p.risk_score AS FLOAT64) AS risk_score,
            CAST(t.churn_label AS INT64) AS churn_label
          FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))} p
          JOIN {self._table_ref('vw_churn_training')} t
            ON t.user_id = p.user_id
        ),
        thresholds AS (
          SELECT CAST(step AS FLOAT64) / 100.0 AS threshold
          FROM UNNEST(GENERATE_ARRAY(0, 100, 2)) AS step
        ),
        pr AS (
          SELECT
            threshold,
            SAFE_DIVIDE(
              SUM(IF(risk_score >= threshold AND churn_label = 1, 1, 0)),
              NULLIF(SUM(IF(risk_score >= threshold, 1, 0)), 0)
            ) AS precision,
            SAFE_DIVIDE(
              SUM(IF(risk_score >= threshold AND churn_label = 1, 1, 0)),
              NULLIF(SUM(IF(churn_label = 1, 1, 0)), 0)
            ) AS recall
          FROM scored
          CROSS JOIN thresholds
          GROUP BY threshold
        ),
        curve AS (
          SELECT
            threshold,
            COALESCE(precision, 0.0) AS precision,
            COALESCE(recall, 0.0) AS recall,
            LEAD(COALESCE(recall, 0.0)) OVER (ORDER BY threshold DESC) AS next_recall,
            LEAD(COALESCE(precision, 0.0)) OVER (ORDER BY threshold DESC) AS next_precision
          FROM pr
        )
        SELECT
          SUM(
            ABS(COALESCE(next_recall, recall) - recall)
            * (precision + COALESCE(next_precision, precision)) / 2.0
          ) AS pr_auc,
          MAX(
            SAFE_DIVIDE(
              2 * precision * recall,
              NULLIF(precision + recall, 0.0)
            )
          ) AS max_f1
        FROM curve
        """
        pr_df = self._query(pr_auc_query, query_name="get_churn_quality_metrics::pr_auc")
        pr_auc = float(pr_df.iloc[0]["pr_auc"]) if not pr_df.empty else 0.0
        max_f1 = float(pr_df.iloc[0]["max_f1"]) if not pr_df.empty else 0.0

        metrics = {
            "roc_auc": round(roc_auc, 4),
            "log_loss": round(log_loss, 4),
            "brier_score": round(brier_score, 4),
            "ece": round(ece, 4),
            "pr_auc": round(pr_auc, 4),
            "max_f1": round(max_f1, 4),
        }
        self._memo_set(cache_key, metrics)
        return metrics

    def get_precision_at_k(self) -> pd.DataFrame:
        table = self.tables.get("churn_precision_at_k", "churn_precision_at_k")
        query = f"""
        SELECT *
        FROM {self._table_ref(table)}
        ORDER BY k_percent
        """
        return self._query(query)

    def get_simulation_validation(self) -> pd.DataFrame:
        table = self.tables.get("delay_sim_validation", "delay_simulation_validation")
        query = f"""
        SELECT *
        FROM {self._table_ref(table)}
        ORDER BY validation_ts DESC
        LIMIT 20
        """
        return self._query(query)

    def get_rag_eval_summary(self) -> pd.DataFrame:
        table = self.tables.get("rag_eval_summary", "rag_eval_summary")
        query = f"""
        SELECT *
        FROM {self._table_ref(table)}
        ORDER BY evaluated_at DESC
        LIMIT 20
        """
        return self._query(query)

    def get_business_top_categories(self, limit: int = 10) -> pd.DataFrame:
        query = f"""
        SELECT
          COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
          COUNT(*) AS sold_items,
          ROUND(SUM(oi.price), 2) AS gross_revenue,
          ROUND(AVG(oi.price), 2) AS avg_price,
          ROUND(AVG(oi.freight_value), 2) AS avg_freight
        FROM {self._table_ref('olist_order_items')} oi
        JOIN {self._table_ref('olist_products')} p
          ON p.product_id = oi.product_id
        LEFT JOIN {self._table_ref('product_category_name_translation')} t
          ON t.product_category_name = p.product_category_name
        GROUP BY category
        ORDER BY gross_revenue DESC, sold_items DESC
        LIMIT @limit
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
        )

    def get_thelook_fashion_categories(self, limit: int = 40) -> pd.DataFrame:
        query = f"""
        SELECT
          p.department,
          p.category,
          COUNT(*) AS sold_items,
          ROUND(SUM(oi.sale_price), 2) AS gross_revenue,
          ROUND(AVG(oi.sale_price), 2) AS avg_sale_price,
          ROUND(AVG(p.retail_price), 2) AS avg_retail_price,
          ROUND(SAFE_DIVIDE(SUM(CAST(oi.is_returned AS INT64)), COUNT(*)), 4) AS return_rate
        FROM {self._table_ref('thelook_order_items_clean')} oi
        JOIN {self._table_ref('thelook_products_clean')} p
          ON p.product_id = oi.product_id
        GROUP BY p.department, p.category
        HAVING sold_items >= 10
        ORDER BY gross_revenue DESC, sold_items DESC
        LIMIT @limit
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
            query_name="get_thelook_fashion_categories",
        )

    def get_thelook_top_products(self, limit: int = 60) -> pd.DataFrame:
        query = f"""
        SELECT
          p.product_name,
          p.brand,
          p.department,
          p.category,
          COUNT(*) AS sold_items,
          ROUND(SUM(oi.sale_price), 2) AS gross_revenue,
          ROUND(AVG(oi.sale_price), 2) AS avg_sale_price,
          ROUND(AVG(oi.ship_to_delivery_days), 2) AS avg_ship_to_delivery_days,
          ROUND(SAFE_DIVIDE(SUM(CAST(oi.is_returned AS INT64)), COUNT(*)), 4) AS return_rate
        FROM {self._table_ref('thelook_order_items_clean')} oi
        JOIN {self._table_ref('thelook_products_clean')} p
          ON p.product_id = oi.product_id
        GROUP BY p.product_name, p.brand, p.department, p.category
        HAVING sold_items >= 5
        ORDER BY sold_items DESC, gross_revenue DESC
        LIMIT @limit
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
            query_name="get_thelook_top_products",
        )

    def get_business_delay_hotspots(self, limit: int = 10) -> pd.DataFrame:
        preferred_table = self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        fallback_table = self.tables.get("delay_predictions", "delay_predictions")

        def _fetch(table_name: str) -> pd.DataFrame:
            query = f"""
        SELECT
          customer_state,
          seller_state,
          COUNT(*) AS order_count,
          ROUND(AVG(GREATEST(predicted_delay_days, 0.0)), 3) AS avg_predicted_delay_days,
          ROUND(APPROX_QUANTILES(GREATEST(predicted_delay_days, 0.0), 100)[OFFSET(95)], 3) AS p95_predicted_delay_days
        FROM {self._table_ref(table_name)}
        WHERE predicted_delay_days > 0
        GROUP BY customer_state, seller_state
        HAVING order_count >= 20
        ORDER BY p95_predicted_delay_days DESC, avg_predicted_delay_days DESC
        LIMIT @limit
        """
            return self._query(
                query,
                params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
            )

        df = _fetch(preferred_table)
        model_source = preferred_table
        if (df.empty or len(df) < min(3, limit)) and fallback_table != preferred_table:
            fallback_df = _fetch(fallback_table)
            if not fallback_df.empty:
                df = fallback_df
                model_source = fallback_table

        if not df.empty:
            df = df.copy()
            df["model_source"] = model_source
        return df

    def get_business_churn_segments(self, limit: int = 10) -> pd.DataFrame:
        query = f"""
        SELECT
          t.traffic_source,
          COUNT(*) AS user_count,
          ROUND(AVG(p.risk_score), 4) AS avg_risk_score,
          ROUND(SUM(t.gross_revenue_180d), 2) AS gross_revenue_180d
        FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))} p
        JOIN {self._table_ref('vw_churn_training')} t
          ON t.user_id = p.user_id
        GROUP BY t.traffic_source
        ORDER BY avg_risk_score DESC, user_count DESC
        LIMIT @limit
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("limit", "INT64", int(limit))],
        )

    def _query_order_context_from_table(
        self,
        table_name: str,
        order_id: str | None,
        user_id: str | None,
        limit: int,
    ) -> pd.DataFrame:
        columns = self._table_columns(table_name)
        if not columns:
            return pd.DataFrame()

        order_col = self._first_existing_column(columns, ["order_id", "id"])
        user_col = self._first_existing_column(columns, ["user_id", "customer_unique_id", "customer_id"])
        status_col = self._first_existing_column(columns, ["status", "order_status"])
        created_col = self._first_existing_column(
            columns,
            ["created_at", "order_purchase_timestamp", "order_created_at"],
        )
        shipped_col = self._first_existing_column(
            columns,
            ["shipped_at", "order_delivered_carrier_date", "shipped_date"],
        )
        delivered_col = self._first_existing_column(
            columns,
            ["delivered_at", "order_delivered_customer_date", "delivered_date"],
        )
        eta_col = self._first_existing_column(
            columns,
            ["estimated_delivery_at", "order_estimated_delivery_date", "estimated_delivery_date"],
        )
        delay_col = self._first_existing_column(
            columns,
            ["simulated_delay_days", "predicted_delay_days", "delay_days"],
        )

        if order_id and not order_col:
            return pd.DataFrame()
        if user_id and not user_col and not order_id:
            return pd.DataFrame()

        where_parts: list[str] = []
        params: list[bigquery.ScalarQueryParameter] = [
            bigquery.ScalarQueryParameter("limit", "INT64", int(limit)),
        ]
        if order_id and order_col:
            where_parts.append(f"CAST(`{order_col}` AS STRING) = @order_id")
            params.append(bigquery.ScalarQueryParameter("order_id", "STRING", str(order_id)))
        if user_id and user_col:
            where_parts.append(f"CAST(`{user_col}` AS STRING) = @user_id")
            params.append(bigquery.ScalarQueryParameter("user_id", "STRING", str(user_id)))
        if not where_parts:
            return pd.DataFrame()

        select_order = f"CAST(`{order_col}` AS STRING)" if order_col else "NULL"
        select_user = f"CAST(`{user_col}` AS STRING)" if user_col else "NULL"
        select_status = f"CAST(`{status_col}` AS STRING)" if status_col else "NULL"
        select_created = f"SAFE_CAST(`{created_col}` AS TIMESTAMP)" if created_col else "NULL"
        select_shipped = f"SAFE_CAST(`{shipped_col}` AS TIMESTAMP)" if shipped_col else "NULL"
        select_delivered = f"SAFE_CAST(`{delivered_col}` AS TIMESTAMP)" if delivered_col else "NULL"
        select_eta = f"SAFE_CAST(`{eta_col}` AS TIMESTAMP)" if eta_col else "NULL"
        select_delay = f"SAFE_CAST(`{delay_col}` AS FLOAT64)" if delay_col else "NULL"

        query = f"""
        SELECT
          '{table_name}' AS source_table,
          {select_order} AS order_id,
          {select_user} AS user_id,
          {select_status} AS order_status,
          {select_created} AS created_at,
          {select_shipped} AS shipped_at,
          {select_delivered} AS delivered_at,
          {select_eta} AS estimated_delivery_at,
          {select_delay} AS predicted_or_simulated_delay_days
        FROM {self._table_ref(table_name)}
        WHERE {" OR ".join(where_parts)}
        ORDER BY created_at DESC
        LIMIT @limit
        """
        return self._query(query, params=params)

    def get_order_tracking_context(
        self,
        order_id: str | None = None,
        user_id: str | None = None,
        limit: int = 5,
    ) -> pd.DataFrame:
        order_id = (order_id or "").strip() or None
        user_id = (user_id or "").strip() or None
        if not order_id and not user_id:
            return pd.DataFrame()

        tables = [
            "thelook_orders_simulated_delay",
            "thelook_orders_clean",
            "olist_orders",
        ]
        frames: list[pd.DataFrame] = []
        for table_name in tables:
            df = self._query_order_context_from_table(
                table_name=table_name,
                order_id=order_id,
                user_id=user_id,
                limit=limit,
            )
            if not df.empty:
                frames.append(df)

        if not frames:
            return pd.DataFrame()

        merged = pd.concat(frames, ignore_index=True)
        if "created_at" in merged.columns:
            merged = merged.sort_values("created_at", ascending=False, na_position="last")
        merged = merged.drop_duplicates(subset=["source_table", "order_id", "user_id"], keep="first")
        return merged.head(limit).reset_index(drop=True)

    def _table_update_stats(
        self,
        table_name: str,
        timestamp_candidates: list[str] | None = None,
    ) -> dict[str, Any]:
        ts_candidates = timestamp_candidates or [
            "updated_at",
            "embedded_at",
            "scored_at",
            "evaluated_at",
            "validation_ts",
            "created_at",
            "order_purchase_timestamp",
        ]
        cache_key = f"table_stats::{table_name}::{','.join(ts_candidates)}"
        cached = self._memo_get(cache_key, ttl_seconds=180)
        if isinstance(cached, dict):
            return cached

        cols = self._table_columns(table_name)
        ts_col = self._first_existing_column(cols, ts_candidates)
        if ts_col:
            query = f"""
            SELECT
              COUNT(*) AS row_count,
              MAX(SAFE_CAST(`{ts_col}` AS TIMESTAMP)) AS last_update
            FROM {self._table_ref(table_name)}
            """
            df = self._query(query)
            if df.empty:
                result = {"row_count": 0, "last_update": None, "timestamp_col": ts_col}
                self._memo_set(cache_key, result)
                return result
            result = {
                "row_count": int(df.iloc[0].get("row_count") or 0),
                "last_update": df.iloc[0].get("last_update"),
                "timestamp_col": ts_col,
            }
            self._memo_set(cache_key, result)
            return result

        df = self._query(f"SELECT COUNT(*) AS row_count FROM {self._table_ref(table_name)}")
        row_count = int(df.iloc[0].get("row_count") or 0) if not df.empty else 0
        result = {"row_count": row_count, "last_update": None, "timestamp_col": None}
        self._memo_set(cache_key, result)
        return result

    def get_data_freshness_snapshot(self) -> pd.DataFrame:
        delay_table = self._resolve_delay_prediction_table(min_delay_threshold=3.0)
        cache_key = f"freshness::{delay_table}"
        cached = self._memo_get(cache_key, ttl_seconds=180)
        if isinstance(cached, pd.DataFrame):
            return cached

        specs = [
            ("churn_predictions", "Churn skorları"),
            (delay_table, "Gecikme skorları"),
            (self.tables.get("rag_embeddings", "product_embeddings"), "Embedding verisi"),
            (self.tables.get("rag_eval_summary", "rag_eval_summary"), "RAG kalite özeti"),
            (self.tables.get("delay_sim_validation", "delay_simulation_validation"), "Drift doğrulama"),
        ]

        now_utc = datetime.now(timezone.utc)
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for table_name, source_name in specs:
            if table_name in seen:
                continue
            seen.add(table_name)
            stats = self._table_update_stats(table_name=table_name)
            last_update = stats.get("last_update")
            freshness_minutes: int | None = None
            next_refresh_utc: Any | None = None
            delay_vs_plan_minutes: int | None = None
            expected_refresh_minutes = self._expected_refresh_minutes(source_name=source_name, table_name=table_name)
            status = "bilinmiyor"
            if last_update is not None:
                dt = pd.to_datetime(last_update, utc=True, errors="coerce")
                if pd.notna(dt):
                    freshness_minutes = int((now_utc - dt.to_pydatetime()).total_seconds() // 60)
                    next_refresh_utc = dt + pd.Timedelta(minutes=expected_refresh_minutes)
                    delay_vs_plan_minutes = int(
                        max(0, (now_utc - next_refresh_utc.to_pydatetime()).total_seconds() // 60)
                    )
                    if freshness_minutes <= int(expected_refresh_minutes * 1.25):
                        status = "taze"
                    elif freshness_minutes <= int(expected_refresh_minutes * 2.5):
                        status = "dikkat"
                    else:
                        status = "eski"
            rows.append(
                {
                    "source_name": source_name,
                    "table_name": table_name,
                    "row_count": int(stats.get("row_count") or 0),
                    "timestamp_col": stats.get("timestamp_col"),
                    "last_update_utc": last_update,
                    "freshness_minutes": freshness_minutes,
                    "expected_refresh_minutes": expected_refresh_minutes,
                    "next_refresh_utc": next_refresh_utc,
                    "delay_vs_plan_minutes": delay_vs_plan_minutes,
                    "status": status,
                }
            )

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        order = {"taze": 0, "dikkat": 1, "eski": 2, "bilinmiyor": 3}
        df["status_order"] = df["status"].map(order).fillna(3)
        df = df.sort_values(["status_order", "freshness_minutes"], ascending=[True, True], na_position="last")
        result = df.drop(columns=["status_order"]).reset_index(drop=True)
        self._memo_set(cache_key, result)
        return result

    def get_rag_source_drilldown(self, doc_id: str) -> pd.DataFrame:
        key = (doc_id or "").strip()
        if not key:
            return pd.DataFrame()

        corpus_table = self.tables.get("rag_corpus", "rag_product_corpus")
        q1 = f"""
        SELECT
          doc_id,
          source_dataset,
          source_entity_id,
          title,
          content,
          updated_at
        FROM {self._table_ref(corpus_table)}
        WHERE doc_id = @doc_id
        LIMIT 1
        """
        df = self._query(
            q1,
            params=[bigquery.ScalarQueryParameter("doc_id", "STRING", key)],
        )
        if not df.empty:
            return df

        emb_table = self.tables.get("rag_embeddings", "product_embeddings")
        q2 = f"""
        SELECT
          product_key AS doc_id,
          source_dataset,
          NULL AS source_entity_id,
          title,
          content,
          embedded_at AS updated_at
        FROM {self._table_ref(emb_table)}
        WHERE product_key = @doc_id
        LIMIT 1
        """
        return self._query(
            q2,
            params=[bigquery.ScalarQueryParameter("doc_id", "STRING", key)],
        )

    def get_daily_segment_trend(self, days: int = 14) -> pd.DataFrame:
        query = f"""
        SELECT
          DATE(p.scored_at) AS scored_date,
          t.traffic_source,
          COUNT(*) AS user_count,
          ROUND(AVG(p.risk_score), 4) AS avg_risk_score
        FROM {self._table_ref(self.tables.get('churn_predictions', 'churn_predictions'))} p
        JOIN {self._table_ref('vw_churn_training')} t
          ON t.user_id = p.user_id
        WHERE p.scored_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY)
        GROUP BY scored_date, t.traffic_source
        ORDER BY scored_date DESC, avg_risk_score DESC
        """
        return self._query(
            query,
            params=[bigquery.ScalarQueryParameter("days", "INT64", int(days))],
        )

    def get_daily_ops_report(self, churn_threshold: float = 0.65, delay_threshold: float = 3.0) -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        metrics = self.get_ops_dashboard_metrics(
            churn_threshold=churn_threshold,
            delay_threshold=delay_threshold,
        )
        trend = self.get_daily_segment_trend(days=14)
        drift_df = self.get_simulation_validation()

        segment_change_text = "Segment değişimi hesaplanamadı."
        if not trend.empty and "scored_date" in trend.columns:
            trend = trend.copy()
            trend["scored_date"] = pd.to_datetime(trend["scored_date"], errors="coerce").dt.date
            trend = trend.dropna(subset=["scored_date"])
            unique_dates = sorted(trend["scored_date"].dropna().unique())
            if unique_dates:
                latest_date = unique_dates[-1]
                latest_df = trend[trend["scored_date"] == latest_date].sort_values("avg_risk_score", ascending=False)
                if not latest_df.empty:
                    latest_top = latest_df.iloc[0]
                    segment_change_text = (
                        f"Son gün ({latest_date}) en riskli kanal: {latest_top['traffic_source']} "
                        f"(ortalama risk {float(latest_top['avg_risk_score']):.3f}, kullanıcı {int(latest_top['user_count'])})."
                    )
                    if len(unique_dates) >= 2:
                        prev_date = unique_dates[-2]
                        prev_same = trend[
                            (trend["scored_date"] == prev_date)
                            & (trend["traffic_source"] == latest_top["traffic_source"])
                        ]
                        if not prev_same.empty:
                            delta = float(latest_top["avg_risk_score"]) - float(prev_same.iloc[0]["avg_risk_score"])
                            direction = "arttı" if delta > 0 else "azaldı"
                            segment_change_text += (
                                f" Önceki gün ({prev_date}) aynı kanal riskine göre {abs(delta):.3f} {direction}."
                            )
                        else:
                            segment_change_text += f" Önceki gün ({prev_date}) bu kanal için karşılaştırma verisi yok."
                    else:
                        segment_change_text += " Günlük karşılaştırma için en az 2 farklı gün verisi gerekiyor."

        drift_status = "OK"
        drift_detail = "Drift alarmı yok."
        drift_alert = False
        if not drift_df.empty:
            row = drift_df.iloc[0]
            drift_status = str(row.get("status") or "OK")
            psi = float(row.get("psi") or 0.0)
            ks_stat = float(row.get("ks_stat") or 0.0)
            psi_threshold = float(row.get("psi_threshold") or 0.2)
            ks_threshold = float(row.get("ks_threshold") or 0.15)
            drift_alert = drift_status.upper() == "ALERT" or psi > psi_threshold or ks_stat > ks_threshold
            drift_detail = (
                f"Drift durumu: {drift_status}. PSI={psi:.4f} (eşik {psi_threshold:.2f}), "
                f"KS={ks_stat:.4f} (eşik {ks_threshold:.2f})."
            )

        actions: list[str] = []
        if int(metrics.get("high_risk_users", 0)) > 0:
            churn_decision = get_churn_decision(self.config, float(churn_threshold))
            actions.append(f"Churn aksiyonu: {churn_decision.action}")
        if int(metrics.get("delay_risk_orders", 0)) > 0:
            delay_decision = get_delay_decision(self.config, float(delay_threshold))
            actions.append(f"Gecikme aksiyonu: {delay_decision.action}")
        if drift_alert:
            actions.append("Drift aksiyonu: Simülasyon parametrelerini ve model kalibrasyonunu yeniden çalıştır.")
        if not actions:
            actions.append("Operasyon stabil: mevcut eşiklerle günlük izleme yeterli.")

        summary_text = (
            f"Rapor tarihi (UTC): {now_utc.strftime('%Y-%m-%d %H:%M')}\n"
            f"- Yüksek riskli müşteri: {int(metrics.get('high_risk_users', 0))}\n"
            f"- Gecikme riski sipariş: {int(metrics.get('delay_risk_orders', 0))}\n"
            f"- Ortalama risk skoru: {float(metrics.get('avg_risk_score', 0.0)):.3f}\n"
            f"- P95 gecikme: {float(metrics.get('p95_predicted_delay_days', 0.0)):.2f} gün\n"
            f"- {segment_change_text}\n"
            f"- {drift_detail}\n"
            "Önerilen aksiyonlar:\n"
            + "\n".join([f"  - {a}" for a in actions])
        )

        return {
            "report_ts_utc": now_utc.isoformat(),
            "metrics": metrics,
            "segment_change_text": segment_change_text,
            "drift_status": drift_status,
            "drift_detail": drift_detail,
            "actions": actions,
            "summary_text": summary_text,
        }

    def get_security_warnings(self) -> list[str]:
        warnings: list[str] = []
        sec_cfg = self.config.get("security") or {}
        allow_api_key = bool(sec_cfg.get("allow_api_key", False))
        if not allow_api_key and os.getenv("GEMINI_API_KEY"):
            warnings.append("GEMINI_API_KEY aktif gorunuyor. Policy geregi Service Account kullanilmali.")
        return warnings

    @staticmethod
    def dataframe_row_to_dict(df: pd.DataFrame, row_index: int) -> dict[str, Any]:
        if df.empty or row_index < 0 or row_index >= len(df):
            return {}
        row = df.iloc[row_index]
        return {col: row[col] for col in df.columns}


if __name__ == "__main__":
    bq = BigQueryClient()
    print(f"Connected project: {bq.project_id}, dataset: {bq.dataset_id}")
