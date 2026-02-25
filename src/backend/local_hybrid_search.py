from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.cloud import bigquery
import numpy as np
import vertexai
from vertexai.language_models import TextEmbeddingModel
import yaml

from src.backend.security import throttle_requests

try:
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover - optional dependency at runtime
    CrossEncoder = None


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "gcp_config.yaml"
load_dotenv(ROOT / ".env", override=True)

TOKEN_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+")
SOLD_RE = re.compile(r"(?:sold\s+items|total\s+sold\s+items):\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _read_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class HybridResult:
    product_key: str
    source_dataset: str
    title: str
    content: str
    semantic_score: float
    lexical_score: float
    hybrid_score: float


class LocalHybridVectorSearch:
    """Loads product embeddings from BigQuery into RAM and performs hybrid search."""

    def __init__(self) -> None:
        config = _read_config()
        guardrails = (config.get("guardrails") or {}).get("rag") or {}

        self.project_id = (
            os.getenv("GCP_PROJECT_ID")
            or config.get("project_id")
            or (config.get("project") or {}).get("project_id")
        )
        self.region = (
            os.getenv("GCP_REGION")
            or config.get("region")
            or (config.get("project") or {}).get("region")
            or "europe-west1"
        )
        self.dataset_id = (
            config.get("dataset_id")
            or (config.get("bigquery") or {}).get("dataset_id")
            or "ai_hub_core"
        )
        self.embedding_table = (
            ((config.get("bigquery") or {}).get("tables") or {}).get("rag_embeddings")
            or "product_embeddings"
        )
        model_cfg = config.get("models") or {}
        self.embedding_model_name = model_cfg.get("remote_embedding") or "text-embedding-004"
        self.reranker_model_name = model_cfg.get("reranker_model") or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self.semantic_weight = float(guardrails.get("semantic_weight", 0.8))
        self.lexical_weight = float(guardrails.get("lexical_weight", 0.2))
        self.reranker_enabled = bool(guardrails.get("reranker_enabled", True))
        self.reranker_top_n = int(guardrails.get("reranker_top_n", 8))
        self.reranker_timeout_seconds = float(guardrails.get("reranker_timeout_seconds", 2.5))
        self.rerank_cache_ttl_seconds = int(guardrails.get("rerank_cache_ttl_seconds", 600))
        self.rerank_cache_max_size = int(guardrails.get("rerank_cache_max_size", 256))
        self.min_similarity = float(guardrails.get("min_similarity", 0.2))
        self.max_results_per_title = int(guardrails.get("max_results_per_title", 2))
        self.max_requests_per_minute = int(guardrails.get("max_requests_per_minute", 30))
        self.min_sold_items = float(guardrails.get("min_sold_items", 5))
        self.low_sales_similarity_floor = float(
            guardrails.get("low_sales_similarity_floor", max(self.min_similarity, 0.42))
        )
        self.max_low_sales_results = int(guardrails.get("max_low_sales_results", 1))
        self.query_cache_ttl_seconds = int(guardrails.get("query_cache_ttl_seconds", 300))
        self.query_cache_max_size = int(guardrails.get("query_cache_max_size", 256))
        self.source_mode_default = str(guardrails.get("source_mode_default", "all")).strip().lower()
        self.enforce_source_balance = bool(guardrails.get("enforce_source_balance", True))
        self.source_balance_min_top_k = int(guardrails.get("source_balance_min_top_k", 5))
        self.min_thelook_context = int(guardrails.get("min_thelook_context", 2))

        if not self.project_id:
            raise ValueError("Project id not found for LocalHybridVectorSearch.")

        vertexai.init(project=self.project_id, location=self.region)
        self.embedding_model = TextEmbeddingModel.from_pretrained(self.embedding_model_name)
        self.bq_client = bigquery.Client(project=self.project_id)

        self._metadata: list[dict] = []
        self._token_sets: list[set[str]] = []
        self._matrix: np.ndarray | None = None
        self._norm_matrix: np.ndarray | None = None
        self._reranker: Any | None = None
        self._query_cache: dict[tuple[str, int, str, int], tuple[float, list[HybridResult]]] = {}
        self._rerank_cache: dict[tuple[str, tuple[int, ...]], tuple[float, list[float]]] = {}

        self.refresh()

    def _get_reranker(self) -> Any | None:
        if not self.reranker_enabled or CrossEncoder is None:
            return None
        if self._reranker is None:
            try:
                self._reranker = CrossEncoder(self.reranker_model_name)
            except Exception:
                self._reranker = None
        return self._reranker

    def refresh(self) -> None:
        query = f"""
        SELECT
          product_key,
          source_dataset,
          title,
          content,
          embedding
        FROM `{self.project_id}.{self.dataset_id}.{self.embedding_table}`
        WHERE embedding IS NOT NULL
        """
        rows = list(self.bq_client.query(query).result())
        if not rows:
            raise RuntimeError(
                f"No embedding rows found in {self.project_id}.{self.dataset_id}.{self.embedding_table}."
            )

        vectors: list[np.ndarray] = []
        metadata: list[dict] = []
        token_sets: list[set[str]] = []

        for row in rows:
            embedding = row["embedding"]
            if embedding is None:
                continue
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
            vector = np.clip(vector, -1e6, 1e6)
            if vector.size == 0:
                continue

            vectors.append(vector)
            payload = {
                "product_key": row["product_key"],
                "source_dataset": row["source_dataset"],
                "title": row["title"],
                "content": row["content"],
                "sold_items": self._extract_sold_items(str(row["content"] or "")),
            }
            metadata.append(payload)
            token_sets.append(self._tokenize(f"{payload['title']} {payload['content']}"))

        if not vectors:
            raise RuntimeError("Embeddings loaded but vectors are empty after parsing.")

        self._matrix = np.vstack(vectors).astype(np.float32)
        self._matrix = np.nan_to_num(self._matrix, nan=0.0, posinf=0.0, neginf=0.0)
        self._matrix = np.clip(self._matrix, -1e6, 1e6)
        norms = np.linalg.norm(self._matrix.astype(np.float64), axis=1, keepdims=True).astype(np.float32)
        norms[norms == 0.0] = 1e-12
        self._norm_matrix = self._matrix / norms
        self._norm_matrix = np.nan_to_num(self._norm_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        self._norm_matrix = np.clip(self._norm_matrix, -1.0, 1.0)
        self._metadata = metadata
        self._token_sets = token_sets

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(TOKEN_RE.findall((text or "").lower()))

    @staticmethod
    def _extract_sold_items(content: str) -> float:
        match = SOLD_RE.search(content or "")
        if not match:
            return 0.0
        try:
            return float(match.group(1))
        except Exception:
            return 0.0

    @staticmethod
    def _normalize_source_mode(source_mode: str | None) -> str:
        value = str(source_mode or "all").strip().lower()
        if value not in {"all", "thelook_only", "olist_only"}:
            return "all"
        return value

    def _build_result(
        self,
        idx: int,
        combined: np.ndarray,
        semantic_scores: np.ndarray,
        lexical_scores: np.ndarray,
    ) -> HybridResult | None:
        meta = self._metadata[int(idx)]
        hybrid_score = float(combined[int(idx)])
        if hybrid_score < self.min_similarity:
            return None
        return HybridResult(
            product_key=meta["product_key"],
            source_dataset=meta["source_dataset"],
            title=meta["title"],
            content=meta["content"],
            semantic_score=float(semantic_scores[int(idx)]),
            lexical_score=float(lexical_scores[int(idx)]),
            hybrid_score=hybrid_score,
        )

    def _enforce_thelook_balance(
        self,
        *,
        selected_results: list[HybridResult],
        rank_idx_all: np.ndarray,
        combined: np.ndarray,
        semantic_scores: np.ndarray,
        lexical_scores: np.ndarray,
        required_thelook: int,
        top_k: int,
    ) -> list[HybridResult]:
        if not self.enforce_source_balance:
            return selected_results
        if top_k < self.source_balance_min_top_k:
            return selected_results
        if required_thelook <= 0:
            return selected_results

        current_thelook = sum(1 for r in selected_results if str(r.source_dataset).lower() == "thelook")
        if current_thelook >= required_thelook:
            return selected_results

        missing = required_thelook - current_thelook
        selected_keys = {r.product_key for r in selected_results}
        replacements: list[HybridResult] = []

        for idx in rank_idx_all:
            meta = self._metadata[int(idx)]
            if str(meta.get("source_dataset", "")).lower() != "thelook":
                continue
            if str(meta.get("product_key")) in selected_keys:
                continue
            sold_items = float(meta.get("sold_items") or 0.0)
            candidate_score = float(combined[int(idx)])
            if sold_items < self.min_sold_items and candidate_score < self.low_sales_similarity_floor:
                continue
            if sold_items < self.min_sold_items and len(replacements) >= 1:
                continue
            built = self._build_result(
                idx=int(idx),
                combined=combined,
                semantic_scores=semantic_scores,
                lexical_scores=lexical_scores,
            )
            if built is None:
                continue
            replacements.append(built)
            if len(replacements) >= missing:
                break

        if not replacements:
            return selected_results

        final_results = list(selected_results)
        replaceable_idx = [
            i for i, result in enumerate(final_results) if str(result.source_dataset).lower() != "thelook"
        ]
        replaceable_idx.sort(key=lambda i: float(final_results[i].hybrid_score))

        for repl in replacements:
            if replaceable_idx:
                ridx = replaceable_idx.pop(0)
                final_results[ridx] = repl
            elif len(final_results) < top_k:
                final_results.append(repl)

        final_results = sorted(final_results, key=lambda r: float(r.hybrid_score), reverse=True)[:top_k]
        return final_results

    def _embed_query(self, text: str) -> np.ndarray:
        throttle_requests(self.max_requests_per_minute)
        vector = self.embedding_model.get_embeddings([text])[0].values
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, -1e6, 1e6)
        if arr.size == 0:
            raise RuntimeError("Query embedding is empty.")
        return arr

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        semantic_weight: float | None = None,
        lexical_weight: float | None = None,
        source_mode: str | None = None,
        min_thelook_context: int | None = None,
    ) -> list[HybridResult]:
        if self._matrix is None or self._norm_matrix is None:
            raise RuntimeError("Embedding matrix not initialized.")

        source_mode_norm = self._normalize_source_mode(source_mode or self.source_mode_default)
        required_thelook = int(self.min_thelook_context if min_thelook_context is None else min_thelook_context)
        cache_key = ((query_text or "").strip().lower(), int(top_k), source_mode_norm, int(required_thelook))
        cached = self._query_cache.get(cache_key)
        now = time.time()
        if cached is not None:
            ts, data = cached
            if now - ts <= self.query_cache_ttl_seconds:
                return data

        semantic_weight = self.semantic_weight if semantic_weight is None else semantic_weight
        lexical_weight = self.lexical_weight if lexical_weight is None else lexical_weight
        lower_query = (query_text or "").lower()
        lexical_keywords = ["id", "sipariş", "siparis", "order_id", "kullanıcı", "user_id", "durum", "status"]
        if any(k in lower_query for k in lexical_keywords):
            semantic_weight = min(0.65, semantic_weight)
            lexical_weight = max(0.35, lexical_weight)

        query_vec = self._embed_query(query_text)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0.0:
            query_norm = 1e-12
        query_unit = query_vec / query_norm
        query_unit = np.nan_to_num(query_unit, nan=0.0, posinf=0.0, neginf=0.0)
        query_unit = np.clip(query_unit, -1.0, 1.0)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            semantic_scores = self._norm_matrix.astype(np.float64, copy=False) @ query_unit.astype(np.float64, copy=False)
        semantic_scores = np.asarray(semantic_scores, dtype=np.float32)
        semantic_scores = np.nan_to_num(semantic_scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        query_tokens = self._tokenize(query_text)

        lexical_scores = np.zeros(len(self._metadata), dtype=np.float32)
        if query_tokens:
            for idx, doc_tokens in enumerate(self._token_sets):
                overlap = len(query_tokens & doc_tokens)
                lexical_scores[idx] = overlap / float(len(query_tokens))

        combined = (semantic_weight * semantic_scores) + (lexical_weight * lexical_scores)
        candidate_n = max(top_k, self.reranker_top_n, top_k * 4)
        rank_idx_all = np.argsort(combined)[::-1]
        if source_mode_norm in {"thelook_only", "olist_only"}:
            dataset_name = "thelook" if source_mode_norm == "thelook_only" else "olist"
            rank_idx_all = np.asarray(
                [idx for idx in rank_idx_all if str(self._metadata[int(idx)].get("source_dataset", "")).lower() == dataset_name],
                dtype=np.int64,
            )
        if rank_idx_all.size == 0:
            self._query_cache[cache_key] = (now, [])
            return []
        rank_idx = rank_idx_all[:candidate_n]

        reranker = self._get_reranker()
        if reranker is not None and len(rank_idx) > 1:
            pairs = [
                (query_text, f"{self._metadata[int(idx)]['title']} {self._metadata[int(idx)]['content']}")
                for idx in rank_idx
            ]
            try:
                rerank_key = ((query_text or "").strip().lower(), tuple(int(x) for x in rank_idx.tolist()))
                rerank_scores_arr: np.ndarray
                rerank_cached = self._rerank_cache.get(rerank_key)
                if rerank_cached is not None and (now - rerank_cached[0] <= self.rerank_cache_ttl_seconds):
                    rerank_scores_arr = np.asarray(rerank_cached[1], dtype=np.float32)
                else:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(reranker.predict, pairs)
                        rerank_scores_arr = np.asarray(
                            future.result(timeout=self.reranker_timeout_seconds),
                            dtype=np.float32,
                        )
                    self._rerank_cache[rerank_key] = (now, rerank_scores_arr.tolist())
                    if len(self._rerank_cache) > self.rerank_cache_max_size:
                        oldest_key = min(self._rerank_cache.keys(), key=lambda k: self._rerank_cache[k][0])
                        self._rerank_cache.pop(oldest_key, None)
                rerank_scores = rerank_scores_arr
                rerank_scores = (rerank_scores - rerank_scores.min()) / (
                    max(float(rerank_scores.max() - rerank_scores.min()), 1e-6)
                )
                candidate_scores = combined[rank_idx]
                candidate_scores = (candidate_scores - candidate_scores.min()) / (
                    max(float(candidate_scores.max() - candidate_scores.min()), 1e-6)
                )
                blended = (0.6 * candidate_scores) + (0.4 * rerank_scores)
                reranked_local_idx = np.argsort(blended)[::-1][:top_k]
                rank_idx = rank_idx[reranked_local_idx]
            except FutureTimeoutError:
                rank_idx = rank_idx[:top_k]
            except Exception:
                rank_idx = rank_idx[:top_k]
        else:
            rank_idx = rank_idx[:top_k]

        # Keep retrieval diverse: avoid returning too many near-duplicate titles.
        dedup_idx: list[int] = []
        title_counts: dict[str, int] = {}
        for idx in rank_idx:
            title = str(self._metadata[int(idx)].get("title", "")).strip().lower()
            count = title_counts.get(title, 0)
            if count >= self.max_results_per_title:
                continue
            title_counts[title] = count + 1
            dedup_idx.append(int(idx))
            if len(dedup_idx) >= top_k:
                break

        if len(dedup_idx) < top_k:
            for idx in rank_idx_all:
                title = str(self._metadata[int(idx)].get("title", "")).strip().lower()
                count = title_counts.get(title, 0)
                if count >= self.max_results_per_title:
                    continue
                if int(idx) in dedup_idx:
                    continue
                title_counts[title] = count + 1
                dedup_idx.append(int(idx))
                if len(dedup_idx) >= top_k:
                    break

        if dedup_idx:
            rank_idx = np.asarray(dedup_idx[:top_k], dtype=np.int64)

        preferred_results: list[HybridResult] = []
        low_sales_results: list[HybridResult] = []
        fallback_results: list[HybridResult] = []
        for idx in rank_idx:
            built = self._build_result(
                idx=int(idx),
                combined=combined,
                semantic_scores=semantic_scores,
                lexical_scores=lexical_scores,
            )
            if built is None:
                continue
            meta = self._metadata[int(idx)]
            sold_items = float(meta.get("sold_items") or 0.0)
            if sold_items >= self.min_sold_items:
                preferred_results.append(built)
            elif float(built.hybrid_score) >= self.low_sales_similarity_floor:
                low_sales_results.append(built)
            else:
                fallback_results.append(built)

        if len(preferred_results) >= min(top_k, 2):
            results = preferred_results[:top_k]
        else:
            results = list(preferred_results)
            if len(results) < top_k and low_sales_results:
                need = min(top_k - len(results), max(0, self.max_low_sales_results))
                results.extend(low_sales_results[:need])
            if len(results) < top_k:
                used_keys = {r.product_key for r in results}
                tail = [r for r in (low_sales_results + fallback_results) if r.product_key not in used_keys]
                results.extend(tail[: top_k - len(results)])
            results = results[:top_k]

        if source_mode_norm == "all":
            results = self._enforce_thelook_balance(
                selected_results=results,
                rank_idx_all=rank_idx_all,
                combined=combined,
                semantic_scores=semantic_scores,
                lexical_scores=lexical_scores,
                required_thelook=max(0, required_thelook),
                top_k=int(top_k),
            )

        self._query_cache[cache_key] = (now, results)
        if len(self._query_cache) > self.query_cache_max_size:
            oldest_key = min(self._query_cache.keys(), key=lambda k: self._query_cache[k][0])
            self._query_cache.pop(oldest_key, None)
        return results
