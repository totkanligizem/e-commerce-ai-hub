from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.cloud import bigquery
import vertexai
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel

from src.backend.local_hybrid_search import LocalHybridVectorSearch
from src.backend.security import (
    get_request_telemetry,
    record_request_event,
    throttle_requests,
    validate_auth_mode,
)
from src.backend.settings import load_config, load_prompt_templates, resolve_dataset_id, resolve_project_id, resolve_region


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=True)
TOKEN_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+")
SOURCE_LINE_RE = re.compile(r"^\s*kaynaklar\s*:\s*\[(.*?)\]\s*$", re.IGNORECASE)
PRICE_RE = re.compile(
    r"(?:avg(?:erage)?\s+price|avg(?:erage)?\s+sale\s+price|retail\s+price|ort_fiyat|fiyat)[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
FREIGHT_RE = re.compile(
    r"(?:avg(?:erage)?\s+freight|ort_kargo|kargo)[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
SOLD_RE = re.compile(
    r"(?:sold\s+items|total\s+sold\s+items|satis|satış)[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
WEIGHT_RE = re.compile(
    r"(?:avg\s+weight\(g\)|avg\s+weight|agirlik|ağırlık)[:=]?\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


@dataclass
class RetrievedContext:
    doc_id: str
    title: str
    source_dataset: str
    content: str
    similarity: float


class VertexRAGService:
    """Local hybrid retrieval + Gemini response generation."""

    PRODUCT_GROUP_TERMS: dict[str, tuple[str, ...]] = {
        "sneaker": (
            "sneaker",
            "sneakers",
            "spor ayakkabi",
            "running shoe",
            "running shoes",
            "trainer",
            "trainers",
            "shoe",
            "shoes",
            "ayakkabi",
            "footwear",
        ),
        "footwear": ("ayakkabi", "shoe", "shoes", "footwear", "sandal", "boot", "loafer"),
        "dress": ("elbise", "dress", "gown"),
        "shorts": ("sort", "short", "shorts"),
        "pants": ("pantolon", "pants", "trouser", "trousers"),
        "jacket": ("ceket", "jacket", "coat", "outerwear", "mont"),
        "tshirt": ("tisort", "t-shirt", "tshirt", "shirt", "tee"),
        "hoodie": ("hoodie", "sweatshirt"),
        "skirt": ("etek", "skirt"),
        "bag": ("canta", "bag", "purse", "backpack"),
        "bra": ("bra", "sutyen", "bralette"),
        "underwear": ("underwear", "brief", "boxer", "panty", "ic camasiri"),
        "socks": ("sock", "socks", "corap"),
        "jeans": ("jean", "jeans", "denim"),
    }
    PRODUCT_GROUP_LABELS: dict[str, str] = {
        "sneaker": "sneaker/koşu ayakkabısı",
        "footwear": "ayakkabı",
        "dress": "elbise",
        "shorts": "şort",
        "pants": "pantolon",
        "jacket": "ceket",
        "tshirt": "tişört",
        "hoodie": "hoodie/sweatshirt",
        "skirt": "etek",
        "bag": "çanta",
        "bra": "bra/sütyen",
        "underwear": "iç giyim",
        "socks": "çorap",
        "jeans": "jean/denim",
    }

    def __init__(self) -> None:
        config = load_config()
        prompt_cfg = load_prompt_templates()
        guard_cfg = (config.get("guardrails") or {}).get("rag") or {}

        self.project_id = resolve_project_id(config)
        self.region = resolve_region(config)
        self.dataset_id = resolve_dataset_id(config)

        model_cfg = config.get("models") or {}
        self.chat_model_name = os.getenv("GCP_LLM_MODEL") or model_cfg.get("remote_llm") or "gemini-2.5-flash"
        self.embedding_model_name = model_cfg.get("remote_embedding") or "text-embedding-004"
        self.embedding_table = (
            ((config.get("bigquery") or {}).get("tables") or {}).get("rag_embeddings")
            or "product_embeddings"
        )
        self.system_instruction = (
            (((prompt_cfg.get("concierge_agent") or {}).get("system_instruction")) or "").strip()
            or "Sen bir satış asistanısın. Sadece sana verilen CONTEXT bilgisini kullan. Türkçe cevap ver."
        )
        self.default_top_k = int(guard_cfg.get("default_top_k", 5))
        self.min_top_k = int(guard_cfg.get("min_top_k", 3))
        self.max_top_k = int(guard_cfg.get("max_top_k", 10))
        self.source_mode_default = str(guard_cfg.get("source_mode_default", "all")).strip().lower()
        self.enforce_source_balance = bool(guard_cfg.get("enforce_source_balance", True))
        self.source_balance_min_top_k = int(guard_cfg.get("source_balance_min_top_k", 5))
        self.min_thelook_context = int(guard_cfg.get("min_thelook_context", 2))
        self.min_similarity = float(guard_cfg.get("min_similarity", 0.2))
        self.max_output_tokens = int(guard_cfg.get("max_output_tokens", 320))
        self.temperature = float(guard_cfg.get("temperature", 0.1))
        self.timeout_seconds = int(guard_cfg.get("timeout_seconds", 25))
        self.retry_attempts = int(guard_cfg.get("retry_attempts", 3))
        self.retry_backoff = float(guard_cfg.get("retry_backoff_seconds", 1.25))
        self.max_requests_per_minute = int(guard_cfg.get("max_requests_per_minute", 30))
        self.min_grounding_overlap = float(guard_cfg.get("min_grounding_overlap", 0.10))
        self.min_sold_items_answer = float(guard_cfg.get("min_sold_items_answer", 20))
        self.min_sold_items_recommendation = float(guard_cfg.get("min_sold_items_recommendation", 3.0))
        self.min_sold_items_answer_strict = float(
            guard_cfg.get("min_sold_items_answer_strict", max(self.min_sold_items_answer, 30))
        )
        self.low_sales_similarity_floor = float(
            guard_cfg.get("low_sales_similarity_floor", max(self.min_similarity, 0.42))
        )
        self.max_low_sales_context = int(guard_cfg.get("max_low_sales_context", 1))
        self.max_same_title_context = int(guard_cfg.get("max_same_title_context", 1))
        self.min_similarity_answer = float(guard_cfg.get("min_similarity_answer", max(self.min_similarity, 0.22)))
        self.min_confidence_for_generative = float(guard_cfg.get("min_confidence_for_generative", 0.40))
        self.embedding_cache_ttl_seconds = int(guard_cfg.get("embedding_cache_ttl_seconds", 3600))
        self.retrieval_cache_ttl_seconds = int(guard_cfg.get("query_cache_ttl_seconds", 300))
        self._embedding_cache: dict[str, tuple[float, list[float]]] = {}
        self._retrieval_cache: dict[tuple[str, int, str], tuple[float, list[RetrievedContext]]] = {}

        self.security_warnings = validate_auth_mode(config=config)

        vertexai.init(project=self.project_id, location=self.region)
        self.chat_model = GenerativeModel(
            self.chat_model_name,
            system_instruction=self.system_instruction,
        )
        self.embedding_model = TextEmbeddingModel.from_pretrained(self.embedding_model_name)
        self.bq_client = bigquery.Client(project=self.project_id)
        self.local_hybrid: LocalHybridVectorSearch | None = None
        try:
            self.local_hybrid = LocalHybridVectorSearch()
        except Exception:
            self.local_hybrid = None

    @staticmethod
    def _clone_contexts(contexts: list[RetrievedContext]) -> list[RetrievedContext]:
        return [
            RetrievedContext(
                doc_id=str(ctx.doc_id),
                title=str(ctx.title),
                source_dataset=str(ctx.source_dataset),
                content=str(ctx.content),
                similarity=float(ctx.similarity),
            )
            for ctx in contexts
        ]

    def _embed_query(self, text: str) -> list[float]:
        key = str(text or "").strip().lower()
        now = time.time()
        if key:
            cached = self._embedding_cache.get(key)
            if cached and now - float(cached[0]) <= max(1, self.embedding_cache_ttl_seconds):
                return list(cached[1])
        throttle_requests(self.max_requests_per_minute)
        embedding = self.embedding_model.get_embeddings([text])[0]
        values = [float(v) for v in embedding.values]
        if key:
            self._embedding_cache[key] = (now, list(values))
            if len(self._embedding_cache) > 1024:
                oldest_key = min(self._embedding_cache.keys(), key=lambda k: self._embedding_cache[k][0])
                self._embedding_cache.pop(oldest_key, None)
        return values

    @staticmethod
    def _normalize_source_mode(source_mode: str | None) -> str:
        value = str(source_mode or "all").strip().lower()
        if value not in {"all", "thelook_only", "olist_only"}:
            return "all"
        return value

    @staticmethod
    def _normalize_text_for_match(text: str) -> str:
        raw = str(text or "").lower()
        normalized = unicodedata.normalize("NFKD", raw)
        ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        ascii_text = ascii_text.replace("ı", "i")
        return " ".join(ascii_text.split())

    @classmethod
    def _contains_term(cls, normalized_text: str, term: str) -> bool:
        needle = cls._normalize_text_for_match(term)
        if not needle:
            return False
        if " " in needle:
            return needle in normalized_text
        return bool(re.search(rf"\b{re.escape(needle)}\b", normalized_text))

    @classmethod
    def _extract_requested_product_groups(cls, question: str) -> list[str]:
        normalized_question = cls._normalize_text_for_match(question)
        if not normalized_question:
            return []
        groups: list[str] = []
        for group, terms in cls.PRODUCT_GROUP_TERMS.items():
            if any(cls._contains_term(normalized_question, term) for term in terms):
                groups.append(group)
        deduped: list[str] = []
        for group in groups:
            if group not in deduped:
                deduped.append(group)
        return deduped

    @classmethod
    def _context_matches_product_groups(cls, ctx: RetrievedContext, groups: list[str]) -> bool:
        if not groups:
            return True
        normalized_ctx = cls._normalize_text_for_match(f"{ctx.title} {ctx.content}")
        if not normalized_ctx:
            return False
        for group in groups:
            terms = cls.PRODUCT_GROUP_TERMS.get(group) or ()
            if any(cls._contains_term(normalized_ctx, term) for term in terms):
                return True
        return False

    def _apply_source_mode_filter(self, contexts: list[RetrievedContext], source_mode: str) -> list[RetrievedContext]:
        if source_mode == "thelook_only":
            return [c for c in contexts if str(c.source_dataset).lower() == "thelook"]
        if source_mode == "olist_only":
            return [c for c in contexts if str(c.source_dataset).lower() == "olist"]
        return contexts

    def _ensure_thelook_balance(self, contexts: list[RetrievedContext], top_k: int, source_mode: str) -> list[RetrievedContext]:
        if source_mode != "all":
            return contexts[:top_k]
        if not self.enforce_source_balance:
            return contexts[:top_k]
        if top_k < self.source_balance_min_top_k:
            return contexts[:top_k]

        required = max(0, min(self.min_thelook_context, top_k))
        if required <= 0:
            return contexts[:top_k]

        selected = list(contexts[:top_k])
        current_thelook = sum(1 for c in selected if str(c.source_dataset).lower() == "thelook")
        if current_thelook >= required:
            return selected

        missing = required - current_thelook
        replacement_pool = [
            c
            for c in contexts[top_k:]
            if str(c.source_dataset).lower() == "thelook" and float(c.similarity) >= self.min_similarity
        ]
        if not replacement_pool:
            return selected

        non_thelook_idx = [i for i, c in enumerate(selected) if str(c.source_dataset).lower() != "thelook"]
        non_thelook_idx.sort(key=lambda i: float(selected[i].similarity))

        for repl in replacement_pool[:missing]:
            if not non_thelook_idx:
                break
            ridx = non_thelook_idx.pop(0)
            selected[ridx] = repl
        selected.sort(key=lambda c: float(c.similarity), reverse=True)
        return selected[:top_k]

    def _retrieve_local_hybrid(
        self,
        question: str,
        top_k: int = 5,
        source_mode: str = "all",
    ) -> list[RetrievedContext]:
        if self.local_hybrid is None:
            return []

        hits = self.local_hybrid.search(
            question,
            top_k=top_k,
            source_mode=source_mode,
            min_thelook_context=self.min_thelook_context,
        )
        return [
            RetrievedContext(
                doc_id=h.product_key,
                title=h.title,
                source_dataset=h.source_dataset,
                content=h.content,
                similarity=h.hybrid_score,
            )
            for h in hits
        ]

    def _retrieve_bigquery_semantic(
        self,
        question: str,
        top_k: int = 5,
        source_mode: str = "all",
    ) -> list[RetrievedContext]:
        vector = self._embed_query(question)
        where_clause = ""
        if source_mode == "thelook_only":
            where_clause = "WHERE source_dataset = 'thelook'"
        elif source_mode == "olist_only":
            where_clause = "WHERE source_dataset = 'olist'"
        query = f"""
        SELECT
          product_key AS doc_id,
          title,
          source_dataset,
          content,
          1 - ML.DISTANCE(embedding, @query_embedding, 'COSINE') AS similarity
        FROM `{self.project_id}.{self.dataset_id}.{self.embedding_table}`
        {where_clause}
        ORDER BY similarity DESC
        LIMIT @fetch_limit
        """
        fetch_limit = max(int(top_k) * 6, int(top_k))
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ArrayQueryParameter("query_embedding", "FLOAT64", vector),
                bigquery.ScalarQueryParameter("fetch_limit", "INT64", fetch_limit),
            ]
        )
        rows = self.bq_client.query(query, job_config=job_config).result()
        return [
            RetrievedContext(
                doc_id=row["doc_id"],
                title=row["title"],
                source_dataset=row["source_dataset"],
                content=row["content"],
                similarity=float(row["similarity"]),
            )
            for row in rows
        ]

    def retrieve(self, question: str, top_k: int = 5, source_mode: str | None = None) -> list[RetrievedContext]:
        top_k = max(self.min_top_k, min(self.max_top_k, int(top_k)))
        source_mode_norm = self._normalize_source_mode(source_mode or self.source_mode_default)
        cache_key = (str(question or "").strip().lower(), int(top_k), str(source_mode_norm))
        now = time.time()
        cached = self._retrieval_cache.get(cache_key)
        if cached and now - float(cached[0]) <= max(1, self.retrieval_cache_ttl_seconds):
            return self._clone_contexts(cached[1])

        local_contexts = self._retrieve_local_hybrid(question=question, top_k=top_k, source_mode=source_mode_norm)
        if local_contexts:
            local_contexts = self._apply_source_mode_filter(local_contexts, source_mode=source_mode_norm)
            local_contexts = [c for c in local_contexts if c.similarity >= self.min_similarity]
            local_contexts = self._ensure_thelook_balance(
                contexts=local_contexts,
                top_k=top_k,
                source_mode=source_mode_norm,
            )
            result = local_contexts[:top_k]
            self._retrieval_cache[cache_key] = (now, self._clone_contexts(result))
            if len(self._retrieval_cache) > 512:
                oldest_key = min(self._retrieval_cache.keys(), key=lambda k: self._retrieval_cache[k][0])
                self._retrieval_cache.pop(oldest_key, None)
            return result

        try:
            contexts = self._retrieve_bigquery_semantic(
                question=question,
                top_k=top_k,
                source_mode=source_mode_norm,
            )
            contexts = self._apply_source_mode_filter(contexts, source_mode=source_mode_norm)
            contexts = [c for c in contexts if c.similarity >= self.min_similarity]
            contexts = self._ensure_thelook_balance(
                contexts=contexts,
                top_k=top_k,
                source_mode=source_mode_norm,
            )
            result = contexts[:top_k]
            self._retrieval_cache[cache_key] = (now, self._clone_contexts(result))
            if len(self._retrieval_cache) > 512:
                oldest_key = min(self._retrieval_cache.keys(), key=lambda k: self._retrieval_cache[k][0])
                self._retrieval_cache.pop(oldest_key, None)
            return result
        except Exception:
            # Fallback: lexical retrieval if vector table is unavailable.
            source_filter = ""
            if source_mode_norm == "thelook_only":
                source_filter = "AND source_dataset = 'thelook'"
            elif source_mode_norm == "olist_only":
                source_filter = "AND source_dataset = 'olist'"
            fallback_query = f"""
            SELECT
              doc_id,
              title,
              source_dataset,
              content,
              0.1 AS similarity
            FROM `{self.project_id}.{self.dataset_id}.rag_product_corpus`
            WHERE LOWER(content) LIKE CONCAT('%', LOWER(@term), '%')
              {source_filter}
            LIMIT @fetch_limit
            """
            fallback_cfg = bigquery.QueryJobConfig(
                query_parameters=[
                    bigquery.ScalarQueryParameter("term", "STRING", question.strip()),
                    bigquery.ScalarQueryParameter("fetch_limit", "INT64", max(top_k * 6, top_k)),
                ]
            )
            rows = self.bq_client.query(fallback_query, job_config=fallback_cfg).result()
            contexts = [
                RetrievedContext(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    source_dataset=row["source_dataset"],
                    content=row["content"],
                    similarity=float(row["similarity"]),
                )
                for row in rows
            ]
            contexts = self._ensure_thelook_balance(
                contexts=contexts,
                top_k=top_k,
                source_mode=source_mode_norm,
            )
            result = contexts[:top_k]
            self._retrieval_cache[cache_key] = (now, self._clone_contexts(result))
            if len(self._retrieval_cache) > 512:
                oldest_key = min(self._retrieval_cache.keys(), key=lambda k: self._retrieval_cache[k][0])
                self._retrieval_cache.pop(oldest_key, None)
            return result

    @staticmethod
    def _build_prompt(question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return (
                "CONTEXT:\n"
                "Bos.\n\n"
                f"SORU:\n{question}\n\n"
                "CONTEXT olmadigi icin yalnizca bu durum bilgisini belirt."
            )

        context_lines = []
        for idx, ctx in enumerate(contexts, start=1):
            context_lines.append(
                f"[{idx}] doc_id={ctx.doc_id} | kaynak={ctx.source_dataset} | "
                f"benzerlik={ctx.similarity:.4f}\n{ctx.content}"
            )

        return (
            "CONTEXT:\n"
            f"{chr(10).join(context_lines)}\n\n"
            f"SORU:\n{question}\n\n"
            "Talimat: Yalnizca CONTEXT'e dayanarak cevap ver."
            " Sonuna 'Kaynaklar: [doc_id listesi]' satiri ekle."
        )

    @staticmethod
    def _is_valid_answer(text: str) -> bool:
        if not text:
            return False
        return len(text.strip()) >= 20

    @staticmethod
    def _is_low_quality_answer(text: str) -> bool:
        t = (text or "").strip()
        if not t:
            return True
        if len(t) < 35:
            return True
        if t.count('"') % 2 == 1:
            return True
        if t.endswith(('"', "'", ":", ",", "ve", "ile", "icin", "için")):
            return True
        return False

    @staticmethod
    def _is_product_or_fashion_intent(question: str) -> bool:
        text = (question or "").lower()
        if not text:
            return False
        fashion_terms = [
            "moda",
            "giyim",
            "şort",
            "sort",
            "elbise",
            "pantolon",
            "ceket",
            "tişört",
            "tisort",
            "ayakkabı",
            "ayakkabi",
            "çanta",
            "canta",
            "kombin",
            "etek",
            "sneaker",
            "hoodie",
        ]
        recommendation_terms = ["öner", "oner", "tavsiye", "öneri", "oneri", "en iyi", "en çok", "en cok"]
        product_terms = ["ürün", "urun", "kategori", "marka", "model", "fiyat", "fiyat/performans"]
        has_fashion = any(k in text for k in fashion_terms)
        has_reco = any(k in text for k in recommendation_terms)
        has_product = any(k in text for k in product_terms)
        return has_fashion or (has_reco and has_product)

    @staticmethod
    def _is_cost_intent(question: str) -> bool:
        text = (question or "").lower()
        return any(k in text for k in ["fiyat", "performans", "ucuz", "uygun", "butce", "bütçe", "maliyet"])

    @staticmethod
    def _is_speed_intent(question: str) -> bool:
        text = (question or "").lower()
        return any(k in text for k in ["hizli", "hızlı", "teslimat", "kargo", "gecikme", "geçikme", "sure", "süre"])

    @staticmethod
    def _is_churn_intent(question: str) -> bool:
        text = (question or "").lower()
        return any(k in text for k in ["churn", "kayip", "kayıp", "terk", "retention", "risk"])

    @staticmethod
    def _extract_summary_line(raw_answer: str) -> str:
        lines: list[str] = []
        for raw_line in (raw_answer or "").splitlines():
            line = raw_line.strip().lstrip("-").strip()
            if not line:
                continue
            if SOURCE_LINE_RE.match(line):
                continue
            lowered = line.lower()
            if re.match(r"^\d+\)\s", lowered):
                continue
            if lowered.startswith("kisa ozet:"):
                line = line.split(":", 1)[-1].strip()
                lowered = line.lower()
                if not line:
                    continue
            if lowered.startswith(("kaynaklar", "oneriler", "öneriler", "gerekce", "gerekçe")):
                continue
            lines.append(line)
            if len(" ".join(lines)) >= 220:
                break
        if not lines:
            return ""
        merged = " ".join(lines)
        if len(merged) > 220:
            merged = merged[:220].rsplit(" ", 1)[0].strip() + "..."
        return merged

    @staticmethod
    def _fmt_numeric(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{value:.2f}"

    @staticmethod
    def _fmt_int(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{int(round(value)):,}"

    def _recommendation_reason(
        self,
        *,
        question: str,
        ctx: RetrievedContext,
        sold: float | None,
        price: float | None,
        freight: float | None,
    ) -> str:
        reason_parts: list[str] = []
        if self._is_cost_intent(question):
            if price is not None:
                reason_parts.append(f"fiyat seviyesi {price:.2f}")
            if freight is not None:
                reason_parts.append(f"kargo maliyeti {freight:.2f}")
        if self._is_speed_intent(question):
            if freight is not None:
                reason_parts.append(f"dagitim maliyeti {freight:.2f} hiz metrigine uygun")
            else:
                reason_parts.append("hiz odagi icin benzerlik skoru yuksek")
        if self._is_churn_intent(question):
            if sold is not None and sold >= self.min_sold_items_answer:
                reason_parts.append(f"talep gucu {int(round(sold))} ile daha stabil")
            else:
                reason_parts.append("churn etkisi ihtiyatli degerlendirildi")
            reason_parts.append("churn riskine karsi daha guvenli urun sinyali")

        if sold is not None and sold >= self.min_sold_items_answer:
            reason_parts.append(f"satış gucu yuksek ({int(round(sold))})")
        if not reason_parts:
            reason_parts.append(f"benzerlik skoru yuksek ({ctx.similarity:.3f})")

        dataset_label = "TheLook" if str(ctx.source_dataset).lower() == "thelook" else "Olist"
        return f"{'; '.join(reason_parts)} | kaynak={dataset_label}"

    def _build_recommendation_rows(
        self,
        *,
        question: str,
        contexts: list[RetrievedContext],
        max_items: int = 3,
    ) -> tuple[list[str], list[str]]:
        rows: list[str] = []
        rationale: list[str] = []
        seen_titles: set[str] = set()
        requires_reco_quality = self._is_product_or_fashion_intent(question)
        min_reco_sold = float(max(0.0, self.min_sold_items_recommendation))

        for ctx in contexts:
            title_key = (ctx.title or "").strip().lower()
            if title_key in seen_titles:
                continue

            sold = self._extract_metric(ctx.content, SOLD_RE)
            if requires_reco_quality and (sold is None or sold < min_reco_sold):
                continue

            seen_titles.add(title_key)
            price = self._extract_metric(ctx.content, PRICE_RE)
            freight = self._extract_metric(ctx.content, FREIGHT_RE)
            reason = self._recommendation_reason(
                question=question,
                ctx=ctx,
                sold=sold,
                price=price,
                freight=freight,
            )
            rows.append(
                (
                    f"{len(rows) + 1}) Urun: {ctx.title} | "
                    f"Fiyat: {self._fmt_numeric(price)} | "
                    f"Kargo: {self._fmt_numeric(freight)} | "
                    f"Neden: {reason}"
                )
            )
            rationale.append(
                f"{ctx.title}: benzerlik={ctx.similarity:.3f}, satis={self._fmt_int(sold)}, fiyat={self._fmt_numeric(price)}"
            )
            if len(rows) >= max_items:
                break

        if not rows and contexts:
            if requires_reco_quality:
                rationale = [
                    (
                        "Guvenilir urun onerisi icin minimum satis gucu esigi "
                        f"({int(round(min_reco_sold))}) altindaki kayitlar elendi."
                    )
                ]
                return [], rationale
            top = contexts[0]
            rows = [f"1) Urun: {top.title} | Fiyat: - | Kargo: - | Neden: benzerlik skoru yuksek ({top.similarity:.3f})"]
            rationale = [f"En yuksek benzerlikli kayit secildi: {top.title}"]
        return rows, rationale

    def _build_structured_answer(
        self,
        *,
        question: str,
        contexts: list[RetrievedContext],
        raw_answer: str = "",
    ) -> str:
        if not contexts:
            return "Bu bilgiye sahip degilim. Guvenilir baglam bulunamadi."

        summary = self._extract_summary_line(raw_answer)
        if len(summary) < 24:
            top = contexts[0]
            source = "TheLook" if str(top.source_dataset).lower() == "thelook" else "Olist"
            summary = (
                f"Baglama gore en uygun secenekler listelendi. En ilgili kayit: {top.title} ({source})."
            )

        rows, rationale = self._build_recommendation_rows(
            question=question,
            contexts=contexts,
            max_items=3,
        )
        out: list[str] = [
            f"Kisa Ozet: {summary}",
            "",
            "Oneriler:",
        ]
        if rows:
            out.extend(rows)
        else:
            out.append("1) Guvenilir urun onerisi uretilemedi (kalite esigi altindaki kayitlar elendi).")
        out.append("")
        out.append("Gerekce:")
        if rationale:
            out.extend([f"- {r}" for r in rationale[:3]])
        else:
            out.append("- Baglam benzerlik skoruna gore secim yapildi.")
        return "\n".join(out)

    def _build_rule_based_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return "Bu bilgiye sahip degilim. Guvenilir baglam bulunamadi."
        return self._build_structured_answer(question=question, contexts=contexts, raw_answer="")

    @staticmethod
    def _append_sources(answer: str, contexts: list[RetrievedContext]) -> str:
        text = (answer or "").strip()
        lines = text.splitlines() if text else []
        body_lines: list[str] = []
        source_ids: list[str] = []

        for line in lines:
            match = SOURCE_LINE_RE.match(line.strip())
            if match:
                for part in match.group(1).split(","):
                    doc_id = part.strip()
                    if doc_id:
                        source_ids.append(doc_id)
                continue
            body_lines.append(line)

        for ctx in contexts[:5]:
            doc_id = str(ctx.doc_id or "").strip()
            if doc_id:
                source_ids.append(doc_id)

        deduped_ids: list[str] = []
        for doc_id in source_ids:
            if doc_id not in deduped_ids:
                deduped_ids.append(doc_id)

        body = "\n".join(body_lines).strip()
        if not deduped_ids:
            return body
        if not body:
            return f"Kaynaklar: [{', '.join(deduped_ids)}]"
        return body + f"\n\nKaynaklar: [{', '.join(deduped_ids)}]"

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(TOKEN_RE.findall((text or "").lower()))

    def _grounding_overlap(self, answer: str, contexts: list[RetrievedContext]) -> float:
        ans_tokens = self._tokenize(answer)
        if not ans_tokens:
            return 0.0
        ctx_text = " ".join(c.content for c in contexts)
        ctx_tokens = self._tokenize(ctx_text)
        if not ctx_tokens:
            return 0.0
        return len(ans_tokens & ctx_tokens) / float(len(ans_tokens))

    def _build_extractive_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return "Bu bilgiye sahip degilim. Guvenilir baglam bulunamadi."
        return self._build_structured_answer(question=question, contexts=contexts, raw_answer="")

    def _build_no_context_answer(self, question: str) -> str:
        if not self._is_product_or_fashion_intent(question):
            return "Bu bilgiye sahip degilim. Guvenilir baglam bulunamadi."
        requested_groups = self._extract_requested_product_groups(question)
        requested_label = ""
        if requested_groups:
            labels = [self.PRODUCT_GROUP_LABELS.get(group, group) for group in requested_groups[:2]]
            requested_label = ", ".join(labels)
        return (
            "Kisa Ozet: Guvenilir baglam bulunamadigi icin urun onerisi uretilemedi.\n"
            + (
                f"Istenen urun tipi ({requested_label}) icin guvenilir eslesme bulunamadi.\n\n"
                if requested_label
                else "\n"
            )
            + (
            "Oneriler:\n"
            "1) Kaynak modunu Tumu secip kategori/fiyat bilgisini daha net yazin.\n"
            "2) Veri setinde olmayan urun tipleri icin en yakin kategoriyle devam edin (orn. sneaker yoksa ayakkabi).\n"
            "3) Siparis sorgularinda order_id veya user_id ekleyin.\n\n"
            "Gerekce:\n"
            "- Kalite esigini gecen yeterli urun baglami bulunamadi."
            )
        )

    @staticmethod
    def _extract_metric(content: str, pattern: re.Pattern[str]) -> float | None:
        match = pattern.search(content or "")
        if not match:
            return None
        try:
            return float(match.group(1))
        except Exception:
            return None

    @staticmethod
    def _normalize(value: float | None, candidates: list[float | None]) -> float:
        valid = [v for v in candidates if v is not None]
        if value is None or not valid:
            return 0.5
        lo, hi = min(valid), max(valid)
        if hi - lo < 1e-9:
            return 0.5
        return (value - lo) / (hi - lo)

    def _filter_contexts_for_quality(self, contexts: list[RetrievedContext], top_k: int, question: str = "") -> list[RetrievedContext]:
        if not contexts:
            return contexts

        recommendation_intent = self._is_product_or_fashion_intent(question)
        intent_sold_threshold = self.min_sold_items_recommendation if recommendation_intent else self.min_sold_items_answer
        sold_values = [self._extract_metric(c.content, SOLD_RE) or 0.0 for c in contexts]
        strong_idx = [i for i, sold in enumerate(sold_values) if sold >= intent_sold_threshold]
        if len(strong_idx) >= max(1, min(top_k, 3)):
            pool = [contexts[i] for i in strong_idx]
        else:
            pool = contexts

        if recommendation_intent:
            requested_groups = self._extract_requested_product_groups(question)
            if requested_groups:
                matched_pool = [ctx for ctx in pool if self._context_matches_product_groups(ctx, requested_groups)]
                if matched_pool:
                    pool = matched_pool
                else:
                    return []

        deduped: list[RetrievedContext] = []
        title_counts: dict[str, int] = {}
        seen_key: set[tuple[str, str]] = set()
        low_sales_count = 0
        for ctx in pool:
            sold = self._extract_metric(ctx.content, SOLD_RE) or 0.0
            if recommendation_intent and sold < intent_sold_threshold:
                continue
            if (not recommendation_intent) and sold < self.min_sold_items_answer_strict:
                if float(ctx.similarity) < self.low_sales_similarity_floor:
                    continue
                if low_sales_count >= self.max_low_sales_context:
                    continue
                low_sales_count += 1
            title_key = (ctx.title or "").strip().lower()
            dataset_key = (ctx.source_dataset or "").strip().lower()
            unique_key = (dataset_key, title_key)
            if unique_key in seen_key:
                continue
            seen_key.add(unique_key)
            count = title_counts.get(title_key, 0)
            if count >= self.max_same_title_context:
                continue
            title_counts[title_key] = count + 1
            deduped.append(ctx)
            if len(deduped) >= top_k:
                break

        if not deduped:
            if recommendation_intent:
                return []
            return pool[:top_k]
        return deduped[:top_k]

    def _rerank_for_business_intent(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> list[RetrievedContext]:
        if not contexts:
            return contexts

        q = (question or "").lower()
        cheap_intent = any(k in q for k in ["fiyat", "performans", "uygun", "ucuz", "butce", "bütçe"])
        fast_intent = any(k in q for k in ["hizli", "hızlı", "teslimat", "kargo", "gecikme", "geçikme"])
        if not cheap_intent and not fast_intent:
            return contexts

        prices = [self._extract_metric(c.content, PRICE_RE) for c in contexts]
        freights = [self._extract_metric(c.content, FREIGHT_RE) for c in contexts]
        solds = [self._extract_metric(c.content, SOLD_RE) for c in contexts]
        weights = [self._extract_metric(c.content, WEIGHT_RE) for c in contexts]

        scored: list[tuple[float, RetrievedContext]] = []
        for idx, ctx in enumerate(contexts):
            score = float(ctx.similarity)
            sold_norm = self._normalize(solds[idx], solds)
            price_norm = self._normalize(prices[idx], prices)
            freight_norm = self._normalize(freights[idx], freights)
            weight_norm = self._normalize(weights[idx], weights)
            sold_value = float(solds[idx] or 0.0)

            if cheap_intent:
                score += (0.18 * sold_norm) + (0.14 * (1.0 - price_norm)) + (0.10 * (1.0 - freight_norm))
            if fast_intent:
                score += (0.14 * sold_norm) + (0.16 * (1.0 - freight_norm)) + (0.16 * (1.0 - weight_norm))
            if sold_value < self.min_sold_items_answer:
                score -= 0.12
            else:
                score += 0.06 * min(1.0, sold_value / max(self.min_sold_items_answer * 2.0, 1.0))
            scored.append((score, ctx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ctx for _, ctx in scored]

    def answer(self, question: str, top_k: int = 5, source_mode: str | None = None) -> dict[str, Any]:
        safe_top_k = max(self.min_top_k, min(self.max_top_k, int(top_k or self.default_top_k)))
        source_mode_norm = self._normalize_source_mode(source_mode or self.source_mode_default)
        contexts = self.retrieve(question=question, top_k=safe_top_k, source_mode=source_mode_norm)
        contexts = self._rerank_for_business_intent(question=question, contexts=contexts)
        contexts = self._filter_contexts_for_quality(contexts=contexts, top_k=safe_top_k, question=question)
        if contexts:
            strong_contexts = [c for c in contexts if float(c.similarity) >= self.min_similarity_answer]
            if strong_contexts:
                contexts = strong_contexts[:safe_top_k]
            else:
                contexts = []
        if not contexts and self._is_product_or_fashion_intent(question):
            response_text = self._build_no_context_answer(question=question)
            return {
                "question": question,
                "answer": response_text,
                "source_mode": source_mode_norm,
                "contexts": [],
                "model": self.chat_model_name,
                "confidence": 0.0,
                "why_this_answer": [],
                "guardrails": {
                    "top_k_requested": top_k,
                    "top_k_used": safe_top_k,
                    "source_mode": source_mode_norm,
                    "max_output_tokens": self.max_output_tokens,
                    "min_similarity": self.min_similarity,
                    "request_telemetry": get_request_telemetry(),
                    "fallback_used": True,
                    "fallback_reason": "no_reliable_context",
                },
                "security_warnings": self.security_warnings,
            }
        prompt = self._build_prompt(question=question, contexts=contexts)
        response_text = ""
        last_error: Exception | None = None
        started = time.perf_counter()
        model_answer_valid = False
        for attempt in range(1, self.retry_attempts + 1):
            try:
                throttle_requests(self.max_requests_per_minute)
                response = self.chat_model.generate_content(
                    prompt,
                    generation_config={
                        "max_output_tokens": self.max_output_tokens,
                        "temperature": self.temperature,
                    },
                    request_options={"timeout": float(max(1, getattr(self, "timeout_seconds", 18)))},
                )
                candidate = (response.text or "").strip()
                if self._is_valid_answer(candidate):
                    response_text = candidate
                    model_answer_valid = True
                    record_request_event(
                        success=True,
                        retries=max(0, attempt - 1),
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        timed_out=False,
                    )
                    break
                response_text = candidate
            except Exception as exc:
                last_error = exc
                if attempt >= self.retry_attempts:
                    break
                time.sleep(self.retry_backoff * attempt)

        fallback_used = False
        fallback_reason = ""
        if not response_text or not self._is_valid_answer(response_text):
            if contexts:
                response_text = self._build_rule_based_answer(question=question, contexts=contexts)
                fallback_used = True
                fallback_reason = "model_output_weak"
            elif last_error is not None:
                error_text = str(last_error).lower()
                if ("timeout" in error_text) or ("deadline" in error_text):
                    response_text = (
                        "Yanıt zaman asimina ugradi. Dayanikli modda veriye dayali kisa ozet uretilemedi; "
                        "lutfen soruyu kisaltip yeniden deneyin."
                    )
                    fallback_reason = "timeout_no_context"
                else:
                    response_text = (
                        "Model yaniti olusturulamadi. Lutfen daha kisa ve net bir soruyla tekrar deneyin."
                    )
                    fallback_reason = "model_error_no_context"
            else:
                response_text = self._build_no_context_answer(question=question)
                fallback_reason = "no_reliable_context"
        if last_error is not None and not model_answer_valid:
            error_text = str(last_error).lower()
            is_timeout = ("timeout" in error_text) or ("deadline" in error_text)
            record_request_event(
                success=False,
                retries=max(0, self.retry_attempts - 1),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                timed_out=is_timeout,
            )
        elif not model_answer_valid:
            record_request_event(
                success=bool(contexts),
                retries=max(0, self.retry_attempts - 1),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                timed_out=False,
            )

        if contexts:
            if self._is_low_quality_answer(response_text):
                fallback_used = True
                if not fallback_reason:
                    fallback_reason = "low_quality_response"
                response_text = self._build_extractive_answer(question=question, contexts=contexts)
            else:
                overlap = self._grounding_overlap(answer=response_text, contexts=contexts)
                if overlap < self.min_grounding_overlap:
                    response_text = self._build_extractive_answer(question=question, contexts=contexts)
                    fallback_used = True
                    if not fallback_reason:
                        fallback_reason = "low_grounding_overlap"

        avg_similarity = 0.0
        if contexts:
            avg_similarity = sum(c.similarity for c in contexts) / len(contexts)
        confidence = max(0.0, min(1.0, avg_similarity))

        if contexts and confidence < self.min_confidence_for_generative:
            response_text = self._build_extractive_answer(question=question, contexts=contexts)
            fallback_used = True
            if not fallback_reason:
                fallback_reason = "low_confidence_context"

        if contexts:
            response_text = self._build_structured_answer(
                question=question,
                contexts=contexts,
                raw_answer=response_text,
            )

        response_text = self._append_sources(answer=response_text, contexts=contexts)
        rationale = []
        for c in contexts[:3]:
            rationale.append(
                f"{c.title} ({c.source_dataset}) benzerlik={c.similarity:.3f}"
            )

        return {
            "question": question,
            "answer": response_text,
            "source_mode": source_mode_norm,
            "contexts": [asdict(c) for c in contexts],
            "model": self.chat_model_name,
            "confidence": round(confidence, 4),
            "why_this_answer": rationale,
            "guardrails": {
                "top_k_requested": top_k,
                "top_k_used": safe_top_k,
                "source_mode": source_mode_norm,
                "max_output_tokens": self.max_output_tokens,
                "min_similarity": self.min_similarity,
                "request_telemetry": get_request_telemetry(),
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
            },
            "security_warnings": self.security_warnings,
        }
