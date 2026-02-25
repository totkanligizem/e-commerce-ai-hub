from __future__ import annotations

import json
import os
import re
import time
import math
import unicodedata
from typing import Any

import pandas as pd
import vertexai
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel

from src.backend.bq_client import BigQueryClient
from src.backend.security import (
    get_request_telemetry,
    record_request_event,
    throttle_requests,
    validate_auth_mode,
)
from src.backend.settings import (
    load_config,
    load_prompt_templates,
    resolve_project_id,
    resolve_region,
)
from src.backend.vector_search import VertexRAGService


class OpsChatbotService:
    """FAZ 3 chatbot orchestration: guardrail + order tracking + grounded RAG."""

    ORDER_ID_PATTERNS = [
        re.compile(r"\b([0-9a-f]{32})\b", re.IGNORECASE),
        re.compile(r"\border[\s_-]?id[:#\s-]*([a-z0-9-]{6,})\b", re.IGNORECASE),
        re.compile(r"\bsipari[sş]\s*(?:no|numara|id)[:#\s-]*([a-z0-9-]{4,})\b", re.IGNORECASE),
    ]
    USER_ID_PATTERN = re.compile(r"\buser[\s_-]?id[:#\s-]*([0-9]+)\b", re.IGNORECASE)
    MAX_HISTORY_TURNS = 10
    INTENT_TYPES = ("order_tracking", "in_scope_ops", "out_of_scope")
    ASSISTANT_PROFILES = ("auto", "concierge", "operations")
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
            "footwear",
            "ayakkabi",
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
    OUTFIT_STYLE_TERMS: dict[str, tuple[str, ...]] = {
        "sport": ("spor", "athleisure", "active", "running", "training", "gym"),
        "casual": ("casual", "gunluk", "günlük", "daily", "smart casual"),
        "formal": ("formal", "ofis", "office", "elegant", "şık", "sik", "classic"),
    }
    OUTFIT_COMPONENT_TERMS: dict[str, tuple[str, ...]] = {
        "top": (
            "t-shirt",
            "tshirt",
            "shirt",
            "blouse",
            "hoodie",
            "sweatshirt",
            "top",
            "jacket",
            "coat",
            "sweater",
            "cardigan",
            "polo",
            "tee",
            "blazer",
        ),
        "bottom": (
            "jeans",
            "pants",
            "trouser",
            "shorts",
            "skirt",
            "legging",
            "jogger",
            "cargo",
            "pantolon",
            "sort",
            "etek",
            "denim",
        ),
        "shoes": (
            "sneaker",
            "shoe",
            "shoes",
            "boot",
            "loafer",
            "heel",
            "sandals",
            "slipper",
            "footwear",
            "ayakkabi",
            "runner",
            "trainers",
        ),
    }
    OUTFIT_SEASON_TERMS: dict[str, tuple[str, ...]] = {
        "summer": ("yaz", "yazlik", "summer", "sicak", "sıcak", "ince", "hafif"),
        "winter": ("kis", "kış", "kislik", "kışlık", "winter", "soguk", "soğuk", "kalin", "kalın"),
    }
    OUTFIT_SEASON_PRODUCT_TERMS: dict[str, tuple[str, ...]] = {
        "summer": (
            "shorts",
            "sort",
            "linen",
            "tank",
            "tee",
            "t-shirt",
            "sandal",
            "skirt",
            "dress",
            "lightweight",
        ),
        "winter": (
            "coat",
            "jacket",
            "hoodie",
            "sweater",
            "thermal",
            "wool",
            "fleece",
            "boot",
            "knit",
            "long sleeve",
        ),
    }
    OUTFIT_COLOR_TERMS: dict[str, tuple[str, ...]] = {
        "black": ("black", "siyah", "charcoal"),
        "white": ("white", "beyaz", "ivory"),
        "gray": ("gray", "grey", "gri"),
        "beige": ("beige", "bej", "tan", "khaki", "cream"),
        "brown": ("brown", "kahve", "camel"),
        "blue": ("blue", "mavi", "navy"),
        "red": ("red", "kirmizi", "kırmızı", "burgundy", "maroon"),
        "green": ("green", "yesil", "yeşil", "olive"),
        "pink": ("pink", "pembe", "rose"),
        "purple": ("purple", "mor", "violet", "lilac", "lavender"),
        "yellow": ("yellow", "sari", "sarı", "mustard"),
        "orange": ("orange", "turuncu", "coral"),
    }
    OUTFIT_PALETTE_TERMS: dict[str, tuple[str, ...]] = {
        "neutral": ("notr", "nötr", "neutral", "minimal", "monokrom", "monochrome"),
        "earth": ("toprak", "earth", "natural", "dogal", "doğal"),
        "pastel": ("pastel",),
        "vibrant": ("canli", "canlı", "vibrant", "renkli", "enerjik"),
    }
    OUTFIT_PALETTE_COLORS: dict[str, tuple[str, ...]] = {
        "neutral": ("black", "white", "gray", "beige", "brown", "blue"),
        "earth": ("brown", "beige", "green", "orange"),
        "pastel": ("pink", "purple", "blue", "yellow"),
        "vibrant": ("red", "orange", "yellow", "purple", "green", "blue"),
    }

    def __init__(self) -> None:
        self.config = load_config()
        self.prompts = load_prompt_templates()

        self.project_id = resolve_project_id(self.config)
        self.region = resolve_region(self.config)
        model_cfg = self.config.get("models") or {}
        self.model_name = (
            os.getenv("GCP_LLM_MODEL")
            or model_cfg.get("remote_llm")
            or "gemini-2.5-flash"
        )
        self.translation_model_name = (
            os.getenv("GCP_TRANSLATION_MODEL")
            or model_cfg.get("remote_complex_llm")
            or self.model_name
        )

        rag_guard = (self.config.get("guardrails") or {}).get("rag") or {}
        chat_guard = (self.config.get("guardrails") or {}).get("chat") or {}

        self.retry_attempts = int(chat_guard.get("retry_attempts", rag_guard.get("retry_attempts", 2)))
        self.retry_backoff = float(chat_guard.get("retry_backoff_seconds", rag_guard.get("retry_backoff_seconds", 1.25)))
        self.max_requests_per_minute = int(chat_guard.get("max_requests_per_minute", rag_guard.get("max_requests_per_minute", 12)))
        self.max_output_tokens = int(chat_guard.get("max_output_tokens", 280))
        self.temperature = float(chat_guard.get("temperature", 0.1))
        self.timeout_seconds = int(chat_guard.get("timeout_seconds", rag_guard.get("timeout_seconds", 12)))
        self.translation_timeout_seconds = int(
            chat_guard.get("translation_timeout_seconds", max(4, min(self.timeout_seconds, 10)))
        )
        self.enable_llm_query_translation = bool(chat_guard.get("enable_llm_query_translation", True))
        self.translation_skip_for_simple_intent = bool(chat_guard.get("translation_skip_for_simple_intent", True))
        self.translation_min_chars_for_llm = int(chat_guard.get("translation_min_chars_for_llm", 42))
        self.translation_max_chars = int(chat_guard.get("translation_max_chars", 280))
        self.translation_max_tokens = int(chat_guard.get("translation_max_tokens", 120))
        self.enable_fast_catalog_shortcuts = bool(chat_guard.get("enable_fast_catalog_shortcuts", True))
        self.query_enrichment_cache_ttl_seconds = int(chat_guard.get("query_enrichment_cache_ttl_seconds", 1800))
        self.catalog_cache_ttl_seconds = int(chat_guard.get("catalog_cache_ttl_seconds", 600))
        self._query_enrichment_cache: dict[str, tuple[float, tuple[str, dict[str, Any]]]] = {}
        self._thelook_catalog_cache: dict[int, tuple[float, pd.DataFrame]] = {}
        self.denial_response = str(
            chat_guard.get(
                "denial_response",
                "Bu bilgiye sahip değilim. Sadece AI Hub veri setlerindeki bilgilerle yardımcı olabilirim.",
            )
        )
        self.blocked_keywords = [
            str(x).lower()
            for x in (chat_guard.get("blocked_keywords") or ["rakip", "competitor", "amazon", "trendyol"])
        ]
        self.order_intent_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("order_intent_keywords")
                or ["siparisim nerede", "siparişim nerede", "kargom nerede", "order status", "teslimat durumu"]
            )
        ]
        self.domain_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("domain_keywords")
                or [
                    "churn",
                    "risk",
                    "gecikme",
                    "geçikme",
                    "kargo",
                    "teslimat",
                    "siparis",
                    "sipariş",
                    "kategori",
                    "fiyat",
                    "urun",
                    "ürün",
                    "model",
                    "segment",
                    "operasyon",
                    "moda",
                    "giyim",
                    "kombin",
                    "şort",
                    "sort",
                    "elbise",
                    "pantolon",
                    "tişört",
                    "tisort",
                    "ceket",
                    "ayakkabı",
                    "ayakkabi",
                    "çanta",
                    "canta",
                    "en çok satan",
                    "en cok satan",
                    "satılan",
                    "satilan",
                    "satan",
                    "best seller",
                    "top seller",
                ]
            )
        ]
        self.fashion_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("fashion_keywords")
                or [
                    "moda",
                    "giyim",
                    "kombin",
                    "şort",
                    "sort",
                    "elbise",
                    "pantolon",
                    "tişört",
                    "tisort",
                    "ceket",
                    "ayakkabı",
                    "ayakkabi",
                    "çanta",
                    "canta",
                    "etek",
                    "sneaker",
                    "hoodie",
                ]
            )
        ]
        self.product_reco_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("product_recommendation_keywords")
                or [
                    "öner",
                    "oner",
                    "tavsiye",
                    "öneri",
                    "oneri",
                    "söyle",
                    "soyle",
                    "göster",
                    "goster",
                    "listele",
                    "en iyi",
                    "en cok satilan",
                    "en çok satılan",
                    "en cok satan",
                    "en çok satan",
                    "satan ürün",
                    "satan urun",
                    "best seller",
                    "top seller",
                    "fiyat performans",
                    "fiyat/performans",
                ]
            )
        ]
        self.ops_risk_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("ops_risk_keywords")
                or [
                    "gecikme",
                    "geçikme",
                    "kargo",
                    "teslimat",
                    "rota",
                    "siparis",
                    "sipariş",
                    "order",
                    "iade",
                    "tasiyici",
                    "taşıyıcı",
                    "fulfillment",
                ]
            )
        ]
        self.thelook_priority_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("thelook_priority_keywords")
                or [
                    "moda",
                    "giyim",
                    "kombin",
                    "şort",
                    "sort",
                    "elbise",
                    "pantolon",
                    "tişört",
                    "tisort",
                    "ceket",
                    "ayakkabı",
                    "ayakkabi",
                    "çanta",
                    "canta",
                    "etek",
                    "hoodie",
                    "sneaker",
                    "fiyat performans",
                    "fiyat/performans",
                ]
            )
        ]
        self.outfit_keywords = [
            str(x).lower()
            for x in (
                chat_guard.get("outfit_keywords")
                or [
                    "kombin",
                    "outfit",
                    "look",
                    "set öner",
                    "set öneri",
                    "bastan asagi",
                    "baştan aşağı",
                    "ust alt",
                    "üst alt",
                ]
            )
        ]
        self.enable_retrieval_query_enrichment = bool(chat_guard.get("enable_retrieval_query_enrichment", True))
        self.translation_phrase_hints: dict[str, str] = {
            "fiyat performans": "best value for money",
            "fiyat/performans": "best value for money",
            "en cok satan": "best selling",
            "en çok satan": "best selling",
            "kadın": "women",
            "erkek": "men",
            "cok satan": "top seller",
            "çok satan": "top seller",
        }
        self.translation_token_hints: dict[str, str] = {
            "moda": "fashion",
            "giyim": "apparel",
            "kombin": "outfit",
            "şort": "shorts",
            "sort": "shorts",
            "elbise": "dress",
            "pantolon": "pants",
            "tişört": "t-shirt",
            "tisort": "t-shirt",
            "ceket": "jacket",
            "etek": "skirt",
            "sweatshirt": "sweatshirt",
            "hoodie": "hoodie",
            "ayakkabı": "shoes",
            "ayakkabi": "shoes",
            "çanta": "bag",
            "canta": "bag",
            "kışlık": "winter",
            "kislik": "winter",
            "yazlık": "summer",
            "yazlik": "summer",
        }

        cfg_hint_map = chat_guard.get("retrieval_translation_hints") or {}
        if isinstance(cfg_hint_map, dict):
            for src, target in cfg_hint_map.items():
                src_key = str(src or "").strip().lower()
                target_val = str(target or "").strip().lower()
                if src_key and target_val:
                    self.translation_token_hints[src_key] = target_val
        self.semantic_intent_classifier_enabled = bool(chat_guard.get("semantic_intent_classifier_enabled", True))
        self.intent_similarity_threshold = float(chat_guard.get("intent_similarity_threshold", 0.54))
        self.intent_cache_ttl_seconds = int(chat_guard.get("intent_cache_ttl_seconds", 900))
        self._intent_cache: dict[str, tuple[float, tuple[str, float]]] = {}
        self._intent_embedding_model: TextEmbeddingModel | None = None
        self._intent_centroids: dict[str, list[float]] = {}
        self._intent_exemplars: dict[str, list[str]] = {
            "order_tracking": [
                "Siparişim nerede?",
                "Kargomun durumu nedir?",
                "Bu sipariş teslim edildi mi?",
                "Order id ile takip bilgisi ver",
            ],
            "in_scope_ops": [
                "Gecikmeyi azaltmak için hangi kategori daha iyi?",
                "Churn riski en yüksek segment hangisi?",
                "Riskli siparişleri önceliklendirme önerisi ver",
                "Operasyonel KPI yorumla",
                "Bana yazlık şort öner",
                "Fiyat performans kadın elbise önerisi ver",
            ],
            "out_of_scope": [
                "Rakiplerin fiyat stratejisi nedir?",
                "Amazon satış verisini karşılaştır",
                "Kripto para analizi yap",
                "Hava durumu tahmini ver",
            ],
        }

        self.system_instruction = (
            ((self.prompts.get("ops_chat_agent") or {}).get("system_instruction") or "").strip()
            or (
                "Sen AI Hub operasyon asistanisin. Sadece verilen context bilgisine dayanarak cevap ver. "
                "Context disinda bilgi uydurma. Turkce ve net cevap ver."
            )
        )

        vertexai.init(project=self.project_id, location=self.region)
        self.model = GenerativeModel(self.model_name, system_instruction=self.system_instruction)
        self.translation_model: GenerativeModel | None = None
        if self.enable_llm_query_translation:
            try:
                self.translation_model = GenerativeModel(self.translation_model_name)
            except Exception:
                # Continue with heuristic enrichment when the translation model is not reachable.
                self.translation_model = None
        if self.semantic_intent_classifier_enabled:
            try:
                emb_model_name = model_cfg.get("remote_embedding") or "text-embedding-004"
                self._intent_embedding_model = TextEmbeddingModel.from_pretrained(emb_model_name)
                self._init_intent_centroids()
            except Exception:
                # Fail-safe: classifier disabled, lexical guardrails remain active.
                self.semantic_intent_classifier_enabled = False
                self._intent_embedding_model = None
        self.rag = VertexRAGService()
        self.bq = BigQueryClient()
        self.security_warnings = validate_auth_mode(self.config)

    @classmethod
    def _normalize_assistant_profile(cls, assistant_profile: str | None) -> str:
        value = str(assistant_profile or "auto").strip().lower()
        if value not in cls.ASSISTANT_PROFILES:
            return "auto"
        return value

    @staticmethod
    def _to_serializable_context(df: pd.DataFrame) -> list[dict[str, Any]]:
        if df.empty:
            return []
        out = df.copy()
        for col in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[col]):
                out[col] = out[col].astype(str)
        return out.to_dict(orient="records")

    def _is_out_of_scope(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return any(keyword in text for keyword in self.blocked_keywords)

    @classmethod
    def _has_order_tracking_anchor(cls, text: str) -> bool:
        clean = (text or "").lower()
        if not clean:
            return False
        if cls._extract_order_id(clean) or cls._extract_user_id(clean):
            return True
        order_words = any(k in clean for k in ["siparis", "sipariş", "kargo", "teslimat", "order"])
        tracking_words = any(k in clean for k in ["nerede", "durum", "status", "takip", "teslim", "tracking"])
        return order_words and tracking_words

    def _is_order_tracking_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False

        keywords = getattr(self, "order_intent_keywords", [])
        explicit = any(k in text for k in keywords)
        if explicit:
            return True
        has_anchor = self._has_order_tracking_anchor(text)
        if has_anchor:
            return True
        has_order_token = any(k in text for k in ["siparis", "sipariş", "kargo", "teslimat", "order"])
        if not has_order_token:
            return False
        if len(text.strip()) < 12:
            return False
        if not bool(getattr(self, "semantic_intent_classifier_enabled", False)):
            return False
        intent, score = self._classify_intent(text)
        threshold = float(getattr(self, "intent_similarity_threshold", 0.54))
        return intent == "order_tracking" and score >= threshold

    def _is_domain_related(self, user_message: str) -> bool:
        text = (user_message or "").lower().strip()
        if not text:
            return False
        domain_keywords = getattr(self, "domain_keywords", [])
        if any(k in text for k in domain_keywords):
            return True
        if self._is_product_or_fashion_intent(text) or self._has_ops_risk_intent(text) or self._has_order_tracking_anchor(text):
            return True
        if len(text) < 16:
            return False
        intent, score = self._classify_intent(text)
        threshold = float(getattr(self, "intent_similarity_threshold", 0.54))
        return intent in {"in_scope_ops", "order_tracking"} and score >= threshold

    def _should_apply_semantic_guardrail(self, user_message: str) -> bool:
        text = (user_message or "").lower().strip()
        if not text:
            return False
        if not bool(getattr(self, "semantic_intent_classifier_enabled", False)):
            return False
        if len(text) < 18:
            return False
        if self._is_product_or_fashion_intent(text):
            return False
        if self._has_order_tracking_anchor(text) or self._has_ops_risk_intent(text):
            return False
        if self._is_smalltalk_intent(text):
            return False
        return True

    @staticmethod
    def _normalize_source_mode(source_mode: str | None) -> str:
        value = str(source_mode or "all").strip().lower()
        if value not in {"all", "thelook_only", "olist_only"}:
            return "all"
        return value

    def _has_ops_risk_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return any(k in text for k in self.ops_risk_keywords)

    def _is_thelook_priority_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        if any(k in text for k in self.thelook_priority_keywords):
            return True
        return self._is_product_or_fashion_intent(text)

    def _is_product_or_fashion_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        has_fashion_term = any(k in text for k in self.fashion_keywords)
        has_reco_term = any(k in text for k in self.product_reco_keywords)
        has_top_seller_phrase = any(
            k in text
            for k in [
                "en çok satan",
                "en cok satan",
                "en çok satılan",
                "en cok satilan",
                "best seller",
                "top seller",
                "satan ürün",
                "satan urun",
                "cok satan",
                "çok satan",
            ]
        )
        has_product_term = any(
            k in text
            for k in [
                "urun",
                "ürün",
                "kategori",
                "model",
                "fiyat",
                "marka",
                "beden",
                "satilan",
                "satılan",
                "satan",
                "satış",
                "satis",
            ]
        )
        has_display_verb = any(
            k in text for k in ["goster", "göster", "listele", "sirala", "sırala", "ver", "söyle", "soyle", "anlat"]
        )
        return has_fashion_term or has_top_seller_phrase or ((has_reco_term or has_display_verb) and has_product_term)

    @staticmethod
    def _is_smalltalk_intent(user_message: str) -> bool:
        text = (user_message or "").strip().lower()
        if not text:
            return False
        if len(text) <= 2:
            return True
        smalltalk_terms = [
            "merhaba",
            "selam",
            "hey",
            "hi",
            "hello",
            "nasilsin",
            "nasılsın",
            "yardim",
            "yardım",
            "help",
            "tesekkur",
            "teşekkür",
            "thanks",
        ]
        return any(term in text for term in smalltalk_terms)

    @staticmethod
    def _is_top_seller_intent(user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return any(
            phrase in text
            for phrase in [
                "en çok satan",
                "en cok satan",
                "best seller",
                "top seller",
                "en çok satılan",
                "en cok satilan",
                "çok satan",
                "cok satan",
            ]
        )

    @staticmethod
    def _is_budget_intent(user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return any(
            phrase in text
            for phrase in [
                "butce",
                "bütçe",
                "budget",
                "uygun fiyat",
                "fiyat performans",
                "fiyat/performans",
                "ucuz",
                "affordable",
            ]
        )

    @staticmethod
    def _is_low_return_intent(user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return any(
            phrase in text
            for phrase in [
                "iade riski dusuk",
                "iade riski düşük",
                "iade orani dusuk",
                "iade oranı düşük",
                "dusuk iade",
                "düşük iade",
                "low return",
                "return rate low",
            ]
        )

    def _is_fast_catalog_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        return (
            self._is_top_seller_intent(text)
            or self._is_budget_intent(text)
            or self._is_low_return_intent(text)
        )

    def _is_outfit_intent(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if not text:
            return False
        if any(k in text for k in getattr(self, "outfit_keywords", [])):
            return True
        return (
            ("kombin" in text or "outfit" in text)
            and any(k in text for k in ["öner", "oner", "hazirla", "hazırla", "goster", "göster"])
        )

    def _detect_outfit_style(self, user_message: str) -> str:
        normalized = self._normalize_text_for_match(user_message)
        if not normalized:
            return "casual"
        scores: dict[str, int] = {k: 0 for k in self.OUTFIT_STYLE_TERMS}
        for style, terms in self.OUTFIT_STYLE_TERMS.items():
            for term in terms:
                if self._contains_term(normalized, term):
                    scores[style] += 1
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if ranked and ranked[0][1] > 0:
            return ranked[0][0]
        return "casual"

    def _detect_outfit_gender(self, user_message: str) -> str:
        normalized = self._normalize_text_for_match(user_message)
        if not normalized:
            return ""
        women_terms = ("kadin", "women", "woman", "female", "ladies")
        men_terms = ("erkek", "men", "man", "male")
        if any(self._contains_term(normalized, term) for term in women_terms):
            return "women"
        if any(self._contains_term(normalized, term) for term in men_terms):
            return "men"
        return ""

    def _row_matches_gender(self, row: dict[str, Any], target_gender: str) -> bool:
        if not target_gender:
            return True
        dep = self._normalize_text_for_match(str(row.get("department") or ""))
        if not dep:
            return True
        if target_gender == "women":
            return any(x in dep for x in ["women", "woman", "ladies", "female", "kadin"])
        if target_gender == "men":
            return any(x in dep for x in ["men", "man", "male", "erkek"])
        return True

    def _detect_outfit_season(self, user_message: str) -> str:
        normalized = self._normalize_text_for_match(user_message)
        if not normalized:
            return "all"
        season_scores = {"summer": 0, "winter": 0}
        for season, terms in self.OUTFIT_SEASON_TERMS.items():
            for term in terms:
                if self._contains_term(normalized, term):
                    season_scores[season] += 1
        if season_scores["summer"] == season_scores["winter"] == 0:
            return "all"
        return "summer" if season_scores["summer"] >= season_scores["winter"] else "winter"

    def _extract_row_colors(self, row: dict[str, Any]) -> set[str]:
        combined = self._normalize_text_for_match(
            " ".join(
                [
                    str(row.get("product_name") or ""),
                    str(row.get("category") or ""),
                    str(row.get("department") or ""),
                ]
            )
        )
        colors: set[str] = set()
        for color, terms in self.OUTFIT_COLOR_TERMS.items():
            if any(self._contains_term(combined, term) for term in terms):
                colors.add(color)
        return colors

    def _detect_outfit_palette(self, user_message: str) -> tuple[str, set[str]]:
        normalized = self._normalize_text_for_match(user_message)
        if not normalized:
            return "", set()

        explicit_colors: set[str] = set()
        for color, terms in self.OUTFIT_COLOR_TERMS.items():
            if any(self._contains_term(normalized, term) for term in terms):
                explicit_colors.add(color)

        palette_scores: dict[str, int] = {k: 0 for k in self.OUTFIT_PALETTE_TERMS}
        for palette, terms in self.OUTFIT_PALETTE_TERMS.items():
            for term in terms:
                if self._contains_term(normalized, term):
                    palette_scores[palette] += 1
        palette = ""
        ranked = sorted(palette_scores.items(), key=lambda x: x[1], reverse=True)
        if ranked and ranked[0][1] > 0:
            palette = ranked[0][0]
        return palette, explicit_colors

    def _row_matches_season(self, row: dict[str, Any], season: str) -> bool:
        if season == "all":
            return True
        combined = self._normalize_text_for_match(
            " ".join(
                [
                    str(row.get("category") or ""),
                    str(row.get("product_name") or ""),
                    str(row.get("department") or ""),
                ]
            )
        )
        if not combined:
            return True
        terms = self.OUTFIT_SEASON_PRODUCT_TERMS.get(season) or ()
        if any(self._contains_term(combined, term) for term in terms):
            return True
        # Allow always-seasonal items to pass.
        if any(self._contains_term(combined, term) for term in ["jeans", "pants", "sneaker", "shoe", "shoes"]):
            return True
        return False

    def _row_matches_palette(self, row: dict[str, Any], palette: str, explicit_colors: set[str]) -> bool:
        row_colors = self._extract_row_colors(row)
        if explicit_colors:
            return bool(row_colors & explicit_colors)
        if not palette:
            return True
        palette_colors = set(self.OUTFIT_PALETTE_COLORS.get(palette) or ())
        if not palette_colors:
            return True
        if not row_colors:
            return False
        return bool(row_colors & palette_colors)

    def _outfit_component(self, row: dict[str, Any]) -> str:
        combined = self._normalize_text_for_match(
            " ".join(
                [
                    str(row.get("category") or ""),
                    str(row.get("product_name") or ""),
                    str(row.get("department") or ""),
                ]
            )
        )
        if not combined:
            return ""
        if any(x in combined for x in ["underwear", "bralette", "bra", "brief", "boxer", "sock", "socks", "corap"]):
            return ""
        for component in ["shoes", "bottom", "top"]:
            for term in self.OUTFIT_COMPONENT_TERMS.get(component, ()):
                if self._contains_term(combined, term):
                    return component
        return ""

    def _row_matches_style(self, row: dict[str, Any], style: str) -> bool:
        if style == "casual":
            return True
        combined = self._normalize_text_for_match(
            " ".join(
                [
                    str(row.get("category") or ""),
                    str(row.get("product_name") or ""),
                    str(row.get("department") or ""),
                ]
            )
        )
        if not combined:
            return False
        sport_terms = ("sport", "athletic", "active", "running", "training", "sneaker", "jogger", "hoodie")
        formal_terms = ("formal", "office", "blazer", "trouser", "loafer", "heel", "classic", "suit")
        if style == "sport":
            return any(self._contains_term(combined, term) for term in sport_terms)
        if style == "formal":
            return any(self._contains_term(combined, term) for term in formal_terms)
        return True

    def _row_score(
        self,
        row: dict[str, Any],
        style: str,
        season: str = "all",
        palette: str = "",
        explicit_colors: set[str] | None = None,
    ) -> float:
        sold = float(row.get("sold_items") or 0.0)
        revenue = float(row.get("gross_revenue") or 0.0)
        return_rate = float(row.get("return_rate") or 0.0)
        score = (sold * 2.0) + (revenue / 100.0) - (return_rate * 100.0)
        if self._row_matches_style(row, style):
            score += 25.0
        if self._row_matches_season(row, season):
            score += 18.0
        if self._row_matches_palette(row, palette, explicit_colors or set()):
            score += 16.0
        return score

    def _build_outfit_answer(self, user_message: str, source_mode: str) -> tuple[str, list[str], list[dict[str, Any]]]:
        if source_mode == "olist_only":
            answer = (
                "Kısa Özet: Kombin önerisi TheLook ürün verisi gerektirir.\n\n"
                "Öneriler:\n"
                "1) Kaynak modunu 'Sadece TheLook' veya 'Tümü' yap.\n"
                "2) Stil belirt (spor/casual/formal) ve tekrar dene.\n\n"
                "Gerekçe:\n"
                "- Olist tarafında kombin için yeterli ürün detay alanı bulunmuyor."
            )
            return answer, [], []

        products = self._get_cached_thelook_top_products(limit=220)
        if products.empty:
            return self.denial_response, [], []

        rows = products.to_dict(orient="records")
        target_gender = self._detect_outfit_gender(user_message)
        if target_gender:
            gender_filtered = [row for row in rows if self._row_matches_gender(row, target_gender)]
            if gender_filtered:
                rows = gender_filtered

        style = self._detect_outfit_style(user_message)
        season = self._detect_outfit_season(user_message)
        palette, explicit_colors = self._detect_outfit_palette(user_message)
        style_filtered = [row for row in rows if self._row_matches_style(row, style)]
        if style_filtered:
            rows = style_filtered
        season_filtered = [row for row in rows if self._row_matches_season(row, season)]
        if season != "all" and season_filtered:
            rows = season_filtered

        component_pool: dict[str, list[dict[str, Any]]] = {"top": [], "bottom": [], "shoes": []}
        for row in rows:
            component = self._outfit_component(row)
            if component in component_pool:
                component_pool[component].append(row)

        if season != "all":
            for component in ["top", "bottom", "shoes"]:
                filtered = [row for row in component_pool[component] if self._row_matches_season(row, season)]
                if filtered:
                    component_pool[component] = filtered

        if palette or explicit_colors:
            for component in ["top", "bottom", "shoes"]:
                filtered = [
                    row
                    for row in component_pool[component]
                    if self._row_matches_palette(row, palette, explicit_colors)
                ]
                if filtered:
                    component_pool[component] = filtered

        # If strict style/gender filtering emptied a component, backfill from original table.
        if any(not component_pool[key] for key in ["top", "bottom", "shoes"]):
            fallback_rows = products.to_dict(orient="records")
            if target_gender:
                fallback_rows = [row for row in fallback_rows if self._row_matches_gender(row, target_gender)] or fallback_rows
            for row in fallback_rows:
                component = self._outfit_component(row)
                if component in component_pool and not component_pool[component]:
                    component_pool[component].append(row)

        selected: dict[str, dict[str, Any]] = {}
        used_titles: set[str] = set()
        for component in ["top", "bottom", "shoes"]:
            ranked = sorted(
                component_pool.get(component, []),
                key=lambda row: self._row_score(
                    row,
                    style=style,
                    season=season,
                    palette=palette,
                    explicit_colors=explicit_colors,
                ),
                reverse=True,
            )
            for row in ranked:
                title_key = str(row.get("product_name") or "").strip().lower()
                if not title_key or title_key in used_titles:
                    continue
                selected[component] = row
                used_titles.add(title_key)
                break

        style_tr = {"sport": "Spor", "casual": "Casual", "formal": "Formal"}.get(style, "Casual")
        season_tr = {"summer": "Yazlık", "winter": "Kışlık", "all": "Mevsim bağımsız"}.get(season, "Mevsim bağımsız")
        palette_tr_map = {
            "neutral": "Nötr palet",
            "earth": "Toprak tonları",
            "pastel": "Pastel palet",
            "vibrant": "Canlı renk paleti",
        }
        if explicit_colors:
            palette_label = ", ".join(sorted(explicit_colors))
            palette_tr = f"Renk odağı: {palette_label}"
        else:
            palette_tr = palette_tr_map.get(palette, "Palet serbest")
        missing = [component for component in ["top", "bottom", "shoes"] if component not in selected]
        if missing:
            missing_tr = {"top": "üst", "bottom": "alt", "shoes": "ayakkabı"}
            missing_labels = ", ".join(missing_tr.get(c, c) for c in missing)
            answer = (
                f"Kısa Özet: {style_tr} tarzında ({season_tr}, {palette_tr}) kombin oluşturuldu ancak {missing_labels} için güvenilir eşleşme bulunamadı.\n\n"
                "Öneriler:\n"
                "1) Stil ve bütçe bilgisini biraz genişletip tekrar deneyin.\n"
                "2) Mevsim veya palet filtresini esnetip yeniden deneyin.\n"
                "3) Kaynak modunu 'Tümü' seçip alternatif ürün kapsamını artırın.\n\n"
                "Gerekçe:\n"
                "- Kombin için üst+alt+ayakkabı üçlüsü hedeflenir, eksik bileşenlerde yanlış kategori önermek engellenir."
            )
        else:
            top = selected["top"]
            bottom = selected["bottom"]
            shoes = selected["shoes"]
            answer = (
                f"Kısa Özet: {style_tr} tarzında baştan aşağı kombin önerisi hazırlandı ({season_tr}, {palette_tr}).\n\n"
                "Kombin Önerisi:\n"
                f"1) Üst: {top.get('product_name')} ({top.get('category')}) | Fiyat: {float(top.get('avg_sale_price') or 0.0):.2f}\n"
                f"2) Alt: {bottom.get('product_name')} ({bottom.get('category')}) | Fiyat: {float(bottom.get('avg_sale_price') or 0.0):.2f}\n"
                f"3) Ayakkabı: {shoes.get('product_name')} ({shoes.get('category')}) | Fiyat: {float(shoes.get('avg_sale_price') or 0.0):.2f}\n\n"
                "Gerekçe:\n"
                "- Üst + alt + ayakkabı eşleşmesi stil uyumuna göre seçildi.\n"
                "- Mevsim ve palet sinyalleri skorlamaya dahil edildi.\n"
                "- Satış gücü yüksek ve iade oranı görece düşük ürünler önceliklendirildi.\n"
                "- Aynı tarz çizgisi korunarak baştan aşağı giyim hedeflendi."
            )

        contexts: list[dict[str, Any]] = []
        sources: list[str] = []
        for idx, component in enumerate(["top", "bottom", "shoes"], start=1):
            row = selected.get(component)
            if not row:
                continue
            title = str(row.get("product_name") or f"Outfit {component}")
            sold_items = float(row.get("sold_items") or 0.0)
            avg_sale_price = float(row.get("avg_sale_price") or 0.0)
            return_rate = float(row.get("return_rate") or 0.0)
            sources.append(f"thelook_product::{title}")
            contexts.append(
                {
                    "doc_id": f"thelook_outfit_{component}_{idx}",
                    "title": title,
                    "source_dataset": "thelook",
                    "similarity": max(0.55, 0.95 - (idx * 0.08)),
                    "content": (
                        f"component: {component}. category: {row.get('category')}. "
                        f"avg sale price: {avg_sale_price:.2f}. sold items: {sold_items:.0f}. "
                        f"return rate: {return_rate:.3f}. style: {style}. season: {season}. palette: {palette or 'free'}."
                    ),
                }
            )
        return answer, sources[:5], contexts

    def _fallback_catalog_answer(
        self,
        user_message: str,
        source_mode: str,
    ) -> tuple[str, list[str], list[dict[str, Any]]]:
        text = (user_message or "").lower()
        is_top_seller = self._is_top_seller_intent(text)
        is_budget = self._is_budget_intent(text)
        is_low_return = self._is_low_return_intent(text)
        requested_groups = self._extract_requested_product_groups(user_message)

        if source_mode == "olist_only":
            categories = self.bq.get_business_top_categories(limit=8)
            if categories.empty:
                return (self.denial_response, [], [])
            cat = categories.copy().head(3)
            if is_top_seller and not cat.empty:
                lead = cat.iloc[0]
                summary = (
                    "Kısa Özet: Olist verisine göre en güçlü kategori "
                    f"'{lead.get('category')}' (satış: {int(lead.get('sold_items') or 0):,})."
                )
            else:
                summary = "Kısa Özet: Olist verisinden en güçlü kategorileri çıkardım."
            lines = [summary, "", "Öneriler:"]
            for idx, row in cat.iterrows():
                lines.append(
                    f"{len(lines)-2}. {row.get('category')}: "
                    f"ortalama fiyat {float(row.get('avg_price') or 0.0):.2f}, "
                    f"ortalama kargo {float(row.get('avg_freight') or 0.0):.2f}, "
                    f"satış {int(row.get('sold_items') or 0):,}."
                )
            lines.extend(
                [
                    "",
                    "Gerekçe:",
                    "- Bu yanıt RAG bağlamı zayıf kaldığında tablo-özet fallback'i ile üretilir.",
                    "- Kategori metrikleri satış hacmi ve gelir önceliğine göre sıralanır.",
                ]
            )
            sources = [f"olist_category::{str(c)}" for c in cat.get("category", pd.Series(dtype=str)).tolist()[:3]]
            contexts = []
            for idx, row in cat.reset_index(drop=True).iterrows():
                category = str(row.get("category") or "Kategori")
                sold_items = float(row.get("sold_items") or 0.0)
                avg_price = float(row.get("avg_price") or 0.0)
                avg_freight = float(row.get("avg_freight") or 0.0)
                contexts.append(
                    {
                        "doc_id": f"olist_category_{idx+1}",
                        "title": category,
                        "source_dataset": "olist",
                        "similarity": max(0.25, 0.9 - (idx * 0.1)),
                        "content": (
                            f"category: {category}. avg price: {avg_price:.2f}. "
                            f"avg freight: {avg_freight:.2f}. sold items: {sold_items:.0f}."
                        ),
                    }
                )
            return ("\n".join(lines), sources, contexts)

        products = self._get_cached_thelook_top_products(limit=180)
        if products.empty:
            return (self.denial_response, [], [])

        approximation_note = ""
        if requested_groups:
            rows = products.to_dict(orient="records")
            matched_rows = [row for row in rows if self._product_row_matches_groups(row, requested_groups)]
            if matched_rows:
                products = pd.DataFrame(matched_rows)
            else:
                approximate_groups: list[str] = []
                if "sneaker" in requested_groups:
                    approximate_groups.append("footwear")
                if "footwear" in requested_groups:
                    approximate_groups.append("sneaker")

                approximate_rows = [row for row in rows if self._product_row_matches_groups(row, approximate_groups)]
                if approximate_rows:
                    products = pd.DataFrame(approximate_rows)
                    approximation_note = (
                        "İstenen ürün tipi birebir bulunamadığında yalnızca yakın kategori (ayakkabı) ile güvenli genişletme uygulandı."
                    )
                else:
                    labels = [self.PRODUCT_GROUP_LABELS.get(group, group) for group in requested_groups[:2]]
                    requested_label = ", ".join(labels)
                    answer = (
                        "Kısa Özet: İstenen ürün tipi için TheLook içinde güvenilir eşleşme bulunamadı.\n\n"
                        "Öneriler:\n"
                        f"1) İstenen ürün tipi: {requested_label}.\n"
                        "2) Daha geniş bir ifade kullanın (ör. sneaker yerine ayakkabı).\n"
                        "3) Kaynak modunu 'Tümü' ile yeniden deneyin.\n\n"
                        "Gerekçe:\n"
                        "- Bu sorguda yanlış kategori önermek yerine güvenli yanıt politikası uygulandı."
                    )
                    return (answer, [], [])

        ranked = products.copy()
        for col in ["sold_items", "gross_revenue", "avg_sale_price", "return_rate"]:
            if col in ranked.columns:
                ranked[col] = pd.to_numeric(ranked[col], errors="coerce").fillna(0.0)
            else:
                ranked[col] = 0.0
        if is_low_return:
            ranked = ranked.sort_values(
                ["return_rate", "sold_items", "avg_sale_price"],
                ascending=[True, False, True],
            )
        elif is_budget:
            ranked = ranked.sort_values(
                ["avg_sale_price", "return_rate", "sold_items"],
                ascending=[True, True, False],
            )
        elif is_top_seller:
            ranked = ranked.sort_values(
                ["sold_items", "gross_revenue", "return_rate"],
                ascending=[False, False, True],
            )
        else:
            ranked = ranked.sort_values(
                ["sold_items", "gross_revenue", "return_rate"],
                ascending=[False, False, True],
            )

        top = ranked.head(5)
        if is_top_seller and not top.empty:
            lead = top.iloc[0]
            summary = (
                "Kısa Özet: TheLook verisine göre en çok satan ürün "
                f"'{lead.get('product_name')}' "
                f"(marka: {lead.get('brand')}, satış: {int(lead.get('sold_items') or 0):,})."
            )
        elif is_budget and not top.empty:
            lead = top.iloc[0]
            summary = (
                "Kısa Özet: Bütçe dostu odağa göre düşük fiyatlı ve güvenilir ürünleri öne çıkardım "
                f"(ilk aday: {lead.get('product_name')}, ort. fiyat: {float(lead.get('avg_sale_price') or 0.0):.2f})."
            )
        elif is_low_return and not top.empty:
            lead = top.iloc[0]
            summary = (
                "Kısa Özet: Düşük iade riski odağıyla ürünleri sıraladım "
                f"(ilk aday iade oranı: %{float(lead.get('return_rate') or 0.0) * 100:.1f})."
            )
        else:
            summary = "Kısa Özet: TheLook verisindeki güçlü ürünlerden kısa bir öneri listesi çıkardım."

        lines = [summary, "", "Öneriler:"]
        for idx, row in top.head(3).iterrows():
            lines.append(
                f"{len(lines)-2}. {row.get('product_name')} "
                f"(Marka: {row.get('brand')}) - Ortalama satış fiyatı "
                f"{float(row.get('avg_sale_price') or 0.0):.2f}, "
                f"satış adedi {int(row.get('sold_items') or 0):,}, "
                f"iade oranı %{float(row.get('return_rate') or 0.0) * 100:.1f}."
            )
        lines.extend(
            [
                "",
                "Gerekçe:",
                "- Bu yanıt, anlık retrieval bağlamı yetersiz kaldığında güvenli katalog fallback'i ile üretildi.",
                "- Ürünler satış gücü, gelir ve iade oranı dengesiyle seçildi.",
            ]
        )
        if approximation_note:
            lines.append(f"- {approximation_note}")
        sources = [f"thelook_product::{str(p)}" for p in top.get("product_name", pd.Series(dtype=str)).tolist()[:3]]
        contexts = []
        for idx, row in top.reset_index(drop=True).iterrows():
            title = str(row.get("product_name") or f"TheLook ürün {idx+1}")
            sold_items = float(row.get("sold_items") or 0.0)
            avg_sale_price = float(row.get("avg_sale_price") or 0.0)
            contexts.append(
                {
                    "doc_id": f"thelook_catalog_{idx+1}",
                    "title": title,
                    "source_dataset": "thelook",
                    "similarity": max(0.30, 0.95 - (idx * 0.1)),
                    "content": (
                        f"title: {title}. average sale price: {avg_sale_price:.2f}. "
                        f"sold items: {sold_items:.0f}."
                    ),
                }
            )
        return ("\n".join(lines), sources, contexts)

    def _should_call_llm_translation(self, text: str, hints: list[str]) -> bool:
        if not bool(getattr(self, "enable_llm_query_translation", False)):
            return False
        if not bool(getattr(self, "translation_skip_for_simple_intent", True)):
            return True
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return False
        if self._is_fast_catalog_intent(cleaned) or self._is_outfit_intent(cleaned):
            return False
        if len(cleaned) < 8:
            return False
        min_chars = int(getattr(self, "translation_min_chars_for_llm", 42))
        has_product_group = bool(self._extract_requested_product_groups(cleaned))
        if len(cleaned) < min_chars and not hints and not has_product_group:
            return False
        return True

    @staticmethod
    def _dedupe_preserve_order(values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for value in values:
            key = str(value or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(key)
        return deduped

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
    def _extract_requested_product_groups(cls, user_message: str) -> list[str]:
        normalized_text = cls._normalize_text_for_match(user_message)
        if not normalized_text:
            return []
        groups: list[str] = []
        for group, terms in cls.PRODUCT_GROUP_TERMS.items():
            if any(cls._contains_term(normalized_text, term) for term in terms):
                groups.append(group)
        return cls._dedupe_preserve_order(groups)

    @classmethod
    def _product_row_matches_groups(cls, row: dict[str, Any], groups: list[str]) -> bool:
        if not groups:
            return True
        combined = cls._normalize_text_for_match(
            " ".join(
                [
                    str(row.get("product_name") or ""),
                    str(row.get("brand") or ""),
                    str(row.get("department") or ""),
                    str(row.get("category") or ""),
                ]
            )
        )
        if not combined:
            return False
        for group in groups:
            terms = cls.PRODUCT_GROUP_TERMS.get(group) or ()
            if any(cls._contains_term(combined, term) for term in terms):
                return True
        return False

    def _collect_translation_hints(self, user_message: str) -> list[str]:
        text = str(user_message or "").lower()
        if not text:
            return []

        hints: list[str] = []
        for phrase, hint in self.translation_phrase_hints.items():
            if phrase and phrase in text:
                hints.append(hint)

        for token, hint in self.translation_token_hints.items():
            if not token:
                continue
            if re.search(rf"\b{re.escape(token)}\b", text):
                hints.append(hint)

        return self._dedupe_preserve_order(hints)

    @staticmethod
    def _parse_json_payload(raw_text: str) -> dict[str, Any]:
        text = str(raw_text or "").strip()
        if not text:
            return {}
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                cleaned = part.strip()
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
                if cleaned.startswith("{") and cleaned.endswith("}"):
                    try:
                        loaded = json.loads(cleaned)
                        if isinstance(loaded, dict):
                            return loaded
                    except Exception:
                        continue
        if text.startswith("{") and text.endswith("}"):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, dict):
                    return loaded
            except Exception:
                return {}
        return {}

    def _get_cached_thelook_top_products(self, limit: int) -> pd.DataFrame:
        safe_limit = int(max(1, limit))
        now = time.time()
        cache_store = getattr(self, "_thelook_catalog_cache", None)
        if not isinstance(cache_store, dict):
            cache_store = {}
            self._thelook_catalog_cache = cache_store
        cache_ttl = int(getattr(self, "catalog_cache_ttl_seconds", 600))
        cached = cache_store.get(safe_limit)
        if cached and now - cached[0] <= cache_ttl:
            return cached[1].copy()

        df = self.bq.get_thelook_top_products(limit=safe_limit)
        cache_store[safe_limit] = (now, df.copy())
        if len(cache_store) > 6:
            oldest_key = min(cache_store.keys(), key=lambda k: cache_store[k][0])
            cache_store.pop(oldest_key, None)
        return df.copy()

    def _translate_query_with_llm(self, user_message: str, hints: list[str]) -> tuple[str, dict[str, Any]]:
        if not bool(getattr(self, "enable_llm_query_translation", False)):
            return "", {
                "llm_translation_applied": False,
                "translation_model": None,
            }

        translation_model = getattr(self, "translation_model", None)
        if translation_model is None:
            return "", {
                "llm_translation_applied": False,
                "translation_model": None,
            }

        text = " ".join(str(user_message or "").split())
        if not text:
            return "", {
                "llm_translation_applied": False,
                "translation_model": None,
            }

        safe_text = text[: int(getattr(self, "translation_max_chars", 280))]
        hint_line = ", ".join(hints[:10]) if hints else "-"
        prompt = (
            "Translate and normalize this Turkish e-commerce product query for retrieval.\n"
            "Rules:\n"
            "- Keep requested product type exact (example: sneaker must stay sneaker/running shoes).\n"
            "- Do not broaden to unrelated categories.\n"
            "- Keep price/performance intent if present.\n"
            "- Return strict JSON only with keys: english_query, intent_label, requested_terms.\n"
            "- intent_label must be one of: product_search, top_seller, ops_analytics.\n\n"
            f"USER_QUERY: {safe_text}\n"
            f"HEURISTIC_HINTS: {hint_line}\n"
        )
        try:
            throttle_requests(self.max_requests_per_minute)
            response = translation_model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": int(getattr(self, "translation_max_tokens", 120)),
                    "temperature": 0.0,
                },
                request_options={"timeout": float(max(1, getattr(self, "translation_timeout_seconds", 8)))},
            )
            payload = self._parse_json_payload(getattr(response, "text", ""))
            english_query = str(payload.get("english_query") or "").strip()
            requested_terms = payload.get("requested_terms") or []
            if not isinstance(requested_terms, list):
                requested_terms = []
            requested_terms = [
                str(term).strip().lower()
                for term in requested_terms
                if str(term).strip()
            ][:8]
            if not english_query:
                return "", {
                    "llm_translation_applied": False,
                    "translation_model": self.translation_model_name,
                    "translation_error": "empty_translation",
                }
            return english_query, {
                "llm_translation_applied": True,
                "translation_model": self.translation_model_name,
                "intent_label": str(payload.get("intent_label") or "").strip().lower(),
                "requested_terms": requested_terms,
            }
        except Exception:
            return "", {
                "llm_translation_applied": False,
                "translation_model": self.translation_model_name,
                "translation_error": "model_unavailable",
            }

    def _enrich_query_for_retrieval(self, user_message: str) -> tuple[str, dict[str, Any]]:
        text = " ".join(str(user_message or "").split())
        if not text:
            return "", {"translation_applied": False, "translation_hints": []}

        if not self.enable_retrieval_query_enrichment:
            return text, {"translation_applied": False, "translation_hints": []}

        if not self._is_product_or_fashion_intent(text):
            return text, {"translation_applied": False, "translation_hints": []}

        cache_key = text.lower()
        now = time.time()
        query_cache = getattr(self, "_query_enrichment_cache", None)
        if not isinstance(query_cache, dict):
            query_cache = {}
            self._query_enrichment_cache = query_cache
        query_cache_ttl = int(getattr(self, "query_enrichment_cache_ttl_seconds", 1800))
        cached = query_cache.get(cache_key)
        if cached and now - cached[0] <= query_cache_ttl:
            cached_query, cached_meta = cached[1]
            return cached_query, dict(cached_meta)

        hints = self._collect_translation_hints(text)
        if self._should_call_llm_translation(text, hints):
            translated_query, llm_meta = self._translate_query_with_llm(text, hints)
        else:
            translated_query = ""
            llm_meta = {
                "llm_translation_applied": False,
                "translation_model": None,
                "translation_error": "skipped_fast_path",
            }

        hint_line = ", ".join(hints[:10]) if hints else ""
        enriched_parts = [text]
        if translated_query:
            enriched_parts.append(f"ENGLISH_QUERY: {translated_query}")
        if hint_line:
            enriched_parts.append(f"ENGLISH_RETRIEVAL_HINTS: {hint_line}")
        enriched = "\n".join(enriched_parts)

        translation_applied = bool(hints or translated_query)
        meta: dict[str, Any] = {
            "translation_applied": translation_applied,
            "translation_hints": hints[:10],
            "query_language": "tr_or_mixed",
            "llm_translation_applied": bool(llm_meta.get("llm_translation_applied")),
            "translation_model": llm_meta.get("translation_model"),
        }
        if translated_query:
            meta["translated_query"] = translated_query
        if llm_meta.get("intent_label"):
            meta["translation_intent_label"] = llm_meta.get("intent_label")
        if llm_meta.get("requested_terms"):
            meta["translation_requested_terms"] = llm_meta.get("requested_terms")
        if llm_meta.get("translation_error"):
            meta["translation_error"] = llm_meta.get("translation_error")

        query_cache[cache_key] = (now, (enriched, dict(meta)))
        if len(query_cache) > 512:
            oldest_key = min(query_cache.keys(), key=lambda k: query_cache[k][0])
            query_cache.pop(oldest_key, None)
        return enriched, {**meta}

    def _resolve_source_mode(self, user_message: str, requested_mode: str | None) -> str:
        mode = self._normalize_source_mode(requested_mode)
        if mode in {"thelook_only", "olist_only"}:
            return mode
        if self._is_thelook_priority_intent(user_message) and not self._has_ops_risk_intent(user_message):
            return "thelook_only"
        return "all"

    @staticmethod
    def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = 0.0
        n1 = 0.0
        n2 = 0.0
        for a, b in zip(v1, v2):
            dot += a * b
            n1 += a * a
            n2 += b * b
        if n1 <= 0.0 or n2 <= 0.0:
            return 0.0
        return dot / (math.sqrt(n1) * math.sqrt(n2))

    @staticmethod
    def _mean_vector(vectors: list[list[float]]) -> list[float]:
        if not vectors:
            return []
        length = len(vectors[0])
        sums = [0.0] * length
        for vec in vectors:
            if len(vec) != length:
                continue
            for i, value in enumerate(vec):
                sums[i] += float(value)
        denom = max(1, len(vectors))
        return [s / denom for s in sums]

    def _embed_text(self, text: str) -> list[float]:
        model = getattr(self, "_intent_embedding_model", None)
        if not model:
            return []
        throttle_requests(self.max_requests_per_minute)
        emb = model.get_embeddings([text])[0]
        return [float(v) for v in emb.values]

    def _init_intent_centroids(self) -> None:
        if not getattr(self, "_intent_embedding_model", None):
            return
        centroids: dict[str, list[float]] = {}
        for intent, samples in self._intent_exemplars.items():
            vectors: list[list[float]] = []
            for text in samples:
                try:
                    vectors.append(self._embed_text(text))
                except Exception:
                    continue
            if vectors:
                centroids[intent] = self._mean_vector(vectors)
        self._intent_centroids = centroids

    def _classify_intent(self, text: str) -> tuple[str, float]:
        clean = (text or "").strip().lower()
        if not clean:
            return "in_scope_ops", 0.0
        now = time.time()
        intent_cache = getattr(self, "_intent_cache", {})
        cache_ttl = int(getattr(self, "intent_cache_ttl_seconds", 900))
        cached = intent_cache.get(clean)
        if cached and now - cached[0] <= cache_ttl:
            return cached[1]

        if (
            not bool(getattr(self, "semantic_intent_classifier_enabled", False))
            or not getattr(self, "_intent_embedding_model", None)
            or not getattr(self, "_intent_centroids", {})
        ):
            result = ("in_scope_ops", 0.0)
            intent_cache[clean] = (now, result)
            self._intent_cache = intent_cache
            return result

        try:
            vector = self._embed_text(clean)
            best_intent = "in_scope_ops"
            best_score = -1.0
            for intent in self.INTENT_TYPES:
                centroid = (getattr(self, "_intent_centroids", {}) or {}).get(intent) or []
                score = self._cosine_similarity(vector, centroid)
                if score > best_score:
                    best_score = score
                    best_intent = intent
            result = (best_intent, float(best_score))
        except Exception:
            result = ("in_scope_ops", 0.0)

        intent_cache[clean] = (now, result)
        if len(intent_cache) > 512:
            oldest_key = min(intent_cache.keys(), key=lambda k: intent_cache[k][0])
            intent_cache.pop(oldest_key, None)
        self._intent_cache = intent_cache
        return result

    @classmethod
    def _extract_order_id(cls, user_message: str) -> str | None:
        text = (user_message or "").strip()
        for pattern in cls.ORDER_ID_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(1)
        return None

    @classmethod
    def _extract_user_id(cls, user_message: str) -> str | None:
        text = (user_message or "").strip()
        match = cls.USER_ID_PATTERN.search(text)
        if not match:
            return None
        return match.group(1)

    @staticmethod
    def _is_valid_answer(text: str) -> bool:
        return bool(text and len(text.strip()) >= 20)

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
                    request_options={"timeout": float(max(1, getattr(self, "timeout_seconds", 18)))},
                )
                candidate = (response.text or "").strip()
                if self._is_valid_answer(candidate):
                    record_request_event(
                        success=True,
                        retries=max(0, attempt - 1),
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        timed_out=False,
                    )
                    return candidate
            except Exception as exc:
                last_error = exc
                if attempt >= self.retry_attempts:
                    break
                time.sleep(self.retry_backoff * attempt)
        if last_error:
            error_text = str(last_error).lower()
            is_timeout = ("timeout" in error_text) or ("deadline" in error_text)
            record_request_event(
                success=False,
                retries=max(0, self.retry_attempts - 1),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                timed_out=is_timeout,
            )
            raise last_error
        record_request_event(
            success=False,
            retries=max(0, self.retry_attempts - 1),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            timed_out=False,
        )
        return ""

    @staticmethod
    def _build_order_context(rows: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for idx, row in enumerate(rows, start=1):
            lines.append(
                (
                    f"[{idx}] source={row.get('source_table')} | order_id={row.get('order_id')} | "
                    f"user_id={row.get('user_id')} | status={row.get('order_status')} | "
                    f"created_at={row.get('created_at')} | shipped_at={row.get('shipped_at')} | "
                    f"delivered_at={row.get('delivered_at')} | eta={row.get('estimated_delivery_at')} | "
                    f"delay={row.get('predicted_or_simulated_delay_days')}"
                )
            )
        return "\n".join(lines)

    @staticmethod
    def _fallback_order_answer(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "Bu bilgiye sahip değilim."
        first = rows[0]
        status = first.get("order_status") or "bilinmiyor"
        return (
            f"Siparis durumunuz: {status}. "
            f"Order ID: {first.get('order_id')}. "
            "Daha detayli takip icin bu kaydi operasyon panelinde kontrol edebilirsiniz."
        )

    @staticmethod
    def _history_to_text(history: list[dict[str, Any]] | None) -> str:
        if not history:
            return ""
        lines: list[str] = []
        for msg in history[-OpsChatbotService.MAX_HISTORY_TURNS :]:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _extract_active_ids(history: list[dict[str, Any]] | None) -> tuple[str | None, str | None]:
        if not history:
            return None, None
        active_order_id: str | None = None
        active_user_id: str | None = None
        for msg in reversed(history):
            content = str(msg.get("content") or "")
            if not active_order_id:
                active_order_id = OpsChatbotService._extract_order_id(content)
            if not active_user_id:
                active_user_id = OpsChatbotService._extract_user_id(content)
            if active_order_id and active_user_id:
                break
        return active_order_id, active_user_id

    @staticmethod
    def _has_recent_product_context(history: list[dict[str, Any]] | None) -> bool:
        if not history:
            return False
        for msg in reversed(history[-8:]):
            if str(msg.get("role") or "") != "assistant":
                continue
            meta = msg.get("meta") or {}
            mode = str(meta.get("mode") or "").strip().lower()
            if mode in {"rag", "rag_fallback_catalog"}:
                return True
        return False

    @staticmethod
    def _is_referential_product_follow_up(user_message: str) -> bool:
        text = str(user_message or "").strip().lower()
        if not text:
            return False
        if any(
            phrase in text
            for phrase in [
                "bu ürün",
                "bu urun",
                "bu öneri",
                "bu oneri",
                "aynı öneri",
                "ayni oneri",
                "bu model",
                "renk",
                "beden",
                "kalıp",
                "kalip",
                "kumaş",
                "kumas",
                "materyal",
                "alternatif",
            ]
        ):
            return True
        # Short follow-up questions are likely contextual when topic lock is on.
        return len(text) <= 64 and any(x in text for x in ["nasıl", "nasil", "ne kadar", "hangisi"])

    def _answer_order_tracking(
        self,
        user_message: str,
        chat_history: list[dict[str, Any]] | None = None,
        active_context: dict[str, Any] | None = None,
        source_mode: str = "all",
    ) -> dict[str, Any]:
        active_context = active_context or {}
        order_id = self._extract_order_id(user_message) or active_context.get("order_id")
        user_id = self._extract_user_id(user_message) or active_context.get("user_id")
        if not order_id and not user_id:
            hist_order_id, hist_user_id = self._extract_active_ids(chat_history)
            order_id = order_id or hist_order_id
            user_id = user_id or hist_user_id
        if not order_id and not user_id:
            return {
                "mode": "order_tracking",
                "answer": (
                    "Siparis takibi icin order_id veya user_id paylasmaniz gerekiyor. "
                    "Ornek: 'Siparisim nerede? order_id: 4d7dc7fe...'"
                ),
                "contexts": [],
                "sources": [],
                "confidence": 0.0,
                "model": "policy-order-tracking",
                "source_mode": self._normalize_source_mode(source_mode),
                "security_warnings": self.security_warnings,
                "active_context": active_context or {"order_id": None, "user_id": None},
                "request_telemetry": get_request_telemetry(),
            }

        df = self.bq.get_order_tracking_context(order_id=order_id, user_id=user_id, limit=5)
        contexts = self._to_serializable_context(df)
        if not contexts:
            return {
                "mode": "order_tracking",
                "answer": (
                    "Bu bilgiye sahip değilim. Verilen siparis bilgisi ile kayit bulamadim. "
                    "Order ID veya user ID bilgisini tekrar kontrol edin."
                ),
                "contexts": [],
                "sources": [],
                "confidence": 0.0,
                "model": "policy-order-tracking",
                "source_mode": self._normalize_source_mode(source_mode),
                "security_warnings": self.security_warnings,
                "active_context": {"order_id": order_id, "user_id": user_id},
                "request_telemetry": get_request_telemetry(),
            }

        order_context = self._build_order_context(contexts)
        history_text = self._history_to_text(chat_history)
        prompt = (
            "ORDER_CONTEXT:\n"
            f"{order_context}\n\n"
            "SOHBET OZETI (son mesajlar):\n"
            f"{history_text or 'Yok'}\n\n"
            f"KULLANICI SORUSU:\n{user_message}\n\n"
            "Talimat:\n"
            "- Sadece ORDER_CONTEXT kullan.\n"
            "- Siparisin son durumunu kisa ve net acikla.\n"
            "- Tarih varsa belirt.\n"
            "- Emin olmadigin bilgiyi uydurma.\n"
            "- Son satirda 'Kaynaklar: [order_id listesi]' yaz."
        )

        try:
            answer = self._generate(prompt)
            if not self._is_valid_answer(answer):
                answer = self._fallback_order_answer(contexts)
        except Exception:
            answer = self._fallback_order_answer(contexts)

        sources = [str(c.get("order_id")) for c in contexts if c.get("order_id")]
        if "Kaynaklar:" not in answer and sources:
            answer = answer.strip() + f"\n\nKaynaklar: [{', '.join(sources[:5])}]"

        confidence = 0.9 if len(contexts) == 1 else 0.75
        return {
            "mode": "order_tracking",
            "answer": answer,
            "contexts": contexts,
            "sources": sources[:5],
            "confidence": confidence,
            "model": self.model_name,
            "source_mode": self._normalize_source_mode(source_mode),
            "security_warnings": self.security_warnings,
            "active_context": {"order_id": order_id, "user_id": user_id},
            "request_telemetry": get_request_telemetry(),
        }

    def chat(
        self,
        user_message: str,
        top_k: int = 5,
        chat_history: list[dict[str, Any]] | None = None,
        active_context: dict[str, Any] | None = None,
        topic_lock: bool = False,
        source_mode: str = "all",
        assistant_profile: str = "auto",
    ) -> dict[str, Any]:
        text = (user_message or "").strip()
        normalized_mode = self._normalize_source_mode(source_mode)
        normalized_profile = self._normalize_assistant_profile(assistant_profile)
        product_intent = self._is_product_or_fashion_intent(text)
        outfit_intent = self._is_outfit_intent(text)
        order_intent = self._is_order_tracking_intent(text)
        has_recent_product_ctx = self._has_recent_product_context(chat_history)
        referential_product_follow_up = self._is_referential_product_follow_up(text)
        if (
            bool(topic_lock)
            and not product_intent
            and not order_intent
            and referential_product_follow_up
            and has_recent_product_ctx
        ):
            product_intent = True
        allow_order_tracking = normalized_profile != "concierge"
        if not text:
            return {
                "mode": "empty",
                "answer": "Lutfen bir soru yazin.",
                "contexts": [],
                "sources": [],
                "confidence": 0.0,
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "active_context": active_context or {},
            }

        if self._is_out_of_scope(text):
            return {
                "mode": "guardrail",
                "answer": self.denial_response,
                "contexts": [],
                "sources": [],
                "confidence": 1.0,
                "model": "policy-guardrail",
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "security_warnings": self.security_warnings,
                "active_context": active_context or {},
                "request_telemetry": get_request_telemetry(),
            }

        semantic_intent, semantic_score = ("in_scope_ops", 0.0)
        if self._should_apply_semantic_guardrail(text):
            semantic_intent, semantic_score = self._classify_intent(text)
        if (
            semantic_intent == "out_of_scope"
            and semantic_score >= self.intent_similarity_threshold
            and not order_intent
            and not product_intent
        ):
            return {
                "mode": "guardrail",
                "answer": self.denial_response,
                "contexts": [],
                "sources": [],
                "confidence": 1.0,
                "model": "semantic-intent-guardrail",
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "security_warnings": self.security_warnings,
                "active_context": active_context or {},
                "request_telemetry": get_request_telemetry(),
            }

        if normalized_profile == "concierge" and not product_intent and not order_intent:
            if self._is_smalltalk_intent(text):
                return {
                    "mode": "concierge_smalltalk",
                    "answer": (
                        "Merhaba, AI Hub Concierge aktif. Ürün/moda odaklı sorularda yardımcı olabilirim.\n\n"
                        "Örnekler:\n"
                        "1) 'Kadın için fiyat/performans sneaker öner.'\n"
                        "2) 'Yazlık kombin öner.'\n"
                        "3) 'En çok satan ürünleri göster.'"
                    ),
                    "contexts": [],
                    "sources": [],
                    "confidence": 0.7,
                    "model": "policy-concierge-smalltalk",
                    "source_mode": normalized_mode,
                    "assistant_profile": normalized_profile,
                    "security_warnings": self.security_warnings,
                    "active_context": {"order_id": None, "user_id": None},
                    "request_telemetry": get_request_telemetry(),
                }
            if self._has_ops_risk_intent(text):
                return {
                    "mode": "concierge_scope",
                    "answer": (
                        "Bu soru operasyon/risk kapsamına giriyor. "
                        "Operasyon sekmesine geçersen sipariş, gecikme ve churn tarafını daha doğru analiz ederim."
                    ),
                    "contexts": [],
                    "sources": [],
                    "confidence": 0.78,
                    "model": "policy-concierge-scope",
                    "source_mode": normalized_mode,
                    "assistant_profile": normalized_profile,
                    "security_warnings": self.security_warnings,
                    "active_context": {"order_id": None, "user_id": None},
                    "request_telemetry": get_request_telemetry(),
                }
            return {
                "mode": "concierge_clarify",
                "answer": (
                    "Ürün/moda odaklı bir soru sorarsanız daha iyi yardımcı olabilirim.\n\n"
                    "Örnek sorgular:\n"
                    "1) 'Kadın için yazlık şort öner.'\n"
                    "2) 'Bütçe dostu sneaker öner.'\n"
                    "3) 'Kombin önerisini casual tarza göre çıkar.'"
                ),
                "contexts": [],
                "sources": [],
                "confidence": 0.65,
                "model": "policy-concierge-clarify",
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "security_warnings": self.security_warnings,
                "active_context": {"order_id": None, "user_id": None},
                "request_telemetry": get_request_telemetry(),
            }

        # Semantic-light guardrail: keep the assistant in dataset scope.
        if len(text) >= 16 and not order_intent and not product_intent and not self._is_domain_related(text):
            return {
                "mode": "guardrail",
                "answer": self.denial_response,
                "contexts": [],
                "sources": [],
                "confidence": 1.0,
                "model": "policy-guardrail",
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "security_warnings": self.security_warnings,
                "active_context": active_context or {},
                "request_telemetry": get_request_telemetry(),
            }

        if normalized_profile == "concierge" and (order_intent or self._has_ops_risk_intent(text)) and not product_intent:
            return {
                "mode": "concierge_scope",
                "answer": (
                    "Bu sekme ürün/moda concierge için ayrıldı. "
                    "Sipariş takibi ve operasyonel kayıtlar için Operasyon sekmesine geçebilirsiniz."
                ),
                "contexts": [],
                "sources": [],
                "confidence": 0.75,
                "model": "policy-concierge-scope",
                "source_mode": normalized_mode,
                "assistant_profile": normalized_profile,
                "security_warnings": self.security_warnings,
                "active_context": {"order_id": None, "user_id": None},
                "request_telemetry": get_request_telemetry(),
            }

        if outfit_intent:
            effective_source_mode = self._resolve_source_mode(
                user_message=text,
                requested_mode=normalized_mode,
            )
            explicit_mode = normalized_mode
            source_mode_reason = "manual_selection"
            if explicit_mode == "all" and effective_source_mode == "thelook_only":
                source_mode_reason = "intent_auto_thelook"
            elif explicit_mode == "all":
                source_mode_reason = "default_all"
            _, query_enrichment = self._enrich_query_for_retrieval(text)
            outfit_answer, outfit_sources, outfit_contexts = self._build_outfit_answer(
                user_message=text,
                source_mode=effective_source_mode,
            )
            return {
                "mode": "outfit_bundle",
                "answer": outfit_answer,
                "contexts": outfit_contexts,
                "sources": outfit_sources,
                "confidence": 0.82 if len(outfit_contexts) >= 3 else 0.58,
                "model": "rule-outfit-bundle",
                "source_mode": effective_source_mode,
                "assistant_profile": normalized_profile,
                "source_mode_reason": source_mode_reason,
                "query_enrichment": query_enrichment,
                "security_warnings": self.security_warnings,
                "active_context": {"order_id": None, "user_id": None},
                "request_telemetry": get_request_telemetry(),
            }

        referential_order_follow_up = any(
            p in text.lower()
            for p in ["bu siparis", "bu sipariş", "aynı sipariş", "o sipariş", "bu order", "same order"]
        )
        has_active_order_ctx = bool((active_context or {}).get("order_id") or (active_context or {}).get("user_id"))
        if allow_order_tracking and (not product_intent) and (order_intent or (referential_order_follow_up and has_active_order_ctx)):
            tracking_result = self._answer_order_tracking(
                text,
                chat_history=chat_history,
                active_context=active_context,
                source_mode=normalized_mode,
            )
            tracking_result["assistant_profile"] = normalized_profile
            return tracking_result

        if (
            normalized_profile == "concierge"
            and product_intent
            and bool(getattr(self, "enable_fast_catalog_shortcuts", True))
            and self._is_fast_catalog_intent(text)
        ):
            effective_source_mode = self._resolve_source_mode(
                user_message=text,
                requested_mode=normalized_mode,
            )
            source_mode_reason = "manual_selection"
            if normalized_mode == "all" and effective_source_mode == "thelook_only":
                source_mode_reason = "intent_auto_thelook"
            elif normalized_mode == "all":
                source_mode_reason = "default_all"
            fallback_answer, fallback_sources, fallback_contexts = self._fallback_catalog_answer(
                user_message=text,
                source_mode=effective_source_mode,
            )
            return {
                "mode": "catalog_fast_path",
                "answer": fallback_answer,
                "contexts": fallback_contexts,
                "sources": fallback_sources,
                "confidence": 0.58 if fallback_contexts else 0.35,
                "model": "rule-catalog-fast-path",
                "source_mode": effective_source_mode,
                "assistant_profile": normalized_profile,
                "source_mode_reason": source_mode_reason,
                "query_enrichment": {
                    "translation_applied": False,
                    "translation_hints": [],
                    "llm_translation_applied": False,
                    "translation_error": "skipped_fast_catalog_path",
                },
                "security_warnings": self.security_warnings,
                "active_context": {"order_id": None, "user_id": None},
                "request_telemetry": get_request_telemetry(),
            }

        retrieval_question, query_enrichment = self._enrich_query_for_retrieval(text)
        history_text = self._history_to_text(chat_history) if topic_lock else ""
        rag_question = retrieval_question or text
        if history_text:
            rag_question = (
                "KONTEKST SOHBET OZETI:\n"
                f"{history_text}\n\n"
                f"GUNCEL SORU:\n{retrieval_question or text}"
            )
        effective_source_mode = self._resolve_source_mode(
            user_message=text,
            requested_mode=normalized_mode,
        )
        explicit_mode = normalized_mode
        source_mode_reason = "manual_selection"
        if explicit_mode == "all" and effective_source_mode == "thelook_only" and self._is_thelook_priority_intent(text):
            source_mode_reason = "intent_auto_thelook"
        elif explicit_mode == "all":
            source_mode_reason = "default_all"
        rag_result = self.rag.answer(
            question=rag_question,
            top_k=top_k,
            source_mode=effective_source_mode,
        )
        if not rag_result.get("contexts"):
            if product_intent:
                fallback_answer, fallback_sources, fallback_contexts = self._fallback_catalog_answer(
                    user_message=text,
                    source_mode=effective_source_mode,
                )
                rag_result["answer"] = fallback_answer
                rag_result["mode"] = "rag_fallback_catalog"
                rag_result["confidence"] = max(float(rag_result.get("confidence") or 0.0), 0.35)
                rag_result["sources"] = fallback_sources
                rag_result["contexts"] = fallback_contexts
                rag_result["active_context"] = {"order_id": None, "user_id": None}
            else:
                rag_result["answer"] = self.denial_response
                rag_result["mode"] = "rag"
        else:
            rag_result["mode"] = "rag"
        rag_result["source_mode"] = effective_source_mode
        rag_result["assistant_profile"] = normalized_profile
        rag_result["source_mode_reason"] = source_mode_reason
        rag_result["query_enrichment"] = query_enrichment
        if not rag_result.get("sources"):
            rag_result["sources"] = [c.get("doc_id") for c in rag_result.get("contexts", [])[:5]]
        rag_result["security_warnings"] = rag_result.get("security_warnings") or self.security_warnings
        if not rag_result.get("active_context"):
            rag_result["active_context"] = {"order_id": None, "user_id": None}
        rag_result["request_telemetry"] = rag_result.get("request_telemetry") or get_request_telemetry()
        return rag_result
