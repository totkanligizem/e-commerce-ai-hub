from __future__ import annotations

import pandas as pd

from src.backend.ops_chatbot import OpsChatbotService


def _service_stub() -> OpsChatbotService:
    svc = OpsChatbotService.__new__(OpsChatbotService)
    svc.blocked_keywords = ["rakip", "competitor", "market share"]
    svc.order_intent_keywords = ["siparisim nerede", "order status"]
    svc.fashion_keywords = ["moda", "sort", "elbise", "ayakkabi", "kombin"]
    svc.product_reco_keywords = ["oner", "tavsiye", "fiyat performans", "en cok satan", "en çok satan"]
    svc.ops_risk_keywords = ["gecikme", "kargo", "teslimat", "siparis", "order"]
    svc.thelook_priority_keywords = ["moda", "sort", "elbise", "fiyat performans"]
    svc.outfit_keywords = ["kombin", "outfit", "bastan asagi", "üst alt"]
    svc.enable_retrieval_query_enrichment = True
    svc.translation_phrase_hints = {"fiyat performans": "best value for money"}
    svc.translation_token_hints = {"sort": "shorts", "elbise": "dress", "moda": "fashion"}
    svc.enable_llm_query_translation = False
    svc.denial_response = "Bu bilgiye sahip değilim."
    return svc


def test_extract_order_id_from_hex_token() -> None:
    text = "Siparisim nerede? order_id: 4d7dc7fe5a388ead18c9355d74c49998"
    assert OpsChatbotService._extract_order_id(text) == "4d7dc7fe5a388ead18c9355d74c49998"


def test_extract_user_id() -> None:
    text = "Order status bakar misin user_id: 12345"
    assert OpsChatbotService._extract_user_id(text) == "12345"


def test_out_of_scope_guardrail_keyword() -> None:
    svc = _service_stub()
    assert svc._is_out_of_scope("Rakip fiyatlari ve market share nedir?") is True
    assert svc._is_out_of_scope("Teslimat riski neden artiyor?") is False


def test_order_tracking_intent_detection() -> None:
    svc = _service_stub()
    assert svc._is_order_tracking_intent("Siparisim nerede?") is True
    assert svc._is_order_tracking_intent("order status kontrol et") is True
    assert svc._is_order_tracking_intent("fiyat/performans urun oner") is False
    assert svc._is_order_tracking_intent("tum zamanlarin en cok satan urunu hangisi") is False


def test_resolve_source_mode_auto_thelook_for_fashion_intent() -> None:
    svc = _service_stub()
    assert svc._resolve_source_mode("Bana yazlik sort oner", requested_mode="all") == "thelook_only"


def test_resolve_source_mode_keeps_manual_mode() -> None:
    svc = _service_stub()
    assert svc._resolve_source_mode("Bana sort oner", requested_mode="olist_only") == "olist_only"


def test_enrich_query_for_retrieval_for_fashion_intent() -> None:
    svc = _service_stub()
    query, meta = svc._enrich_query_for_retrieval("Yazlik sort icin fiyat performans urun oner")
    assert "ENGLISH_RETRIEVAL_HINTS" in query
    assert "shorts" in query
    assert meta["translation_applied"] is True
    assert "best value for money" in meta["translation_hints"]


def test_enrich_query_for_retrieval_noop_for_non_fashion() -> None:
    svc = _service_stub()
    query, meta = svc._enrich_query_for_retrieval("Gecikme riski siparisleri listele")
    assert query == "Gecikme riski siparisleri listele"
    assert meta["translation_applied"] is False


def test_enrich_query_for_retrieval_uses_llm_translation_when_available() -> None:
    svc = _service_stub()
    svc.fashion_keywords = list(svc.fashion_keywords) + ["sneaker"]
    svc.enable_llm_query_translation = True
    svc.translation_model_name = "gemini-2.5-pro"
    svc.translation_max_chars = 280
    svc.translation_max_tokens = 120
    svc.max_requests_per_minute = 20

    class _Resp:
        text = (
            '{"english_query":"top selling sneaker recommendations for women",'
            '"intent_label":"product_search","requested_terms":["sneaker","women"]}'
        )

    class _Model:
        @staticmethod
        def generate_content(*args, **kwargs):  # type: ignore[no-untyped-def]
            return _Resp()

    svc.translation_model = _Model()

    query, meta = svc._enrich_query_for_retrieval("kadın sneaker öner")
    assert "ENGLISH_QUERY: top selling sneaker recommendations for women" in query
    assert meta["translation_applied"] is True
    assert meta["llm_translation_applied"] is True
    assert meta["translation_model"] == "gemini-2.5-pro"
    assert "sneaker" in (meta.get("translation_requested_terms") or [])


def test_product_intent_detects_top_seller_query() -> None:
    svc = _service_stub()
    assert svc._is_product_or_fashion_intent("bana en çok satan ürünü söyle") is True


def test_fallback_catalog_answer_uses_thelook_products() -> None:
    svc = _service_stub()

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 12) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Classic Denim Jacket",
                        "brand": "Acme",
                        "sold_items": 120,
                        "avg_sale_price": 89.9,
                        "return_rate": 0.08,
                    },
                    {
                        "product_name": "Cotton Shorts",
                        "brand": "Acme",
                        "sold_items": 95,
                        "avg_sale_price": 49.9,
                        "return_rate": 0.06,
                    },
                ]
            )

        @staticmethod
        def get_business_top_categories(limit: int = 8) -> pd.DataFrame:
            return pd.DataFrame()

    svc.bq = _BqStub()
    answer, sources, contexts = svc._fallback_catalog_answer(
        "bana en çok satan ürünü söyle",
        source_mode="thelook_only",
    )
    assert "en çok satan ürün" in answer.lower()
    assert "Classic Denim Jacket" in answer
    assert sources
    assert contexts


def test_fallback_catalog_answer_avoids_unrelated_category_recommendation() -> None:
    svc = _service_stub()

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 12) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Daily Bra",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Underwear",
                        "sold_items": 120,
                        "avg_sale_price": 39.9,
                        "return_rate": 0.08,
                    },
                    {
                        "product_name": "Comfort Bralette",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Underwear",
                        "sold_items": 95,
                        "avg_sale_price": 49.9,
                        "return_rate": 0.06,
                    },
                ]
            )

        @staticmethod
        def get_business_top_categories(limit: int = 8) -> pd.DataFrame:
            return pd.DataFrame()

    svc.bq = _BqStub()
    answer, sources, contexts = svc._fallback_catalog_answer(
        "bana sneaker öner",
        source_mode="thelook_only",
    )
    assert "eşleşme bulunamadı" in answer.lower()
    assert sources == []
    assert contexts == []


def test_fallback_catalog_answer_uses_safe_footwear_approximation_for_sneaker() -> None:
    svc = _service_stub()

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 180) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Urban Walking Shoe",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shoes",
                        "sold_items": 42,
                        "avg_sale_price": 89.9,
                        "return_rate": 0.06,
                    },
                    {
                        "product_name": "City Loafer",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shoes",
                        "sold_items": 35,
                        "avg_sale_price": 95.0,
                        "return_rate": 0.05,
                    },
                ]
            )

        @staticmethod
        def get_business_top_categories(limit: int = 8) -> pd.DataFrame:
            return pd.DataFrame()

    svc.bq = _BqStub()
    answer, sources, contexts = svc._fallback_catalog_answer(
        "bana sneaker öner",
        source_mode="thelook_only",
    )
    assert "Urban Walking Shoe" in answer
    assert "Bra" not in answer
    assert sources
    assert contexts


def test_chat_product_intent_overrides_stale_order_context() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("in_scope_ops", 0.2)  # type: ignore[method-assign]

    class _RagStub:
        @staticmethod
        def answer(question: str, top_k: int = 5, source_mode: str | None = None) -> dict[str, object]:
            return {
                "question": question,
                "answer": "",
                "contexts": [],
                "confidence": 0.0,
                "model": "rag-stub",
                "source_mode": source_mode or "all",
            }

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 12) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Classic Denim Jacket",
                        "brand": "Acme",
                        "sold_items": 120,
                        "avg_sale_price": 89.9,
                        "return_rate": 0.08,
                    }
                ]
            )

        @staticmethod
        def get_business_top_categories(limit: int = 8) -> pd.DataFrame:
            return pd.DataFrame()

    svc.rag = _RagStub()
    svc.bq = _BqStub()

    result = svc.chat(
        user_message="bana en çok satan ürünü söyle",
        top_k=5,
        chat_history=[
            {"role": "user", "content": "Siparişim nerede? order_id: 4d7dc7fe5a388ead18c9355d74c49998"},
        ],
        active_context={"order_id": "4d7dc7fe5a388ead18c9355d74c49998", "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="operations",
    )

    assert result["mode"] == "rag_fallback_catalog"
    assert result["source_mode"] == "thelook_only"
    assert "en çok satan ürün" in str(result["answer"]).lower()
    active_ctx = result.get("active_context") or {}
    assert active_ctx.get("order_id") is None


def test_concierge_profile_blocks_order_tracking_flow() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("order_tracking", 0.9)  # type: ignore[method-assign]

    result = svc.chat(
        user_message="Siparişim nerede?",
        top_k=5,
        chat_history=[],
        active_context={"order_id": None, "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="concierge",
    )

    assert result["mode"] == "concierge_scope"
    assert "Operasyon sekmesine geçebilirsiniz" in str(result["answer"])


def test_concierge_profile_smalltalk_returns_guidance() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("in_scope_ops", 0.2)  # type: ignore[method-assign]

    result = svc.chat(
        user_message="Merhaba",
        top_k=5,
        chat_history=[],
        active_context={"order_id": None, "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="concierge",
    )

    assert result["mode"] == "concierge_smalltalk"
    assert "AI Hub Concierge aktif" in str(result["answer"])


def test_concierge_profile_ops_question_asks_for_operations_tab() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("in_scope_ops", 0.4)  # type: ignore[method-assign]

    result = svc.chat(
        user_message="Gecikme riski yüksek rotaları özetle",
        top_k=5,
        chat_history=[],
        active_context={"order_id": None, "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="concierge",
    )

    assert result["mode"] == "concierge_scope"
    assert "Operasyon sekmesine geç" in str(result["answer"])


def test_chat_topic_locked_product_followup_continues_without_explicit_product_keyword() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("out_of_scope", 0.92)  # type: ignore[method-assign]

    class _RagStub:
        @staticmethod
        def answer(question: str, top_k: int = 5, source_mode: str | None = None) -> dict[str, object]:
            return {
                "question": question,
                "answer": "Kisa Ozet: Uygun urunlerde renk secenekleri mevcut.",
                "contexts": [
                    {
                        "doc_id": "thelook_1",
                        "title": "Classic Denim Shorts",
                        "source_dataset": "thelook",
                        "similarity": 0.81,
                        "content": "title: Classic Denim Shorts. sold items: 120.",
                    }
                ],
                "confidence": 0.81,
                "model": "rag-stub",
                "source_mode": source_mode or "all",
            }

    svc.rag = _RagStub()

    history = [
        {"role": "user", "content": "Kadın şort öner"},
        {
            "role": "assistant",
            "content": "3 ürün önerdim.",
            "meta": {
                "mode": "rag",
                "source_mode": "thelook_only",
                "assistant_profile": "concierge",
            },
        },
    ]

    result = svc.chat(
        user_message="Peki renk çeşitliliği nasıl?",
        top_k=5,
        chat_history=history,
        active_context={"order_id": None, "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="concierge",
    )

    assert result["mode"] == "rag"
    assert "Kisa Ozet" in str(result["answer"])


def test_build_outfit_answer_returns_top_bottom_shoes() -> None:
    svc = _service_stub()

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 220) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Sport Tee Basic",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Tops",
                        "sold_items": 180,
                        "gross_revenue": 8200,
                        "avg_sale_price": 45.0,
                        "return_rate": 0.05,
                    },
                    {
                        "product_name": "Flex Jogger Pant",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Pants",
                        "sold_items": 160,
                        "gross_revenue": 9100,
                        "avg_sale_price": 58.0,
                        "return_rate": 0.06,
                    },
                    {
                        "product_name": "RunPro Sneaker",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shoes",
                        "sold_items": 210,
                        "gross_revenue": 15000,
                        "avg_sale_price": 79.0,
                        "return_rate": 0.04,
                    },
                ]
            )

    svc.bq = _BqStub()
    answer, sources, contexts = svc._build_outfit_answer(
        user_message="Kadın için spor kombin öner",
        source_mode="thelook_only",
    )
    assert "Kombin Önerisi" in answer
    assert "Üst:" in answer
    assert "Alt:" in answer
    assert "Ayakkabı:" in answer
    assert len(sources) >= 3
    assert len(contexts) >= 3


def test_chat_routes_outfit_intent_to_outfit_bundle_mode() -> None:
    svc = _service_stub()
    svc.intent_similarity_threshold = 0.54
    svc.model_name = "gemini-2.5-flash"
    svc.security_warnings = []
    svc._classify_intent = lambda text: ("out_of_scope", 0.90)  # type: ignore[method-assign]

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 220) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Office Shirt",
                        "brand": "Acme",
                        "department": "Men",
                        "category": "Shirts",
                        "sold_items": 120,
                        "gross_revenue": 7400,
                        "avg_sale_price": 62.0,
                        "return_rate": 0.05,
                    },
                    {
                        "product_name": "Classic Trouser",
                        "brand": "Acme",
                        "department": "Men",
                        "category": "Pants",
                        "sold_items": 110,
                        "gross_revenue": 6900,
                        "avg_sale_price": 68.0,
                        "return_rate": 0.06,
                    },
                    {
                        "product_name": "Office Loafer",
                        "brand": "Acme",
                        "department": "Men",
                        "category": "Shoes",
                        "sold_items": 130,
                        "gross_revenue": 9800,
                        "avg_sale_price": 85.0,
                        "return_rate": 0.04,
                    },
                ]
            )

        @staticmethod
        def get_business_top_categories(limit: int = 8) -> pd.DataFrame:
            return pd.DataFrame()

    svc.bq = _BqStub()
    result = svc.chat(
        user_message="Erkek için formal kombin öner",
        top_k=5,
        chat_history=[],
        active_context={"order_id": None, "user_id": None},
        topic_lock=True,
        source_mode="all",
        assistant_profile="concierge",
    )
    assert result["mode"] == "outfit_bundle"
    assert result["source_mode"] == "thelook_only"
    assert "Kombin" in str(result["answer"])


def test_detect_outfit_season_and_palette() -> None:
    svc = _service_stub()
    season = svc._detect_outfit_season("yazlık kombin öner")
    palette, explicit_colors = svc._detect_outfit_palette("mavi tonlarda kombin öner")
    assert season == "summer"
    assert palette == ""
    assert "blue" in explicit_colors


def test_build_outfit_answer_applies_season_and_color_filters() -> None:
    svc = _service_stub()

    class _BqStub:
        @staticmethod
        def get_thelook_top_products(limit: int = 220) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "product_name": "Black Wool Sweater",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Tops",
                        "sold_items": 260,
                        "gross_revenue": 18000,
                        "avg_sale_price": 95.0,
                        "return_rate": 0.05,
                    },
                    {
                        "product_name": "Blue Linen Tee",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Tops",
                        "sold_items": 150,
                        "gross_revenue": 9500,
                        "avg_sale_price": 49.0,
                        "return_rate": 0.04,
                    },
                    {
                        "product_name": "Black Wool Trouser",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Pants",
                        "sold_items": 240,
                        "gross_revenue": 16000,
                        "avg_sale_price": 88.0,
                        "return_rate": 0.05,
                    },
                    {
                        "product_name": "Blue Summer Shorts",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shorts",
                        "sold_items": 155,
                        "gross_revenue": 9100,
                        "avg_sale_price": 52.0,
                        "return_rate": 0.04,
                    },
                    {
                        "product_name": "Black Winter Boot",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shoes",
                        "sold_items": 280,
                        "gross_revenue": 21000,
                        "avg_sale_price": 120.0,
                        "return_rate": 0.06,
                    },
                    {
                        "product_name": "Blue Runner Sneaker",
                        "brand": "Acme",
                        "department": "Women",
                        "category": "Shoes",
                        "sold_items": 160,
                        "gross_revenue": 11800,
                        "avg_sale_price": 74.0,
                        "return_rate": 0.03,
                    },
                ]
            )

    svc.bq = _BqStub()
    answer, sources, contexts = svc._build_outfit_answer(
        user_message="Kadın için yazlık mavi kombin öner",
        source_mode="thelook_only",
    )
    assert "Yazlık" in answer
    assert "Blue Linen Tee" in answer
    assert "Blue Summer Shorts" in answer
    assert "Blue Runner Sneaker" in answer
    assert len(sources) >= 3
    assert len(contexts) >= 3
