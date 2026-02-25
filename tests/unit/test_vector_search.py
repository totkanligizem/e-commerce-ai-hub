from __future__ import annotations

from src.backend.vector_search import RetrievedContext, VertexRAGService


def _svc_stub() -> VertexRAGService:
    svc = VertexRAGService.__new__(VertexRAGService)
    svc.min_sold_items_answer = 20.0
    svc.min_sold_items_recommendation = 10.0
    svc.min_sold_items_answer_strict = 30.0
    svc.low_sales_similarity_floor = 0.42
    svc.max_low_sales_context = 1
    svc.max_same_title_context = 1
    svc.PRODUCT_GROUP_TERMS = VertexRAGService.PRODUCT_GROUP_TERMS
    svc.PRODUCT_GROUP_LABELS = VertexRAGService.PRODUCT_GROUP_LABELS
    return svc


def _ctx(title: str, similarity: float, sold: int, price: float, freight: float) -> RetrievedContext:
    return RetrievedContext(
        doc_id=title.lower().replace(" ", "_"),
        title=title,
        source_dataset="thelook",
        content=(
            f"Dataset: TheLook. Sold items: {sold}. "
            f"Average sale price: {price:.2f}. Average freight: {freight:.2f}."
        ),
        similarity=similarity,
    )


def test_structured_answer_has_required_fields() -> None:
    svc = _svc_stub()
    contexts = [
        _ctx("Summer Shorts", 0.88, 120, 39.90, 7.50),
        _ctx("Classic Dress", 0.81, 96, 59.90, 8.10),
    ]
    answer = svc._build_structured_answer(
        question="Fiyat performans sort oner",
        contexts=contexts,
        raw_answer="Yuksek satisli iki urun on plana cikiyor.",
    )
    assert "Kisa Ozet:" in answer
    assert "Oneriler:" in answer
    assert "1) Urun:" in answer
    assert "Fiyat:" in answer
    assert "Kargo:" in answer
    assert "Neden:" in answer
    assert "Gerekce:" in answer


def test_filter_contexts_limits_low_sales_records() -> None:
    svc = _svc_stub()
    contexts = [
        _ctx("Top Product", 0.91, 150, 49.90, 6.50),
        _ctx("Low Sales One", 0.55, 8, 79.90, 12.50),
        _ctx("Low Sales Two", 0.50, 6, 69.90, 11.00),
    ]
    filtered = svc._filter_contexts_for_quality(contexts=contexts, top_k=3)
    kept_titles = [c.title for c in filtered]
    assert "Top Product" in kept_titles
    assert sum(1 for t in kept_titles if "Low Sales" in t) <= 1


def test_build_recommendation_rows_rejects_all_low_sales_for_product_intent() -> None:
    svc = _svc_stub()
    contexts = [
        _ctx("Low Sales One", 0.76, 3, 39.90, 7.40),
        _ctx("Low Sales Two", 0.73, 4, 29.90, 6.80),
    ]
    rows, rationale = svc._build_recommendation_rows(
        question="Yazlik sort oner",
        contexts=contexts,
        max_items=3,
    )
    assert rows == []
    assert rationale
    assert "minimum satis gucu esigi" in rationale[0]


def test_filter_contexts_returns_empty_when_requested_product_group_missing() -> None:
    svc = _svc_stub()
    contexts = [
        _ctx("Daily Bra", 0.89, 140, 39.90, 7.40),
        _ctx("Comfort Bralette", 0.83, 118, 35.90, 6.80),
    ]
    filtered = svc._filter_contexts_for_quality(
        contexts=contexts,
        top_k=3,
        question="bana sneaker oner",
    )
    assert filtered == []


def test_filter_contexts_keeps_only_matching_product_group() -> None:
    svc = _svc_stub()
    contexts = [
        _ctx("Cloud Sneaker", 0.90, 150, 59.90, 7.10),
        _ctx("Daily Bra", 0.89, 140, 39.90, 7.40),
    ]
    filtered = svc._filter_contexts_for_quality(
        contexts=contexts,
        top_k=3,
        question="kadin sneaker oner",
    )
    assert filtered
    assert all("sneaker" in c.title.lower() for c in filtered)
