from __future__ import annotations

import io
import json
import re
import hashlib
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.backend.bq_client import BigQueryClient
from src.backend.ops_chatbot import OpsChatbotService
from src.backend.sentinel_agent import SentinelAgent
from src.backend.settings import load_config


st.set_page_config(page_title="E-Commerce: AI Hub", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family: 'Manrope', 'Segoe UI', sans-serif;
}

.hero {
  background: radial-gradient(circle at 10% 10%, rgba(34, 211, 238, 0.22), transparent 30%),
              radial-gradient(circle at 85% 0%, rgba(245, 158, 11, 0.22), transparent 35%),
              linear-gradient(120deg, rgba(15,23,42,.96), rgba(30,41,59,.88));
  border: 1px solid rgba(255,255,255,.08);
  border-radius: 18px;
  padding: 22px 26px;
  margin-bottom: 14px;
}

.section-card {
  background: rgba(255,255,255,.03);
  border: 1px solid rgba(255,255,255,.08);
  border-radius: 14px;
  padding: 10px 12px;
}

.caption-soft {
  color: rgba(203, 213, 225, 0.9);
  font-size: .92rem;
}

[data-testid="stMetric"] {
  background: rgba(255,255,255,.02);
  border: 1px solid rgba(255,255,255,.08);
  border-radius: 12px;
  padding: 8px 10px;
}

[data-testid="stMetricLabel"] {
  color: rgba(203, 213, 225, .95);
}

[data-testid="stMetricValue"] {
  color: #f8fafc;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1 style="margin:0;">E-Commerce: AI Hub</h1>
  <p style="margin:8px 0 0 0; opacity:.93;">
    Tahmine dayalı operasyon yönetimi, etkileşimli analitik görselleştirme ve Gemini 2.5 Flash destekli karar asistanı
  </p>
</div>
""",
    unsafe_allow_html=True,
)

config = load_config()
rag_guard = (config.get("guardrails") or {}).get("rag") or {}


@st.cache_resource(show_spinner=False)
def get_bq_client() -> BigQueryClient:
    return BigQueryClient()


@st.cache_resource(show_spinner=False)
def get_chatbot_service() -> OpsChatbotService:
    return OpsChatbotService()


@st.cache_resource(show_spinner=False)
def get_sentinel_agent() -> SentinelAgent:
    return SentinelAgent()


@st.cache_data(ttl=180, show_spinner=False)
def fetch_ops_metrics(churn_threshold: float, delay_threshold: float) -> dict[str, Any]:
    return get_bq_client().get_ops_dashboard_metrics(
        churn_threshold=churn_threshold,
        delay_threshold=delay_threshold,
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_churn_distribution() -> pd.DataFrame:
    return get_bq_client().get_churn_risk_distribution()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_delay_distribution(limit: int = 8000, table_name: str | None = None) -> pd.DataFrame:
    return get_bq_client().get_delay_distribution(limit=limit, table_name=table_name)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_delay_routes(limit: int = 20, min_orders: int = 20, table_name: str | None = None) -> pd.DataFrame:
    return get_bq_client().get_delay_state_routes(limit=limit, min_orders=min_orders, table_name=table_name)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_delay_route_heatmap(limit: int = 120, table_name: str | None = None) -> pd.DataFrame:
    return get_bq_client().get_delay_route_heatmap(limit=limit, table_name=table_name)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_delay_state_map(table_name: str | None = None, focus_states: tuple[str, ...] = ()) -> pd.DataFrame:
    return get_bq_client().get_delay_state_map(table_name=table_name, focus_states=list(focus_states))


@st.cache_data(ttl=900, show_spinner=False)
def fetch_churn_value_segments(limit: int = 20) -> pd.DataFrame:
    return get_bq_client().get_churn_value_segments(limit=limit)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_business_top_categories(limit: int = 30) -> pd.DataFrame:
    return get_bq_client().get_business_top_categories(limit=limit)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_thelook_fashion_categories(limit: int = 40) -> pd.DataFrame:
    return get_bq_client().get_thelook_fashion_categories(limit=limit)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_thelook_top_products(limit: int = 60) -> pd.DataFrame:
    return get_bq_client().get_thelook_top_products(limit=limit)


@st.cache_data(ttl=180, show_spinner=False)
def fetch_high_risk_customers(threshold: float, limit: int = 80) -> pd.DataFrame:
    return get_bq_client().get_high_risk_customers(threshold=threshold, limit=limit)


@st.cache_data(ttl=180, show_spinner=False)
def fetch_delay_risk_orders(threshold: float, limit: int = 80, table_name: str | None = None) -> pd.DataFrame:
    return get_bq_client().get_delay_risk_orders(threshold_days=threshold, limit=limit, table_name=table_name)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_data_freshness() -> pd.DataFrame:
    return get_bq_client().get_data_freshness_snapshot()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_daily_ops_report(churn_threshold: float, delay_threshold: float) -> dict[str, Any]:
    return get_bq_client().get_daily_ops_report(
        churn_threshold=churn_threshold,
        delay_threshold=delay_threshold,
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_rag_source_detail(doc_id: str) -> pd.DataFrame:
    return get_bq_client().get_rag_source_drilldown(doc_id=doc_id)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_churn_quality_metrics() -> dict[str, float]:
    return get_bq_client().get_churn_quality_metrics()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_recent_query_errors() -> list[dict[str, Any]]:
    return get_bq_client().get_recent_query_errors(limit=5)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_delay_model_comparison() -> pd.DataFrame:
    return get_bq_client().get_delay_model_comparison()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_churn_calibration() -> pd.DataFrame:
    return get_bq_client().get_churn_calibration()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_precision_at_k() -> pd.DataFrame:
    return get_bq_client().get_precision_at_k()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_simulation_validation() -> pd.DataFrame:
    return get_bq_client().get_simulation_validation()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_rag_eval_summary() -> pd.DataFrame:
    return get_bq_client().get_rag_eval_summary()


@st.cache_data(ttl=7200, show_spinner=False)
def _build_png_bytes_cached(fig_payload_json: str) -> bytes | None:
    if not fig_payload_json:
        return None
    try:
        payload = json.loads(fig_payload_json)
        fig = go.Figure(payload)
        return fig.to_image(format="png", scale=2)
    except Exception:
        return None


def _fmt_utc(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return "-"
    return ts.strftime("%Y-%m-%d %H:%M")


def _prepare_editor_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            out[col] = series.apply(_fmt_utc)
            continue
        col_low = str(col).lower()
        if col_low.endswith("_at") or col_low.endswith("_ts") or "time" in col_low or "tarih" in col_low:
            parsed = pd.to_datetime(series, utc=True, errors="coerce")
            if parsed.notna().any():
                out[col] = parsed.apply(_fmt_utc)
    return out


def _render_safe_data_editor(df: pd.DataFrame, key: str) -> pd.DataFrame:
    try:
        return st.data_editor(
            df,
            width='stretch',
            hide_index=True,
            key=key,
        )
    except Exception as exc:
        st.warning("Etkileşimli tablo görünümünde hata oluştu. Salt-okunur görünüme geçildi.")
        st.caption(f"Tablo detayı: {exc}")
        st.dataframe(df, width='stretch', hide_index=True)
        fallback = df.copy()
        if "seç" not in fallback.columns:
            fallback.insert(0, "seç", False)
        return fallback


def _rename_for_ui(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    if df.empty:
        return df
    cols = {k: v for k, v in mapping.items() if k in df.columns}
    if not cols:
        return df
    return df.rename(columns=cols)


def _format_context_rows(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "doc_id": "Belge Kimliği",
        "title": "Başlık",
        "source_dataset": "Kaynak Veri Seti",
        "similarity": "Benzerlik Skoru",
        "source_entity_id": "Kaynak Varlık Kimliği",
        "source_table": "Kaynak Tablo",
        "order_id": "Sipariş Kimliği",
        "user_id": "Kullanıcı Kimliği",
        "order_status": "Sipariş Durumu",
        "created_at": "Oluşturulma Zamanı",
        "shipped_at": "Kargoya Verilme Zamanı",
        "delivered_at": "Teslim Edilme Zamanı",
        "estimated_delivery_at": "Tahmini Teslim Zamanı",
        "predicted_or_simulated_delay_days": "Tahmini/Simüle Gecikme (Gün)",
    }
    return _rename_for_ui(df, mapping)


def _format_source_detail_rows(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "doc_id": "Belge Kimliği",
        "source_dataset": "Kaynak Veri Seti",
        "source_entity_id": "Kaynak Varlık Kimliği",
        "title": "Başlık",
        "content": "İçerik",
        "updated_at": "Güncellenme Zamanı",
    }
    return _rename_for_ui(df, mapping)


def _render_context_drilldown(ctx_df: pd.DataFrame, key_suffix: str) -> None:
    if ctx_df.empty:
        return
    work = ctx_df.copy()
    work.insert(0, "detay", False)
    display = _format_context_rows(work)
    edited = st.data_editor(
        display,
        width='stretch',
        hide_index=True,
        key=f"ctx_editor_{key_suffix}",
    )
    doc_col = "Belge Kimliği" if "Belge Kimliği" in edited.columns else "doc_id"
    if "detay" not in edited.columns or doc_col not in edited.columns:
        return
    selected = edited[edited["detay"]]
    if selected.empty:
        st.caption("Kaynak satır detayı için satır seçin.")
        return
    if len(selected) > 1:
        st.caption("Birden fazla satır seçili. Yalnızca ilk seçimin detayı gösteriliyor.")
    selected_doc = str(selected.iloc[0][doc_col])
    detail_df = fetch_rag_source_detail(selected_doc)
    if detail_df.empty:
        st.caption("Seçilen kaynak için detay bulunamadı.")
        return
    st.markdown("**Kaynak satır detayı**")
    st.dataframe(
        _format_source_detail_rows(detail_df),
        width='stretch',
        hide_index=True,
    )
    if "content" in detail_df.columns:
        st.caption("İçerik metni")
        st.code(str(detail_df.iloc[0]["content"]), language="text")


def _render_export_buttons(
    data_df: pd.DataFrame,
    fig: go.Figure,
    filename_prefix: str,
    key_prefix: str,
) -> None:
    c1, c2 = st.columns(2)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_bytes = data_df.to_csv(index=False).encode("utf-8")
    c1.download_button(
        "CSV indir",
        data=csv_bytes,
        file_name=f"{filename_prefix}_{ts}.csv",
        mime="text/csv",
        width='stretch',
        key=f"csv_{key_prefix}",
    )
    fig_payload = fig.to_dict()
    for trace in fig_payload.get("data", []):
        if isinstance(trace, dict):
            trace.pop("uid", None)
    fig_payload_json = json.dumps(fig_payload, sort_keys=True, default=str)
    fig_sig = hashlib.sha1(fig_payload_json.encode("utf-8")).hexdigest()
    png_cache_key = f"png_bytes::{key_prefix}"
    png_sig_key = f"png_sig::{key_prefix}"
    png_err_key = f"png_err::{key_prefix}"

    if st.session_state.get(png_sig_key) != fig_sig:
        st.session_state.pop(png_cache_key, None)
        st.session_state.pop(png_err_key, None)
        st.session_state[png_sig_key] = fig_sig

    if c2.button("PNG hazırla", width='stretch', key=f"png_prepare_{key_prefix}"):
        png_bytes = _build_png_bytes_cached(fig_payload_json)
        if png_bytes:
            st.session_state[png_cache_key] = png_bytes
            st.session_state.pop(png_err_key, None)
        else:
            st.session_state.pop(png_cache_key, None)
            st.session_state[png_err_key] = "PNG indirme için `kaleido` kurulumu gerekir."

    ready_png = st.session_state.get(png_cache_key)
    if isinstance(ready_png, (bytes, bytearray)) and ready_png:
        c2.download_button(
            "PNG indir",
            data=io.BytesIO(ready_png),
            file_name=f"{filename_prefix}_{ts}.png",
            mime="image/png",
            width='stretch',
            key=f"png_{key_prefix}",
        )
    else:
        c2.caption(str(st.session_state.get(png_err_key) or "PNG için önce 'PNG hazırla' tıklayın."))


def _render_source_badge(source_label: str) -> None:
    st.caption(f"Kaynak: {source_label}")


def _render_chart_note(summary: str, meaning: str) -> None:
    if not bool(st.session_state.get("show_chart_notes", False)):
        return
    st.caption(f"Ozet: {summary} | Yorum: {meaning}")


def _render_request_telemetry(telemetry: dict[str, Any]) -> None:
    if not telemetry:
        return
    request_count = int(float(telemetry.get("request_count", 0.0)))
    retry_count = int(float(telemetry.get("retry_count", 0.0)))
    error_rate = float(telemetry.get("error_rate", 0.0)) * 100.0
    timeout_rate = float(telemetry.get("timeout_rate", 0.0)) * 100.0
    avg_latency_ms = float(telemetry.get("avg_latency_ms", 0.0))
    if request_count < 20:
        st.caption(
            "Telemetri (ısınma): "
            f"Çağrı={request_count} | Retry={retry_count} | Ort. Gecikme={avg_latency_ms:.0f}ms"
        )
        st.caption("Not: Oransal metrikler düşük örneklemde oynak olabilir (öneri: en az 20 çağrı).")
        return

    health = "Stabil" if (error_rate <= 15.0 and timeout_rate <= 10.0) else "Dikkat"
    st.caption(
        f"Telemetri ({health}): "
        f"Çağrı={request_count} | Retry={retry_count} | Hata Oranı=%{error_rate:.2f} | "
        f"Timeout Oranı=%{timeout_rate:.2f} | Ort. Gecikme={avg_latency_ms:.0f}ms"
    )
    if error_rate > 15.0 or timeout_rate > 10.0:
        st.warning(
            "Hata/timeout oranı yükseldi. Yanıt, gerektiğinde dayanıklı fallback modunda üretilir; "
            "kısa ve net soru ile tekrar denemeniz önerilir."
        )


def _render_sentinel_confidence_details(verdict: dict[str, Any]) -> None:
    details = verdict.get("confidence_details") or {}
    if not isinstance(details, dict) or not details:
        return
    with st.expander("Sentinel güven bileşenleri", expanded=False):
        signal_score = float(details.get("signal_score", 0.0))
        reliability_score = float(details.get("reliability_score", 0.0))
        model_error_scale = float(details.get("model_error_scale", 0.0))
        drift_penalty = float(details.get("drift_penalty", 0.0))
        st.markdown(f"- Sinyal skoru: **{signal_score:.3f}**")
        st.markdown(f"- Güvenilirlik skoru: **{reliability_score:.3f}**")
        st.markdown(f"- Model hata payı: **{model_error_scale:.3f}**")
        st.markdown(f"- Drift cezası: **{drift_penalty:.3f}**")
        st.caption(
            "Sürüm: "
            f"{details.get('mapping_version', '-')} | "
            f"Kalibrasyon Açığı: {float(details.get('calibration_gap', 0.0)):.3f} | "
            f"Nihai Güven: {float(details.get('confidence', verdict.get('confidence', 0.0))):.3f}"
        )


def _render_chat_technical_details(meta: dict[str, Any]) -> None:
    if not isinstance(meta, dict) or not meta:
        return
    with st.expander("Teknik detaylar", expanded=False):
        query_enrichment = meta.get("query_enrichment") or {}
        if bool(query_enrichment.get("translation_applied")):
            hints = ", ".join((query_enrichment.get("translation_hints") or [])[:5])
            if hints:
                st.caption(f"Sorgu eşleme (TR→EN): {hints}")
        _render_request_telemetry(meta.get("request_telemetry") or {})
        guard = meta.get("guardrails") or {}
        if bool(guard.get("fallback_used")):
            st.caption(
                f"Dayanıklı yanıt modu aktif ({_friendly_fallback_reason(guard.get('fallback_reason'))})."
            )
        if str(meta.get("source_mode_reason") or "") == "intent_auto_thelook":
            st.caption("Niyet algısına göre TheLook kaynağı otomatik önceliklendirildi.")


def _default_chat_messages(profile: str) -> list[dict[str, Any]]:
    profile_key = str(profile or "").strip().lower()
    if profile_key == "concierge":
        content = (
            "Merhaba, ben AI Hub Concierge.\n\n"
            "- Ürün/moda sorularını veri odaklı şekilde cevaplayabilirim.\n"
            "- ID bilmeden de ürün arama, top-seller ve öneri sorularına yanıt verebilirim.\n"
            "- Yanıtlarda kaynak ve gerekçe paylaşırım."
        )
    else:
        content = (
            "Merhaba, ben AI Hub Operasyon Asistanı.\n\n"
            "- Operasyonel risk sorularını cevaplayabilirim.\n"
            "- Sipariş takibi için order_id veya user_id ile sorgu yapabilirim.\n"
            "- Veri seti dışında kalan sorularda güvenlik kuralı uygularım."
        )
    return [
        {
            "role": "assistant",
            "content": content,
            "meta": {"mode": "system"},
        }
    ]


def _trim_chat_history(messages: list[dict[str, Any]], max_messages: int = 20) -> list[dict[str, Any]]:
    safe_messages = list(messages or [])
    max_messages = max(6, int(max_messages))
    if len(safe_messages) <= max_messages:
        return safe_messages

    pinned = safe_messages[0] if safe_messages else None
    keep_tail = max_messages - (1 if pinned is not None else 0)
    tail = safe_messages[-keep_tail:]
    if pinned is None:
        return tail
    return [pinned, *tail]


def _chat_render_window(messages: list[dict[str, Any]], max_messages: int = 10) -> list[dict[str, Any]]:
    # Keep the chat UI responsive by rendering only pinned + most recent turns.
    return _trim_chat_history(messages, max_messages=max_messages)


def _chat_avatar_for_role(role: str) -> str:
    role_key = str(role or "").strip().lower()
    if role_key == "assistant":
        return "🧠"
    if role_key == "user":
        return "🧩"
    return "💬"


def _scroll_to_anchor(anchor_id: str) -> None:
    if not anchor_id:
        return
    script = f"""
    <script>
    (function() {{
      const anchorId = {json.dumps(anchor_id)};
      const tryScroll = () => {{
        try {{
          const docs = [];
          if (window.parent && window.parent.document) docs.push(window.parent.document);
          docs.push(window.document);
          for (const doc of docs) {{
            const el = doc.getElementById(anchorId);
            if (el) {{
              el.scrollIntoView({{ behavior: "smooth", block: "start" }});
              return true;
            }}
          }}
        }} catch (e) {{
          return true;
        }}
        return false;
      }};

      let tries = 0;
      const timer = setInterval(() => {{
        tries += 1;
        if (tryScroll() || tries >= 20) {{
          clearInterval(timer);
        }}
      }}, 120);
    }})();
    </script>
    """
    components.html(script, height=0, width=0)


def _humanize_source_mode(source_mode: str | None) -> str:
    mode = str(source_mode or "").strip().lower()
    mapping = {
        "all": "Tümü (TheLook dengeli)",
        "thelook_only": "Sadece TheLook",
        "olist_only": "Sadece Olist",
    }
    return mapping.get(mode, "-")


def _friendly_fallback_reason(reason_code: str | None) -> str:
    code = str(reason_code or "").strip().lower()
    mapping = {
        "model_output_weak": "model yanıtı zayıf kaldı",
        "timeout_no_context": "yanıt süresi aşıldı, bağlam yetersizdi",
        "model_error_no_context": "yanıt üretiminde geçici model hatası oluştu",
        "no_reliable_context": "güvenilir bağlam bulunamadı",
        "low_quality_response": "yanıt kalite eşiğinin altında kaldı",
        "low_grounding_overlap": "yanıt-bağlam örtüşmesi düşüktü",
        "low_confidence_context": "bağlam güven seviyesi düşüktü",
    }
    return mapping.get(code, "yanıt kalitesi korunmak için güvenli moda geçildi")


CHAT_PRICE_PATTERNS = [
    re.compile(r"(?:average sale price|avg(?:erage)? price|retail price|fiyat)[:=]?\\s*([0-9]+(?:\\.[0-9]+)?)", re.IGNORECASE),
]
CHAT_SOLD_PATTERNS = [
    re.compile(r"(?:sold items|total sold items|satis|satış)[:=]?\\s*([0-9]+(?:\\.[0-9]+)?)", re.IGNORECASE),
]


def _extract_metric_from_text(text: str, patterns: list[re.Pattern[str]]) -> float | None:
    clean = str(text or "")
    for pattern in patterns:
        match = pattern.search(clean)
        if not match:
            continue
        try:
            return float(match.group(1))
        except Exception:
            continue
    return None


def _chat_price_band(contexts: list[dict[str, Any]]) -> str:
    values: list[float] = []
    for ctx in contexts:
        if not isinstance(ctx, dict):
            continue
        price = _extract_metric_from_text(str(ctx.get("content") or ""), CHAT_PRICE_PATTERNS)
        if price is None:
            continue
        values.append(float(price))
    if not values:
        return ""
    low = min(values)
    high = max(values)
    if abs(high - low) < 1e-6:
        return f"{low:.0f}"
    return f"{low:.0f}-{high:.0f}"


def _build_chat_context_chart_df(contexts: list[dict[str, Any]], limit: int = 8) -> pd.DataFrame:
    if not contexts:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for ctx in contexts:
        if not isinstance(ctx, dict):
            continue
        title = str(ctx.get("title") or ctx.get("doc_id") or "").strip()
        if not title:
            continue
        source_dataset = str(ctx.get("source_dataset") or "unknown").strip().lower() or "unknown"
        content = str(ctx.get("content") or "")
        try:
            similarity = float(ctx.get("similarity") or 0.0)
        except Exception:
            similarity = 0.0
        rows.append(
            {
                "title": title,
                "source_dataset": source_dataset,
                "similarity": similarity,
                "price": _extract_metric_from_text(content, CHAT_PRICE_PATTERNS),
                "sold_items": _extract_metric_from_text(content, CHAT_SOLD_PATTERNS),
            }
        )

    if not rows:
        return pd.DataFrame()

    chart_df = pd.DataFrame(rows)
    chart_df = chart_df.sort_values("similarity", ascending=False).drop_duplicates(subset=["title"], keep="first")
    chart_df = chart_df.head(max(1, int(limit))).copy()
    chart_df["display_title"] = chart_df["title"].apply(
        lambda v: (v[:44] + "...") if isinstance(v, str) and len(v) > 47 else v
    )
    chart_df["price_text"] = chart_df["price"].apply(
        lambda v: f"Fiyat {v:.2f}" if pd.notna(v) else "Fiyat -"
    )
    chart_df["sold_text"] = chart_df["sold_items"].apply(
        lambda v: f"Satış {int(v):,}" if pd.notna(v) else "Satış -"
    )
    return chart_df.reset_index(drop=True)


def _render_chat_context_chart(chart_df: pd.DataFrame) -> None:
    if chart_df.empty:
        st.caption("Eşleşen ürün görselleştirmesi için yeterli bağlam bulunamadı.")
        return

    plot_df = chart_df.sort_values("similarity", ascending=True).copy()
    source_map = {
        "thelook": "TheLook",
        "olist": "Olist",
    }
    plot_df["source_label"] = plot_df["source_dataset"].map(source_map).fillna("Diğer")
    fig = px.bar(
        plot_df,
        x="similarity",
        y="display_title",
        orientation="h",
        color="source_label",
        text="price_text",
        color_discrete_map={"TheLook": "#22d3ee", "Olist": "#f59e0b", "Diğer": "#94a3b8"},
        labels={
            "similarity": "Benzerlik Skoru",
            "display_title": "Ürün",
            "source_label": "Kaynak",
        },
    )
    fig.update_traces(
        textposition="outside",
        customdata=plot_df[["source_label", "price_text", "sold_text"]].to_numpy(),
        hovertemplate=(
            "Ürün: %{y}<br>Benzerlik: %{x:.3f}<br>"
            "Kaynak: %{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>"
        ),
    )
    fig.update_layout(
        height=max(260, 54 * len(plot_df)),
        margin=dict(l=8, r=8, t=8, b=8),
        legend_title_text="Kaynak",
    )
    st.plotly_chart(fig, width='stretch')

def _trend_snapshot(
    df: pd.DataFrame,
    *,
    time_col: str,
    metric_col: str,
    last_n: int = 8,
    agg: str = "mean",
) -> pd.DataFrame:
    if df.empty or time_col not in df.columns or metric_col not in df.columns:
        return pd.DataFrame(columns=[time_col, metric_col])
    work = df[[time_col, metric_col]].copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=[time_col, metric_col])
    if work.empty:
        return pd.DataFrame(columns=[time_col, metric_col])
    if agg == "median":
        out = work.groupby(time_col, as_index=False)[metric_col].median()
    elif agg == "max":
        out = work.groupby(time_col, as_index=False)[metric_col].max()
    else:
        out = work.groupby(time_col, as_index=False)[metric_col].mean()
    out = out.sort_values(time_col).tail(max(2, int(last_n)))
    return out.reset_index(drop=True)


def _trend_delta(latest: float, previous: float) -> str:
    if abs(previous) <= 1e-9:
        return "n/a"
    pct = ((latest - previous) / abs(previous)) * 100.0
    sign = "+" if pct >= 0 else ""
    arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "▶")
    return f"{arrow} {sign}{pct:.1f}%"


def _render_benchmark_indicators(metrics: dict[str, Any]) -> None:
    st.markdown("#### Hedef Kıyas Göstergeleri")
    target_risk = 0.50
    target_p95_delay = 1.0
    target_delay_orders = 50

    val_risk = float(metrics.get("avg_risk_score", 0.0))
    val_p95 = float(metrics.get("p95_predicted_delay_days", 0.0))
    val_orders = float(metrics.get("delay_risk_orders", 0.0))

    i1, i2, i3 = st.columns(3)

    with i1:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=val_risk,
                title={"text": "Ortalama Risk / Hedef"},
                number={"valueformat": ".3f"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#22c55e"},
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 3},
                        "thickness": 0.75,
                        "value": target_risk,
                    },
                },
            )
        )
        fig.update_layout(height=220, margin=dict(l=8, r=8, t=40, b=8))
        st.plotly_chart(fig, width='stretch')

    with i2:
        max_delay_axis = max(5.0, target_p95_delay * 4, val_p95 * 1.25)
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=val_p95,
                title={"text": "P95 Gecikme / Hedef (gün)"},
                number={"valueformat": ".2f"},
                gauge={
                    "axis": {"range": [0, max_delay_axis]},
                    "bar": {"color": "#38bdf8"},
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 3},
                        "thickness": 0.75,
                        "value": target_p95_delay,
                    },
                },
            )
        )
        fig.update_layout(height=220, margin=dict(l=8, r=8, t=40, b=8))
        st.plotly_chart(fig, width='stretch')

    with i3:
        max_order_axis = max(100.0, target_delay_orders * 2, val_orders * 1.25)
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=val_orders,
                title={"text": "Riskli Sipariş / Hedef"},
                number={"valueformat": ".0f"},
                gauge={
                    "axis": {"range": [0, max_order_axis]},
                    "bar": {"color": "#f59e0b"},
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 3},
                        "thickness": 0.75,
                        "value": target_delay_orders,
                    },
                },
            )
        )
        fig.update_layout(height=220, margin=dict(l=8, r=8, t=40, b=8))
        st.plotly_chart(fig, width='stretch')


def _ensure_state() -> None:
    if "chat_agent_profile" not in st.session_state:
        st.session_state["chat_agent_profile"] = "concierge"
    for profile in ["concierge", "operations"]:
        msg_key = f"chat_messages_{profile}"
        ctx_key = f"active_context_{profile}"
        queued_key = f"queued_prompt_{profile}"
        chart_key = f"chat_last_chart_{profile}"
        source_key = f"chat_source_mode_{profile}"
        short_key = f"chat_short_answer_mode_{profile}"
        context_chart_key = f"chat_show_context_chart_{profile}"
        if msg_key not in st.session_state:
            st.session_state[msg_key] = _default_chat_messages(profile)
        if ctx_key not in st.session_state:
            st.session_state[ctx_key] = {"order_id": None, "user_id": None}
        if queued_key not in st.session_state:
            st.session_state[queued_key] = None
        if chart_key not in st.session_state:
            st.session_state[chart_key] = []
        if source_key not in st.session_state:
            if profile == "concierge":
                st.session_state[source_key] = "thelook_only"
            else:
                st.session_state[source_key] = "all"
        if short_key not in st.session_state:
            st.session_state[short_key] = True
        if context_chart_key not in st.session_state:
            st.session_state[context_chart_key] = False
    if "gosterim_modu" not in st.session_state:
        st.session_state["gosterim_modu"] = "ozet"
    if "topic_lock" not in st.session_state:
        st.session_state["topic_lock"] = True
    if "show_chart_notes" not in st.session_state:
        st.session_state["show_chart_notes"] = False
    if "ops_churn_threshold" not in st.session_state:
        st.session_state["ops_churn_threshold"] = 0.65
    if "ops_delay_threshold" not in st.session_state:
        st.session_state["ops_delay_threshold"] = 3.0
    if "ops_churn_threshold_pending" not in st.session_state:
        st.session_state["ops_churn_threshold_pending"] = None
    if "ops_threshold_notice" not in st.session_state:
        st.session_state["ops_threshold_notice"] = ""
    if "sentinel_focus" not in st.session_state:
        st.session_state["sentinel_focus"] = {}
    if "geo_scroll_to_anchor" not in st.session_state:
        st.session_state["geo_scroll_to_anchor"] = False
    if "show_query_errors_quality" not in st.session_state:
        st.session_state["show_query_errors_quality"] = False
    if "main_view" not in st.session_state:
        st.session_state["main_view"] = "ops"
    if "ops_show_assistant_panel" not in st.session_state:
        st.session_state["ops_show_assistant_panel"] = False
    if "ops_fast_mode" not in st.session_state:
        st.session_state["ops_fast_mode"] = True
    if "quality_sub_view" not in st.session_state:
        st.session_state["quality_sub_view"] = "Model Performans"


def _suggest_follow_ups(
    mode: str,
    content: str,
    assistant_profile: str = "operations",
    contexts: list[dict[str, Any]] | None = None,
    source_mode: str = "all",
) -> list[str]:
    text = (content or "").lower()
    profile = str(assistant_profile or "").strip().lower()
    mode_norm = str(mode or "").strip().lower()
    source_mode_norm = str(source_mode or "all").strip().lower()
    contexts = contexts or []

    top_title = ""
    for ctx in contexts:
        if not isinstance(ctx, dict):
            continue
        candidate = str(ctx.get("title") or "").strip()
        if candidate:
            top_title = candidate
            break
    price_band = _chat_price_band(contexts)

    def _dedupe(items: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            key = str(item or "").strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(str(item).strip())
        return out

    if profile == "concierge":
        if mode_norm == "outfit_bundle":
            outfit_pool = [
                f"Bu kombini {price_band} fiyat bandında alternatif parçalarla yeniden kur." if price_band else "",
                "Aynı kombini spor/casual/formal olarak 3 farklı tarzda yeniden öner.",
                "Bu kombinde renk uyumunu açık ton ve koyu ton olarak iki seçenekle ver.",
                "Aynı kombinin yazlık ve kışlık versiyonunu karşılaştır.",
                f"'{top_title}' parçasını koruyup kalan iki parçayı değiştir." if top_title else "",
            ]
            return _dedupe(outfit_pool)[:3]
        if any(x in text for x in ["eşleşme bulunamadı", "guvenilir baglam bulunamadi", "ürün önerisi uretilemedi"]):
            fallback_pool = [
                "Aynı isteği daha geniş kategoriyle tekrar dene (ör. sneaker yerine ayakkabı).",
                f"Bu isteği bütçe aralığı vererek tekrar ara (ör. {price_band})." if price_band else "Bu isteği bütçe aralığı vererek tekrar ara (ör. 40-90).",
                "Aynı isteği marka/departman belirterek daralt (ör. women shorts).",
                "Sadece TheLook yerine Tümü kaynağıyla tekrar dene." if source_mode_norm == "thelook_only"
                else "Sadece TheLook kaynağıyla tekrar dene.",
            ]
            return _dedupe(fallback_pool)[:3]

        dynamic_pool = [
            f"'{top_title}' için renk ve beden çeşitliliğini özetle." if top_title else "",
            f"Bu önerileri {price_band} fiyat bandına göre optimize et." if price_band else "",
            "Aynı önerileri fiyat/performans önceliğiyle tekrar sırala.",
            "Aynı önerileri hızlı teslimat odaklı optimize et.",
            "Benzer 3 alternatifi iade oranı daha düşük olacak şekilde göster.",
            "Bu ürünleri günlük kombin halinde üst-alt ayakkabı olarak eşleştir.",
            "Bu önerileri kadın/erkek ayrımıyla yeniden filtrele.",
        ]
        return _dedupe(dynamic_pool)[:3]

    if mode_norm == "order_tracking":
        return _dedupe(
            [
                "Bu sipariş için gecikme riski var mı?",
                "Maliyet odaklı en düşük riskli aksiyon nedir?",
                "Bu siparişi churn riski etkisiyle birlikte değerlendir.",
                "Aynı sipariş için müşteri iletişim metnini oluştur.",
            ]
        )[:3]

    dynamic_ops = [
        "Aynı öneriyi maliyet odaklı yeniden sırala.",
        "Aynı öneriyi hız/teslimat odaklı optimize et.",
        "Aynı öneriyi churn riski etkisiyle ilişkilendir.",
        "Bu aksiyonlar için 24 saatlik uygulama planı çıkar.",
        "Yüksek riskli kayıtları etki seviyesine göre sırala.",
    ]
    if any(x in text for x in ["gecikme", "teslimat", "rota"]):
        dynamic_ops.insert(0, "Bu risk için alternatif taşıyıcı/rota önerisini çıkar.")
    return _dedupe(dynamic_ops)[:3]


def _render_section_buttons() -> str:
    options = [
        ("Özet Kartlar", "ozet"),
        ("Operasyon Grafikleri", "grafik"),
        ("Coğrafi Görünüm", "cografi"),
        ("Ürün/Moda Analizi", "moda"),
        ("Aksiyon Merkezi", "aksiyon"),
    ]
    cols = st.columns(len(options))
    for col, (label, code) in zip(cols, options):
        if col.button(
            label,
            width='stretch',
            type="primary" if st.session_state["gosterim_modu"] == code else "secondary",
            key=f"mode_btn_{code}",
        ):
            st.session_state["gosterim_modu"] = code
    return st.session_state["gosterim_modu"]


def _render_summary_section(churn_dist: pd.DataFrame, delay_dist: pd.DataFrame, category_df: pd.DataFrame) -> None:
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Müşteri Kaybı Riski Dağılımı")
        _render_source_badge("TheLook (vw_churn_training + churn_predictions)")
        if churn_dist.empty:
            st.info("Müşteri kaybı riski dağılım verisi bulunamadı.")
        else:
            data = churn_dist.copy()
            data["risk_band_tr"] = (
                data["risk_band"]
                .astype(str)
                .replace(
                    {
                        "Kritik": "Kritik",
                        "Yuksek": "Yüksek",
                        "Orta": "Orta",
                        "Dusuk": "Düşük",
                    }
                )
            )
            fig = px.bar(
                data,
                x="risk_band_tr",
                y="user_count",
                color="risk_band_tr",
                text="user_count",
                color_discrete_sequence=["#ef4444", "#f97316", "#f59e0b", "#22c55e"],
                labels={
                    "risk_band_tr": "Risk Seviyesi",
                    "user_count": "Kullanıcı Sayısı",
                },
            )
            fig.update_traces(
                hovertemplate="Risk seviyesi: %{x}<br>Kullanıcı: %{y:,}<br>Ortalama skor: %{customdata[0]:.3f}<extra></extra>",
                customdata=data[["avg_risk_score"]].to_numpy(),
            )
            fig.update_layout(height=340, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
            st.plotly_chart(fig, width='stretch')
            _render_chart_note(
                summary="Risk eşiğine göre müşteri kitlesinin hangi bantlarda yoğunlaştığını gösterir.",
                meaning="Orta/Kritik bant büyüdükçe retention aksiyonlarının önceliği artar.",
            )
            _render_export_buttons(
                data_df=data[["risk_band_tr", "user_count", "avg_risk_score"]],
                fig=fig,
                filename_prefix="churn_risk_dagilimi",
                key_prefix="churn_dist",
            )

    with chart_col2:
        st.markdown("#### Beklenen Gecikme Dağılımı")
        _render_source_badge("Olist (delay_predictions*)")
        if delay_dist.empty:
            st.info("Gecikme dağılım verisi bulunamadı.")
        else:
            hist_base = delay_dist.copy()
            raw_col, clip_col = st.columns(2)
            with raw_col:
                st.caption("Ham Tahmin (Kırpılmamış)")
                raw_fig = px.histogram(
                    hist_base,
                    x="predicted_delay_days_raw",
                    nbins=40,
                    color_discrete_sequence=["#38bdf8"],
                    labels={
                        "predicted_delay_days_raw": "Ham Tahmini Gecikme (Gün)",
                        "count": "Sipariş Sayısı",
                    },
                )
                raw_fig.update_traces(
                    hovertemplate="Ham tahmin: %{x:.2f} gün<br>Sipariş: %{y:,}<extra></extra>"
                )
                raw_fig.update_layout(height=310, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
                st.plotly_chart(raw_fig, width='stretch')
            with clip_col:
                st.caption("Operasyonel Tahmin (0'a Kırpılmış)")
                clip_fig = px.histogram(
                    hist_base,
                    x="predicted_delay_days",
                    nbins=40,
                    color_discrete_sequence=["#f97316"],
                    labels={
                        "predicted_delay_days": "Operasyonel Tahmini Gecikme (Gün)",
                        "count": "Sipariş Sayısı",
                    },
                )
                clip_fig.update_traces(
                    hovertemplate="Operasyonel tahmin: %{x:.2f} gün<br>Sipariş: %{y:,}<extra></extra>"
                )
                clip_fig.update_layout(height=310, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
                st.plotly_chart(clip_fig, width='stretch')
            st.caption(
                "Not: Ham model tahmininde negatif değerler olabilir. Operasyonel gösterimde bu değerler 0'a kırpılır."
            )
            _render_chart_note(
                summary="Ham dağılım modelin gerçek tahminlerini, operasyonel dağılım ise iş kuralına göre düzeltilmiş çıktıyı gösterir.",
                meaning="Operasyon kararlarında operasyonel dağılımı, model kalite analizinde ham dağılımı kullanmalısın.",
            )
            _render_export_buttons(
                data_df=delay_dist[["predicted_delay_days_raw", "predicted_delay_days", "customer_state", "seller_state"]]
                .rename(
                    columns={
                        "predicted_delay_days_raw": "ham_tahmin_gecikme_gun",
                        "predicted_delay_days": "operasyonel_tahmin_gecikme_gun",
                        "customer_state": "musteri_bolgesi",
                        "seller_state": "satici_bolgesi",
                    }
                )
                .head(5000),
                fig=clip_fig,
                filename_prefix="gecikme_dagilimi",
                key_prefix="delay_hist",
            )

    st.markdown("#### Kategori Performans Balon Grafiği")
    _render_source_badge("Olist (olist_order_items + olist_products)")
    if category_df.empty:
        st.info("Kategori performans verisi bulunamadı.")
    else:
        bubble = category_df.copy().head(25)
        fig = px.scatter(
            bubble,
            x="avg_price",
            y="avg_freight",
            size="sold_items",
            color="gross_revenue",
            hover_name="category",
                color_continuous_scale="Turbo",
                labels={
                    "avg_price": "Ortalama Fiyat",
                    "avg_freight": "Ortalama Kargo",
                    "sold_items": "Satış Adedi",
                    "gross_revenue": "Ciro",
                },
            )
        fig.update_traces(
            hovertemplate=(
                "Kategori: %{hovertext}<br>Ortalama fiyat: %{x:.2f}<br>Ortalama kargo: %{y:.2f}"
                "<br>Satış adedi: %{marker.size:,}<br>Ciro: %{marker.color:,.2f}<extra></extra>"
            )
        )
        fig.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8))
        st.plotly_chart(fig, width='stretch')
        _render_chart_note(
            summary="Kategori bazında fiyat, kargo, satış adedi ve ciroyu tek grafikte birleştirir.",
            meaning="Sağ alt bölge düşük fiyat/düşük kargo; büyük balonlar yüksek hacim anlamına gelir.",
        )
        _render_export_buttons(
            data_df=bubble[["category", "avg_price", "avg_freight", "sold_items", "gross_revenue"]],
            fig=fig,
            filename_prefix="kategori_balon_analizi",
            key_prefix="category_bubble",
        )


def _render_graph_section(delay_routes: pd.DataFrame, heatmap_df: pd.DataFrame, churn_seg: pd.DataFrame) -> None:
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.markdown("#### En Riskli Teslimat Rotaları")
        _render_source_badge("Olist (delay_predictions*)")
        if delay_routes.empty:
            st.info("Rota verisi bulunamadı.")
        else:
            routes = delay_routes.copy()
            routes["route"] = routes["seller_state"].fillna("NA") + " ➜ " + routes["customer_state"].fillna("NA")
            fig = px.bar(
                routes.head(15),
                x="avg_predicted_delay_days",
                y="route",
                orientation="h",
                color="order_count",
                color_continuous_scale="OrRd",
                labels={
                    "order_count": "Sipariş Adedi",
                    "avg_predicted_delay_days": "Ortalama Gecikme (Gün)",
                    "route": "Rota",
                },
            )
            fig.update_traces(
                hovertemplate=(
                    "Rota: %{y}<br>Ortalama gecikme: %{x:.2f} gün"
                    "<br>Sipariş adedi: %{marker.color:,}<extra></extra>"
                )
            )
            fig.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8), yaxis_title="")
            fig.update_xaxes(title="Ortalama Tahmini Gecikme (Gün)")
            fig.update_yaxes(title="Rota")
            st.plotly_chart(fig, width='stretch')
            _render_chart_note(
                summary="Satıcı-müşteri rota çiftlerinde ortalama gecikmesi yüksek hatları sıralar.",
                meaning="Üst sıralardaki rotalarda taşıyıcı/depo kapasite iyileştirmesi en yüksek etkiyi üretir.",
            )
            _render_export_buttons(
                data_df=routes[["route", "avg_predicted_delay_days", "order_count"]].head(20),
                fig=fig,
                filename_prefix="riskli_teslimat_rotalari",
                key_prefix="route_bar",
            )

    with row1_col2:
        st.markdown("#### Müşteri Kaybı Riski ve Değer Segmentleri")
        _render_source_badge("TheLook (vw_churn_training + churn_predictions)")
        if churn_seg.empty:
            st.info("Müşteri kaybı segment verisi bulunamadı.")
        else:
            fig = px.scatter(
                churn_seg,
                x="avg_days_since_last_order",
                y="avg_risk_score",
                size="user_count",
                color="gross_revenue_180d",
                hover_name="traffic_source",
                color_continuous_scale="Viridis",
                labels={
                    "avg_days_since_last_order": "Son Siparişten Geçen Gün",
                    "avg_risk_score": "Ortalama Risk Skoru",
                    "gross_revenue_180d": "180 Günlük Ciro",
                },
            )
            fig.update_traces(
                hovertemplate=(
                    "Kanal: %{hovertext}<br>Ortalama risk: %{y:.3f}<br>Gecen gün: %{x:.1f}"
                    "<br>Kullanıcı: %{marker.size:,}<br>180g ciro: %{marker.color:,.2f}<extra></extra>"
                )
            )
            fig.update_layout(height=420, margin=dict(l=8, r=8, t=10, b=8))
            st.plotly_chart(fig, width='stretch')
            _render_chart_note(
                summary="Kanal bazında risk, değer ve müşteri büyüklüğünü birlikte gösterir.",
                meaning="Yukarıda ve büyük balonlar: yüksek risk + yüksek değer, öncelikli müdahale adayıdır.",
            )
            _render_export_buttons(
                data_df=churn_seg[
                    ["traffic_source", "user_count", "avg_risk_score", "avg_days_since_last_order", "gross_revenue_180d"]
                ],
                fig=fig,
                filename_prefix="churn_deger_segmentleri",
                key_prefix="churn_segment_bubble",
            )

    st.markdown("#### Satıcı ➜ Müşteri Isı Haritası (Ortalama Gecikme)")
    _render_source_badge("Olist (delay_predictions*)")
    if heatmap_df.empty:
        st.info("Isı haritası verisi bulunamadı.")
    else:
        max_delay = float(heatmap_df["avg_predicted_delay_days"].quantile(0.95))
        fig = px.density_heatmap(
            heatmap_df,
            x="seller_state",
            y="customer_state",
            z="avg_predicted_delay_days",
            histfunc="avg",
            color_continuous_scale=[
                (0.0, "#0b1020"),
                (0.15, "#1e293b"),
                (0.35, "#334155"),
                (0.55, "#f59e0b"),
                (0.75, "#f97316"),
                (1.0, "#ef4444"),
            ],
            range_color=[0.0, max(0.5, max_delay)],
            labels={
                "seller_state": "Satıcı Bölgesi",
                "customer_state": "Müşteri Bölgesi",
                "avg_predicted_delay_days": "Ortalama Gecikme",
            },
        )
        fig.update_traces(
            hovertemplate=(
                "Satıcı: %{x}<br>Müşteri: %{y}<br>Ortalama gecikme: %{z:.2f} gün<extra></extra>"
            )
        )
        fig.update_coloraxes(colorbar_title_text="Ortalama Gecikme (Gün)")
        fig.update_layout(height=430, margin=dict(l=8, r=8, t=10, b=8))
        st.plotly_chart(fig, width='stretch')
        _render_chart_note(
            summary="Rota matrisinde gecikme yoğunluğunu kontrastlı renklerle gösterir.",
            meaning="Koyu/sıcak hücreler operasyon darboğazı olan rota çiftlerini işaret eder.",
        )
        _render_export_buttons(
            data_df=heatmap_df[["seller_state", "customer_state", "avg_predicted_delay_days", "order_count"]],
            fig=fig,
            filename_prefix="satici_musteri_isi_haritasi",
            key_prefix="heatmap_routes",
        )


def _render_fashion_section(fashion_df: pd.DataFrame, top_products_df: pd.DataFrame) -> None:
    st.markdown("#### TheLook Ürün/Moda Analizi")
    _render_source_badge("TheLook (thelook_products_clean + thelook_order_items_clean)")
    if fashion_df.empty and top_products_df.empty:
        st.info("TheLook moda analizi için yeterli veri bulunamadı.")
        return

    fashion_view = fashion_df.copy()
    top_view = top_products_df.copy()

    filter_col1, filter_col2, filter_col3 = st.columns([1.3, 1.4, 1.0])
    department_options = []
    if not top_view.empty and "department" in top_view.columns:
        department_options = sorted(
            [str(dep) for dep in top_view["department"].dropna().astype(str).unique().tolist() if str(dep).strip()]
        )
    with filter_col1:
        selected_departments = st.multiselect(
            "Departman filtresi",
            options=department_options,
            default=[],
            key="fashion_department_filter",
            help="Boş bırakılırsa tüm departmanlar gösterilir.",
            placeholder="Tüm departmanlar",
        )
    with filter_col2:
        category_query = st.text_input(
            "Kategori/ürün ara",
            value="",
            key="fashion_category_search",
            placeholder="Örn: sneaker, jeans, shorts",
        ).strip().lower()
    with filter_col3:
        min_sold_items = st.slider(
            "Min. satış adedi",
            min_value=0,
            max_value=20,
            value=5,
            step=1,
            key="fashion_min_sold_filter",
        )

    if selected_departments:
        if "department" in fashion_view.columns:
            fashion_view = fashion_view[fashion_view["department"].astype(str).isin(selected_departments)]
        if "department" in top_view.columns:
            top_view = top_view[top_view["department"].astype(str).isin(selected_departments)]

    if category_query:
        if "category" in fashion_view.columns:
            fashion_view = fashion_view[
                fashion_view["category"].astype(str).str.lower().str.contains(category_query, regex=False)
            ]
        if {"category", "product_name"}.issubset(top_view.columns):
            category_mask = top_view["category"].astype(str).str.lower().str.contains(category_query, regex=False)
            product_mask = top_view["product_name"].astype(str).str.lower().str.contains(category_query, regex=False)
            top_view = top_view[category_mask | product_mask]
        elif "category" in top_view.columns:
            top_view = top_view[top_view["category"].astype(str).str.lower().str.contains(category_query, regex=False)]
        elif "product_name" in top_view.columns:
            top_view = top_view[top_view["product_name"].astype(str).str.lower().str.contains(category_query, regex=False)]

    if min_sold_items > 0:
        if "sold_items" in fashion_view.columns:
            fashion_view = fashion_view[pd.to_numeric(fashion_view["sold_items"], errors="coerce").fillna(0) >= min_sold_items]
        if "sold_items" in top_view.columns:
            top_view = top_view[pd.to_numeric(top_view["sold_items"], errors="coerce").fillna(0) >= min_sold_items]

    if not top_products_df.empty and top_view.empty:
        st.warning("Seçilen filtrelerle ürün kaydı bulunamadı. Filtreleri genişleterek tekrar deneyin.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Departman Bazlı Ciro")
        if fashion_view.empty:
            st.info("Departman kırılımı bulunamadı.")
        else:
            dep = (
                fashion_view.groupby("department", as_index=False)
                .agg(
                    gross_revenue=("gross_revenue", "sum"),
                    sold_items=("sold_items", "sum"),
                )
                .sort_values("gross_revenue", ascending=False)
                .head(12)
            )
            fig = px.bar(
                dep,
                x="department",
                y="gross_revenue",
                color="sold_items",
                color_continuous_scale="Sunset",
                labels={
                    "department": "Departman",
                    "gross_revenue": "Ciro",
                    "sold_items": "Satış Adedi",
                },
            )
            fig.update_traces(
                hovertemplate="Departman: %{x}<br>Ciro: %{y:,.2f}<br>Satış: %{marker.color:,.0f}<extra></extra>"
            )
            fig.update_layout(height=360, margin=dict(l=8, r=8, t=8, b=8))
            st.plotly_chart(fig, width='stretch')
            _render_chart_note(
                summary="Departman bazında gelir ve satış hacmini karşılaştırır.",
                meaning="Yüksek ciro + yüksek hacim alanları kampanya için ana odak noktasıdır.",
            )
            _render_export_buttons(
                data_df=dep,
                fig=fig,
                filename_prefix="thelook_departman_ciro",
                key_prefix="thelook_department",
            )

    with c2:
        st.markdown("##### Kategori Performans Matrisi")
        if fashion_view.empty:
            st.info("Kategori matrisi için veri bulunamadı.")
        else:
            cat = fashion_view.copy().sort_values("gross_revenue", ascending=False).head(30)
            fig = px.scatter(
                cat,
                x="avg_sale_price",
                y="return_rate",
                size="sold_items",
                color="gross_revenue",
                hover_name="category",
                color_continuous_scale="Turbo",
                labels={
                    "avg_sale_price": "Ortalama Satış Fiyatı",
                    "return_rate": "İade Oranı",
                    "sold_items": "Satış Adedi",
                    "gross_revenue": "Ciro",
                },
            )
            fig.update_traces(
                hovertemplate=(
                    "Kategori: %{hovertext}<br>Ortalama fiyat: %{x:.2f}<br>Iade orani: %{y:.2%}"
                    "<br>Satış: %{marker.size:,.0f}<br>Ciro: %{marker.color:,.2f}<extra></extra>"
                )
            )
            fig.update_layout(height=360, margin=dict(l=8, r=8, t=8, b=8))
            st.plotly_chart(fig, width='stretch')
            _render_chart_note(
                summary="Kategori bazında fiyat, iade oranı, satış hacmi ve ciroyu birleştirir.",
                meaning="Düşük iade ve yüksek ciro kesişimi ürün önerilerinde daha güvenli seçim verir.",
            )
            _render_export_buttons(
                data_df=cat[
                    ["department", "category", "sold_items", "gross_revenue", "avg_sale_price", "avg_retail_price", "return_rate"]
                ],
                fig=fig,
                filename_prefix="thelook_kategori_matrisi",
                key_prefix="thelook_category_matrix",
            )

    st.markdown("##### En Güçlü TheLook Ürünleri")
    if top_view.empty:
        st.info("Ürün detay tablosu bulunamadı.")
        return

    if "department" in top_view.columns:
        department_count = top_view["department"].astype(str).nunique()
        if department_count == 1 and not selected_departments:
            only_dep = str(top_view["department"].astype(str).iloc[0])
            st.caption(
                f"Not: Bu görünümde tek departman öne çıkıyor ({only_dep}). "
                "Farklı departman görmek için filtreyi genişletebilirsiniz."
            )

    product_view = top_view.copy()
    product_view["return_rate"] = product_view["return_rate"].apply(lambda v: float(v) if pd.notna(v) else 0.0) * 100.0
    product_view = _rename_for_ui(
        product_view,
        {
            "product_name": "Ürün",
            "brand": "Marka",
            "department": "Departman",
            "category": "Kategori",
            "sold_items": "Satış Adedi",
            "gross_revenue": "Ciro",
            "avg_sale_price": "Ort. Satış Fiyatı",
            "avg_ship_to_delivery_days": "Ort. Sevkiyat->Teslim (Gün)",
            "return_rate": "İade Oranı (%)",
        },
    )
    st.dataframe(
        product_view.head(40),
        width='stretch',
        hide_index=True,
        column_config={
            "Satış Adedi": st.column_config.NumberColumn("Satış Adedi", format="%d"),
            "Ciro": st.column_config.NumberColumn("Ciro", format="%.2f"),
            "Ort. Satış Fiyatı": st.column_config.NumberColumn("Ort. Satış Fiyatı", format="%.2f"),
            "Ort. Sevkiyat->Teslim (Gün)": st.column_config.NumberColumn("Ort. Sevkiyat->Teslim (Gün)", format="%.2f"),
            "İade Oranı (%)": st.column_config.NumberColumn("İade Oranı (%)", format="%.2f"),
        },
    )


def _render_geo_section(
    map_df: pd.DataFrame,
    delay_routes: pd.DataFrame,
    focus_delay: dict[str, Any] | None = None,
) -> None:
    st.markdown('<div id="geo-map-anchor"></div>', unsafe_allow_html=True)
    focus_delay = focus_delay or {}
    focus_order_id = str(focus_delay.get("order_id") or "").strip()
    focus_customer_state = str(focus_delay.get("customer_state") or "").strip().upper()
    focus_seller_state = str(focus_delay.get("seller_state") or "").strip().upper()

    if focus_order_id:
        focus_delay_days = float(focus_delay.get("predicted_delay_days") or 0.0)
        st.info(
            "Sentinel odağı aktif | "
            f"Sipariş: {focus_order_id} | "
            f"Müşteri Bölgesi: {focus_customer_state or '-'} | "
            f"Satıcı Bölgesi: {focus_seller_state or '-'} | "
            f"Tahmini Gecikme: {focus_delay_days:.2f} gün"
        )
        if st.button("Harita odağını temizle", key="clear_focus_in_geo", width='stretch'):
            st.session_state["sentinel_focus"] = {}
            st.rerun()

    st.markdown("#### Eyalet Bazlı Teslimat Risk Haritası")
    _render_source_badge("Olist (delay_predictions* + olist_geolocation)")
    if map_df.empty:
        st.info("Harita için yeterli koordinatlı veri bulunamadı. Coğrafi analiz bu veri setinde sınırlı.")
    else:
        map_df = map_df.copy()
        map_df["state_code"] = map_df["state_code"].astype(str).str.upper()
        map_df["onerilen_aksiyon"] = map_df.apply(
            lambda r: (
                "Kritik rota: alternatif taşıyıcı + proaktif müşteri bilgilendirmesi"
                if float(r.get("avg_predicted_delay_days") or 0.0) >= 3.0
                else "Standart operasyon takibi"
            ),
            axis=1,
        )
        fig = px.scatter_geo(
            map_df,
            lat="lat",
            lon="lon",
            size="order_count",
            color="avg_predicted_delay_days",
            hover_name="state_code",
            scope="south america",
            color_continuous_scale="Plasma",
            projection="natural earth",
                labels={
                    "avg_predicted_delay_days": "Ortalama Gecikme (Gün)",
                    "order_count": "Sipariş Sayısı",
                },
            )
        fig.update_traces(
            hovertemplate=(
                "Eyalet: %{hovertext}<br>Ortalama gecikme: %{marker.color:.2f} gün"
                "<br>Sipariş adedi: %{marker.size:,}<br>Aksiyon: %{customdata[0]}<extra></extra>"
            )
        )
        fig.update_traces(customdata=map_df[["onerilen_aksiyon"]].to_numpy())
        fig.update_layout(
            height=520,
            margin=dict(l=8, r=8, t=10, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_coloraxes(colorbar_title="Ortalama Gecikme (Gün)")
        fig.update_geos(
            bgcolor="rgba(0,0,0,0)",
            showland=True,
            landcolor="#1f2937",
            showocean=True,
            oceancolor="#0b1220",
            showlakes=True,
            lakecolor="#0b1220",
            showcountries=True,
            countrycolor="#64748b",
            showcoastlines=True,
            coastlinecolor="#64748b",
        )

        focus_pairs = [
            (focus_customer_state, "Müşteri Bölgesi"),
            (focus_seller_state, "Satıcı Bölgesi"),
        ]
        focus_rows: list[dict[str, Any]] = []
        missing_focus_states: list[str] = []
        auto_center_applied = False
        for state_code, role in focus_pairs:
            if not state_code:
                continue
            state_rows = map_df[map_df["state_code"] == state_code]
            if state_rows.empty:
                missing_focus_states.append(state_code)
                continue
            best = state_rows.sort_values("order_count", ascending=False).iloc[0]
            focus_rows.append(
                {
                    "state_code": state_code,
                    "focus_role": role,
                    "lat": float(best["lat"]),
                    "lon": float(best["lon"]),
                    "order_count": int(best["order_count"]),
                    "avg_predicted_delay_days": float(best["avg_predicted_delay_days"]),
                }
            )

        if focus_rows:
            focus_df = pd.DataFrame(focus_rows)
            focus_df = focus_df.drop_duplicates(subset=["state_code", "focus_role"], keep="first")
            center_lat = float(focus_df["lat"].mean())
            center_lon = float(focus_df["lon"].mean())
            lat_spread = float(focus_df["lat"].max() - focus_df["lat"].min()) if len(focus_df) > 1 else 0.0
            lon_spread = float(focus_df["lon"].max() - focus_df["lon"].min()) if len(focus_df) > 1 else 0.0
            spread = max(lat_spread, lon_spread)
            if len(focus_df) == 1:
                projection_scale = 4.2
            elif spread <= 3.0:
                projection_scale = 3.8
            elif spread <= 8.0:
                projection_scale = 3.1
            elif spread <= 15.0:
                projection_scale = 2.5
            else:
                projection_scale = 2.0
            fig.update_geos(
                center={"lat": center_lat, "lon": center_lon},
                projection_scale=projection_scale,
            )
            auto_center_applied = True
            role_colors = {
                "Müşteri Bölgesi": "#22d3ee",
                "Satıcı Bölgesi": "#f97316",
            }
            fig.add_trace(
                go.Scattergeo(
                    lat=focus_df["lat"],
                    lon=focus_df["lon"],
                    mode="markers+text",
                    text=focus_df["state_code"],
                    textposition="top center",
                    name="Sentinel odağı",
                    marker=dict(
                        size=[30 if role == "Müşteri Bölgesi" else 26 for role in focus_df["focus_role"]],
                        color=[role_colors.get(role, "#e2e8f0") for role in focus_df["focus_role"]],
                        line=dict(color="#f8fafc", width=1.2),
                        symbol="diamond",
                        opacity=0.96,
                    ),
                    customdata=focus_df[["focus_role", "order_count", "avg_predicted_delay_days"]].to_numpy(),
                    hovertemplate=(
                        "Bölge: %{text}<br>Rol: %{customdata[0]}<br>"
                        "Sipariş: %{customdata[1]:,}<br>"
                        "Ortalama gecikme: %{customdata[2]:.2f} gün<extra></extra>"
                    ),
                )
            )
        if missing_focus_states:
            st.caption(
                "Not: Seçili siparişteki bazı bölgeler harita eşiklerinde görünmedi: "
                + ", ".join(sorted(set(missing_focus_states)))
            )
        if auto_center_applied:
            st.caption("Harita, seçili sipariş odağına göre otomatik merkezlendi.")

        st.plotly_chart(fig, width='stretch')
        _render_chart_note(
            summary="Eyalet bazında sipariş yoğunluğu ve ortalama gecikme riskini birlikte gösterir.",
            meaning="Büyük ve sıcak renkli noktalar, gecikme azaltma aksiyonlarının önceliklendirilmesi gereken bölgelerdir.",
        )
        _render_export_buttons(
            data_df=map_df[["state_code", "order_count", "avg_predicted_delay_days", "lat", "lon"]],
            fig=fig,
            filename_prefix="eyalet_bazli_risk_haritasi",
            key_prefix="geo_map",
        )

    st.markdown("#### Bölgesel Risk Özeti")
    _render_source_badge("Olist (delay_predictions*)")
    if delay_routes.empty:
        st.info("Bölgesel risk özeti verisi bulunamadı.")
    else:
        summary_work = delay_routes.copy()
        summary_work["weighted_delay"] = summary_work["avg_predicted_delay_days"] * summary_work["order_count"]
        summary = (
            summary_work.groupby("customer_state", as_index=False)
            .agg(
                toplam_siparis=("order_count", "sum"),
                toplam_agirlikli_gecikme=("weighted_delay", "sum"),
            )
            .assign(
                ortalama_gecikme=lambda d: d["toplam_agirlikli_gecikme"] / d["toplam_siparis"].clip(lower=1)
            )
        )
        summary = summary[summary["toplam_siparis"] >= 30]
        if summary.empty:
            summary = (
                summary_work.groupby("customer_state", as_index=False)
                .agg(
                    toplam_siparis=("order_count", "sum"),
                    toplam_agirlikli_gecikme=("weighted_delay", "sum"),
                )
                .assign(
                    ortalama_gecikme=lambda d: d["toplam_agirlikli_gecikme"] / d["toplam_siparis"].clip(lower=1)
                )
            )
            st.caption("Not: Min. 30 sipariş filtresiyle kayıt kalmadığı için tüm bölgeler gösteriliyor.")
        else:
            st.caption("Not: Bölgesel özet, outlier etkisini azaltmak için min. 30 sipariş filtresiyle hesaplandı.")
        summary = summary.sort_values("ortalama_gecikme", ascending=False).head(15)
        summary = summary.rename(
            columns={
                "customer_state": "Müşteri Bölgesi",
                "toplam_siparis": "Toplam Sipariş",
                "ortalama_gecikme": "Ortalama Gecikme (Gün)",
            }
        )
        summary["Toplam Sipariş"] = pd.to_numeric(summary["Toplam Sipariş"], errors="coerce").fillna(0).astype(int)
        summary["Ortalama Gecikme (Gün)"] = pd.to_numeric(
            summary["Ortalama Gecikme (Gün)"], errors="coerce"
        ).round(3)
        st.dataframe(
            summary[["Müşteri Bölgesi", "Toplam Sipariş", "Ortalama Gecikme (Gün)"]],
            width='stretch',
            hide_index=True,
            column_config={
                "Toplam Sipariş": st.column_config.NumberColumn("Toplam Sipariş", format="%d"),
                "Ortalama Gecikme (Gün)": st.column_config.NumberColumn("Ortalama Gecikme (Gün)", format="%.3f"),
            },
        )

    if bool(st.session_state.get("geo_scroll_to_anchor")):
        _scroll_to_anchor("geo-map-anchor")
        st.session_state["geo_scroll_to_anchor"] = False


def _render_action_section(
    churn_threshold: float,
    delay_threshold: float,
    delay_model_source: str,
    *,
    fast_mode: bool = True,
) -> None:
    st.markdown("#### Sentinel Destekli Operasyon Aksiyonları")
    bq = get_bq_client()
    sentinel = get_sentinel_agent()

    col_left, col_right = st.columns(2)

    with col_left:
        st.caption("Yüksek churn riski müşteriler")
        churn_limit = 25 if fast_mode else 50
        churn_df = fetch_high_risk_customers(threshold=churn_threshold, limit=churn_limit)
        if churn_df.empty:
            st.info("Bu eşik için churn kaydı bulunamadı.")
            fallback_threshold = round(max(0.50, churn_threshold - 0.05), 2)
            if fallback_threshold < churn_threshold:
                st.caption(f"Öneri: Eşiği {fallback_threshold:.2f} değerine çekerek görünüm genişletilebilir.")
                if st.button(f"Eşiği {fallback_threshold:.2f} için dene", width='stretch'):
                    preview = fetch_high_risk_customers(threshold=fallback_threshold, limit=12 if fast_mode else 20)
                    if preview.empty:
                        st.warning("Daha düşük eşikte de kayıt bulunamadı.")
                    else:
                        st.session_state["ops_churn_threshold_pending"] = float(fallback_threshold)
                        st.session_state["ops_threshold_notice"] = (
                            f"{len(preview)} kayıt bulundu. Churn eşiği otomatik olarak {fallback_threshold:.2f} değerine ayarlandı."
                        )
                        fetch_ops_metrics.clear()
                        fetch_high_risk_customers.clear()
                        st.rerun()
        else:
            churn_map = {
                "user_id": "Kullanıcı Kimliği",
                "predicted_label": "Tahmin Etiketi",
                "risk_score": "Risk Skoru",
                "calibrated_risk_score": "Kalibre Risk Skoru",
                "days_since_last_order": "Son Siparişten Geçen Gün",
                "order_count_90d": "90 Gün Sipariş Adedi",
                "gross_revenue_180d": "180 Gün Ciro",
                "sessions_90d": "90 Gün Oturum",
                "scored_at": "Skorlama Zamanı",
                "risk_band": "Risk Bandı",
                "recommended_action": "Önerilen Aksiyon",
            }
            churn_inverse = {v: k for k, v in churn_map.items()}
            churn_edit = _rename_for_ui(_prepare_editor_frame(churn_df), churn_map)
            churn_edit.insert(0, "seç", False)
            churn_editor_key = f"churn_editor_advanced_{int(round(churn_threshold * 100))}"
            churn_edit = _render_safe_data_editor(
                churn_edit,
                key=churn_editor_key,
            )
            selected = churn_edit[churn_edit["seç"]]
            if len(selected) > 1:
                st.info("Birden fazla müşteri seçildi. Sentinel analizi için lütfen tek satır seçin.")
            if st.button("Seçili müşteri için churn aksiyonu üret", width='stretch'):
                if selected.empty:
                    st.warning("Önce tablodan bir satır seçin.")
                elif len(selected) > 1:
                    st.warning("Birden fazla satır seçildi. Lütfen yalnızca tek müşteri seçin.")
                else:
                    row_display = selected.iloc[0].drop(labels=["seç"]).to_dict()
                    row = {churn_inverse.get(k, k): v for k, v in row_display.items()}
                    verdict = sentinel.analyze_churn(row=row)
                    st.success(
                        f"Risk etiketi: {verdict['risk_label']} | "
                        f"Etki: {verdict.get('impact_level', '-')} | "
                        f"Pencere: {verdict.get('expected_outcome_window', '-')} | "
                        f"Güven: {verdict['confidence']:.2f}"
                    )
                    st.write(verdict["narrative"])
                    _render_sentinel_confidence_details(verdict)

    with col_right:
        st.caption("Yüksek teslimat gecikme riski siparişler")
        delay_limit = 25 if fast_mode else 50
        delay_df = fetch_delay_risk_orders(
            threshold=delay_threshold,
            limit=delay_limit,
            table_name=delay_model_source,
        )
        if delay_df.empty:
            st.info("Bu eşik için gecikme kaydı bulunamadı.")
        else:
            delay_map = {
                "order_id": "Sipariş Kimliği",
                "predicted_delay_days": "Tahmini Gecikme (Gün)",
                "customer_state": "Müşteri Bölgesi",
                "seller_state": "Satıcı Bölgesi",
                "promised_delivery_days": "Taahhüt Teslim Süresi (Gün)",
                "item_count": "Ürün Adedi",
                "total_payment_value": "Toplam Ödeme",
                "scored_at": "Skorlama Zamanı",
                "model_source": "Model Kaynağı",
                "risk_band": "Risk Bandı",
                "recommended_action": "Önerilen Aksiyon",
            }
            delay_inverse = {v: k for k, v in delay_map.items()}
            delay_edit = _rename_for_ui(_prepare_editor_frame(delay_df), delay_map)
            delay_edit.insert(0, "seç", False)
            delay_editor_key = (
                f"delay_editor_advanced_{re.sub(r'[^a-zA-Z0-9_]+', '_', str(delay_model_source))}_"
                f"{int(round(delay_threshold * 10))}"
            )
            delay_edit = _render_safe_data_editor(
                delay_edit,
                key=delay_editor_key,
            )
            selected = delay_edit[delay_edit["seç"]]
            if len(selected) > 1:
                st.info("Birden fazla sipariş seçildi. Sentinel analizi için lütfen tek satır seçin.")
            if st.button("Seçili sipariş için gecikme aksiyonu üret", width='stretch'):
                if selected.empty:
                    st.warning("Önce tablodan bir satır seçin.")
                elif len(selected) > 1:
                    st.warning("Birden fazla satır seçildi. Lütfen yalnızca tek sipariş seçin.")
                else:
                    row_display = selected.iloc[0].drop(labels=["seç"]).to_dict()
                    row = {delay_inverse.get(k, k): v for k, v in row_display.items()}
                    verdict = sentinel.analyze_delay(row=row)
                    st.session_state["sentinel_focus"] = {
                        "order_id": str(row.get("order_id") or ""),
                        "customer_state": str(row.get("customer_state") or "").strip().upper(),
                        "seller_state": str(row.get("seller_state") or "").strip().upper(),
                        "predicted_delay_days": float(row.get("predicted_delay_days") or 0.0),
                        "risk_label": str(verdict.get("risk_label") or ""),
                        "scored_at": row.get("scored_at"),
                    }
                    st.success(
                        f"Risk etiketi: {verdict['risk_label']} | "
                        f"Etki: {verdict.get('impact_level', '-')} | "
                        f"Pencere: {verdict.get('expected_outcome_window', '-')} | "
                        f"Güven: {verdict['confidence']:.2f}"
                    )
                    st.write(verdict["narrative"])
                    _render_sentinel_confidence_details(verdict)
                    st.caption("Seçili sipariş coğrafi görünümde vurgulanmak üzere odağa alındı.")

        focus = st.session_state.get("sentinel_focus") or {}
        if focus.get("order_id"):
            st.caption(
                "Harita odağı: "
                f"{focus.get('order_id')} | "
                f"{focus.get('seller_state') or '-'} ➜ {focus.get('customer_state') or '-'}"
            )
            open_col, clear_col = st.columns([3, 1])
            with open_col:
                if st.button("Seçili siparişi haritada aç", key="open_focus_map", width='stretch'):
                    st.session_state["gosterim_modu"] = "cografi"
                    st.session_state["geo_scroll_to_anchor"] = True
                    st.rerun()
            with clear_col:
                if st.button("Temizle", key="clear_focus_map", width='stretch'):
                    st.session_state["sentinel_focus"] = {}
                    st.rerun()

    st.markdown("#### Güvenlik Uyarıları")
    warnings = bq.get_security_warnings()
    if not warnings:
        st.success("Aktif güvenlik uyarısı bulunmuyor.")
    else:
        for warning in warnings:
            st.warning(warning)


def _render_operations_panel() -> None:
    st.subheader("Operasyon Panosu")
    st.caption("Filtreleri belirleyip butonlardan görünüm modunu değiştirerek metrik, grafik ve aksiyon katmanlarını inceleyebilirsiniz.")
    pending_churn_threshold = st.session_state.get("ops_churn_threshold_pending")
    if pending_churn_threshold is not None:
        try:
            st.session_state["ops_churn_threshold"] = float(pending_churn_threshold)
        except Exception:
            pass
        st.session_state["ops_churn_threshold_pending"] = None

    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1])
    with ctrl1:
        churn_threshold = st.slider(
            "Churn risk eşiği",
            min_value=0.50,
            max_value=0.95,
            step=0.05,
            key="ops_churn_threshold",
            help="Müşteriyi riskli kabul etmek için minimum skor.",
        )
    with ctrl2:
        delay_threshold = st.slider(
            "Gecikme risk eşiği (gün)",
            min_value=1.0,
            max_value=15.0,
            step=0.5,
            key="ops_delay_threshold",
            help="Siparişi riskli kabul etmek için minimum tahmini gecikme.",
        )
    with ctrl3:
        st.toggle(
            "Grafik notlarını göster",
            key="show_chart_notes",
            help="Kapalı olduğunda uzun açıklama kutuları gizlenir.",
        )
        st.toggle(
            "Hızlı etkileşim modu",
            key="ops_fast_mode",
            help="Açıkken ağır bölümler optimize edilir; panel geçişi ve chatbot etkileşimi hızlanır.",
        )
        st.caption("Grafiklerde kaynak etiketi görünür. Butonlardan görünüm modunu değiştirin.")
    notice = str(st.session_state.get("ops_threshold_notice") or "").strip()
    if notice:
        st.success(notice)
        st.session_state["ops_threshold_notice"] = ""

    metrics = fetch_ops_metrics(churn_threshold=churn_threshold, delay_threshold=delay_threshold)
    delay_model_source = str(metrics.get("delay_model_source") or "")
    delay_model_source_label = str(metrics.get("delay_model_source_label") or delay_model_source or "-")
    model_source = delay_model_source or "-"
    model_last_update = _fmt_utc(metrics.get("delay_model_last_update_utc"))
    model_version = str(metrics.get("delay_model_version") or "-")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Yüksek riskli müşteri",
        f"{metrics.get('high_risk_users', 0):,}",
        help="Yalnızca seçilen churn eşiğinin üzerinde kalan müşteri sayısı.",
    )
    k2.metric(
        "Ortalama risk skoru",
        f"{metrics.get('avg_risk_score', 0.0):.3f}",
        help="Tüm skorlu müşteri havuzunun ortalama churn skoru.",
    )
    k3.metric(
        "Gecikme riski sipariş",
        f"{metrics.get('delay_risk_orders', 0):,}",
        help="Seçilen gecikme eşiğini aşan sipariş sayısı.",
    )
    k4.metric(
        "P95 gecikme (operasyonel)",
        f"{metrics.get('p95_predicted_delay_days', 0.0):.2f} gün",
        help="Operasyonel (negatifler 0'a kırpılmış) gecikme dağılımında %95 persentil değeri.",
    )
    st.info(
        "Model Kaynağı: "
        f"{delay_model_source_label} | Tablo: `{model_source}` | "
        f"Sürüm: {model_version} | Son skorlama (UTC): {model_last_update}"
    )

    notes: list[str] = [
        "Yüksek riskli müşteri: yalnızca seçili churn eşiğinin üstündeki kullanıcıları sayar.",
        "Gecikme riski sipariş: seçili gecikme eşiğini aşan sipariş adedidir.",
        "P95 gecikme: operasyonel dağılımda (negatifler 0'a kırpıldıktan sonra) %95 persentil değerdir.",
    ]
    raw_p95 = float(metrics.get("p95_predicted_delay_days_raw", 0.0))
    notes.append(f"Ham P95 gecikme (kırpılmamış): {raw_p95:.2f} gün")
    if raw_p95 > float(metrics.get("p95_predicted_delay_days", 0.0)) + 0.25:
        notes.append("Ham ve operasyonel P95 farkı yüksek: negatif tahminler dağılımı aşağı çekiyor olabilir.")
    if float(metrics.get("p95_predicted_delay_days", 0.0)) <= 0.01 and int(metrics.get("delay_risk_orders", 0)) > 0:
        notes.append(
            "P95 değerinin düşük görünmesi mümkün: siparişlerin çoğu 0/erken teslim segmentinde olabilir, riskli siparişler kuyruğun küçük kısmında kalır."
        )
    positive_ratio = float(metrics.get("positive_delay_ratio", 0.0))
    notes.append(f"Pozitif gecikme oranı: %{positive_ratio * 100:.2f}")
    if notes:
        st.info("\n".join([f"- {n}" for n in notes]))

    fast_mode = bool(st.session_state.get("ops_fast_mode", True))
    if fast_mode:
        st.caption("Hızlı etkileşim modu aktif: ağır KPI alt panelleri optimize edildi.")
    else:
        _render_benchmark_indicators(metrics)

        st.markdown("#### Otomatik Günlük Özet Raporu")
        daily_report = fetch_daily_ops_report(churn_threshold=churn_threshold, delay_threshold=delay_threshold)
        rep_col1, rep_col2 = st.columns([3, 1])
        with rep_col1:
            st.info(daily_report.get("summary_text") or "Günlük özet üretilemedi.")
        with rep_col2:
            actions = daily_report.get("actions") or []
            st.markdown("**Önerilen Aksiyonlar**")
            for action in actions:
                st.markdown(f"- {action}")
            report_text = daily_report.get("summary_text") or ""
            st.download_button(
                "Raporu indir (TXT)",
                data=report_text.encode("utf-8"),
                file_name="gunluk_ops_ozet_raporu.txt",
                mime="text/plain",
                width='stretch',
            )

        st.markdown("#### Veri Tazeliği")
        refresh_col1, refresh_col2 = st.columns([3, 1])
        with refresh_col1:
            st.caption(f"Panel yenileme zamanı (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}")
        with refresh_col2:
            if st.button("Tazelik verisini yenile", width='stretch'):
                fetch_data_freshness.clear()
                st.rerun()

        freshness_df = fetch_data_freshness()
        if freshness_df.empty:
            st.warning("Veri tazeliği bilgisi alınamadı.")
        else:
            freshness_view = freshness_df.copy()
            freshness_view["status"] = freshness_view["status"].replace(
                {"taze": "Taze", "dikkat": "Dikkat", "eski": "Eski", "bilinmiyor": "Bilinmiyor"}
            )
            freshness_view["last_update_utc"] = freshness_view["last_update_utc"].apply(_fmt_utc)
            if "next_refresh_utc" in freshness_view.columns:
                freshness_view["next_refresh_utc"] = freshness_view["next_refresh_utc"].apply(_fmt_utc)
            freshness_view = _rename_for_ui(
                freshness_view,
                {
                    "source_name": "Kaynak",
                    "table_name": "Tablo",
                    "row_count": "Satır Sayısı",
                    "timestamp_col": "Zaman Damgası Kolonu",
                    "last_update_utc": "Son Güncelleme (UTC)",
                    "freshness_minutes": "Tazelik (Dakika)",
                    "status": "Durum",
                    "expected_refresh_minutes": "Planlı Yenileme Aralığı (Dakika)",
                    "next_refresh_utc": "Sonraki Planlı Yenileme (UTC)",
                    "delay_vs_plan_minutes": "Plana Göre Gecikme (Dakika)",
                },
            )
            if "Tazelik (Dakika)" in freshness_view.columns:
                freshness_view["Tazelik (Saat)"] = (
                    pd.to_numeric(freshness_view["Tazelik (Dakika)"], errors="coerce") / 60.0
                ).round(1)
            if "Plana Göre Gecikme (Dakika)" in freshness_view.columns:
                freshness_view["Plana Göre Gecikme (Saat)"] = (
                    pd.to_numeric(freshness_view["Plana Göre Gecikme (Dakika)"], errors="coerce") / 60.0
                ).round(1)
            display_cols = [
                c
                for c in [
                    "Kaynak",
                    "Tablo",
                    "Satır Sayısı",
                    "Zaman Damgası Kolonu",
                    "Son Güncelleme (UTC)",
                    "Tazelik (Dakika)",
                    "Tazelik (Saat)",
                    "Durum",
                    "Planlı Yenileme Aralığı (Dakika)",
                    "Sonraki Planlı Yenileme (UTC)",
                    "Plana Göre Gecikme (Dakika)",
                    "Plana Göre Gecikme (Saat)",
                ]
                if c in freshness_view.columns
            ]
            st.dataframe(
                freshness_view[display_cols],
                width='stretch',
                hide_index=True,
                column_config={
                    "Satır Sayısı": st.column_config.NumberColumn("Satır Sayısı", format="%.0f"),
                    "Tazelik (Dakika)": st.column_config.NumberColumn("Tazelik (Dakika)", format="%.0f"),
                    "Tazelik (Saat)": st.column_config.NumberColumn("Tazelik (Saat)", format="%.1f"),
                    "Planlı Yenileme Aralığı (Dakika)": st.column_config.NumberColumn(
                        "Planlı Yenileme Aralığı (Dakika)", format="%.0f"
                    ),
                    "Plana Göre Gecikme (Dakika)": st.column_config.NumberColumn("Plana Göre Gecikme (Dakika)", format="%.0f"),
                    "Plana Göre Gecikme (Saat)": st.column_config.NumberColumn("Plana Göre Gecikme (Saat)", format="%.1f"),
                },
            )
            if "Son Güncelleme (UTC)" in freshness_view.columns:
                valid_times = freshness_df["last_update_utc"].dropna()
                if not valid_times.empty:
                    last_pipeline_ts = pd.to_datetime(valid_times, utc=True, errors="coerce").max()
                    st.caption(
                        f"Son başarılı veri/pipeline güncelleme zamanı (UTC): {last_pipeline_ts.strftime('%Y-%m-%d %H:%M')}"
                    )

            status_counts = freshness_df["status"].value_counts(dropna=False).to_dict()
            fresh_n = int(status_counts.get("taze", 0))
            watch_n = int(status_counts.get("dikkat", 0))
            stale_n = int(status_counts.get("eski", 0))
            st.caption(f"Tazelik özeti: Taze={fresh_n} | Dikkat={watch_n} | Eski={stale_n}")
            st.info(
                "Durumlar planlı yenileme aralığına göre hesaplanır "
                "(skor tabloları ~günlük, embedding tablosu yapılandırmaya göre haftalık)."
            )
            if stale_n > 0:
                st.warning("Bazı tablolar planlı aralığın dışında kaldı. Canlı kullanım için ilgili pipeline/job yeniden çalıştırılmalı.")
                with st.expander("Yenileme komutları", expanded=False):
                    st.code(
                        "bash scripts/run_phase2_all.sh\n"
                        "python scripts/refresh_product_embeddings_incremental.py\n"
                        "python scripts/evaluate_rag_quality.py",
                        language="bash",
                    )

    mode = _render_section_buttons()

    if mode == "ozet":
        churn_dist = fetch_churn_distribution()
        delay_dist = fetch_delay_distribution(limit=1200 if fast_mode else 6000, table_name=delay_model_source)
        category_df = fetch_business_top_categories(limit=14 if fast_mode else 30)
        _render_summary_section(churn_dist=churn_dist, delay_dist=delay_dist, category_df=category_df)
    elif mode == "grafik":
        delay_routes = fetch_delay_routes(limit=12 if fast_mode else 25, table_name=delay_model_source)
        heatmap_df = fetch_delay_route_heatmap(limit=70 if fast_mode else 140, table_name=delay_model_source)
        churn_seg = fetch_churn_value_segments(limit=9 if fast_mode else 20)
        _render_graph_section(delay_routes=delay_routes, heatmap_df=heatmap_df, churn_seg=churn_seg)
    elif mode == "cografi":
        delay_routes = fetch_delay_routes(limit=12 if fast_mode else 25, table_name=delay_model_source)
        focus_delay = st.session_state.get("sentinel_focus") or {}
        focus_states = tuple(
            sorted(
                {
                    str(focus_delay.get("customer_state") or "").strip().upper(),
                    str(focus_delay.get("seller_state") or "").strip().upper(),
                }
                - {""}
            )
        )
        map_df = fetch_delay_state_map(table_name=delay_model_source, focus_states=focus_states)
        _render_geo_section(map_df=map_df, delay_routes=delay_routes, focus_delay=focus_delay)
    elif mode == "moda":
        thelook_fashion_df = fetch_thelook_fashion_categories(limit=20 if fast_mode else 40)
        thelook_top_products_df = fetch_thelook_top_products(limit=20 if fast_mode else 60)
        _render_fashion_section(fashion_df=thelook_fashion_df, top_products_df=thelook_top_products_df)
    else:
        _render_action_section(
            churn_threshold=churn_threshold,
            delay_threshold=delay_threshold,
            delay_model_source=delay_model_source,
            fast_mode=fast_mode,
        )


def _render_chatbot_panel() -> None:
    st.subheader("Yapay Zeka Asistanı")
    st.caption("Asistan yalnızca veri setindeki bağlamla yanıt verir; kapsam dışı sorularda güvenlik kuralı uygular.")

    profile_labels = {
        "Concierge (Ürün/Moda)": "concierge",
        "Operasyon (Risk/Sipariş)": "operations",
    }
    current_profile = str(st.session_state.get("chat_agent_profile") or "concierge")
    profile_index = 0
    for idx, profile in enumerate(profile_labels.values()):
        if profile == current_profile:
            profile_index = idx
            break
    selected_profile_label = st.radio(
        "Asistan sekmesi",
        options=list(profile_labels.keys()),
        index=profile_index,
        horizontal=True,
        help="Concierge ürün/moda odaklıdır. Operasyon sekmesi risk ve sipariş takibi odaklıdır.",
    )
    assistant_profile = profile_labels[selected_profile_label]
    st.session_state["chat_agent_profile"] = assistant_profile
    is_concierge = assistant_profile == "concierge"

    messages_key = f"chat_messages_{assistant_profile}"
    active_context_key = f"active_context_{assistant_profile}"
    queued_prompt_key = f"queued_prompt_{assistant_profile}"
    chart_key = f"chat_last_chart_{assistant_profile}"
    source_mode_key = f"chat_source_mode_{assistant_profile}"
    st.session_state[messages_key] = _trim_chat_history(
        st.session_state.get(messages_key) or _default_chat_messages(assistant_profile),
        max_messages=20,
    )
    active_messages = st.session_state[messages_key]

    top_row_col1, top_row_col2 = st.columns([2, 1])
    with top_row_col1:
        top_k = st.slider(
            "Bağlam derinliği (Top-K)",
            min_value=int(rag_guard.get("min_top_k", 3)),
            max_value=int(rag_guard.get("max_top_k", 10)),
            value=int(rag_guard.get("default_top_k", 5)),
            help="Yanıt üretirken kullanılacak en yakın bağlam sayısı.",
        )
    with top_row_col2:
        if st.button("Sohbet geçmişini temizle", width='stretch', key=f"clear_chat_{assistant_profile}"):
            st.session_state[messages_key] = _default_chat_messages(assistant_profile)
            st.session_state[active_context_key] = {"order_id": None, "user_id": None}
            st.session_state[queued_prompt_key] = None
            st.session_state[chart_key] = []
            st.rerun()
        st.toggle(
            "Konuyu koru",
            key="topic_lock",
            help="Açıkken asistan son konuşma bağlamını takip sorularında kullanır.",
        )

    if is_concierge:
        source_labels = {
            "Sadece TheLook": "thelook_only",
            "Tümü (TheLook dengeli)": "all",
            "Sadece Olist": "olist_only",
        }
    else:
        source_labels = {
            "Tümü (TheLook dengeli)": "all",
            "Sadece Olist": "olist_only",
            "Sadece TheLook": "thelook_only",
        }

    current_mode = str(st.session_state.get(source_mode_key) or ("thelook_only" if is_concierge else "all"))
    selected_index = 0
    for idx, mode in enumerate(source_labels.values()):
        if mode == current_mode:
            selected_index = idx
            break
    selected_source_label = st.radio(
        "Kaynak modu",
        options=list(source_labels.keys()),
        index=selected_index,
        horizontal=True,
        help="Asistanın yanıt üretirken hangi veri kaynağından bağlam toplayacağını belirler.",
        key=f"source_mode_selector_{assistant_profile}",
    )
    source_mode = source_labels[selected_source_label]
    st.session_state[source_mode_key] = source_mode
    if is_concierge:
        st.caption("Not: Concierge sekmesi ID istemeden ürün/moda sorgularına yanıt verir.")
    else:
        st.caption("Not: Operasyon sekmesi sipariş takibi, risk ve aksiyon sorularına odaklıdır.")

    short_answer_mode = st.toggle(
        "Kısa yanıt modu",
        key=f"chat_short_answer_mode_{assistant_profile}",
        help="Yanıtlar kısa özet + sınırlı öneri yapısında üretilir; detaylar teknik bölümde kalır.",
    )
    if short_answer_mode:
        st.caption("Kısa yanıt modu aktif: asistan kısa özet ve en fazla birkaç öneri üretir.")
    show_chat_technical = st.toggle(
        "Teknik detayları göster",
        key=f"chat_show_technical_{assistant_profile}",
        help="Kapalıyken telemetri, kaynak tablo detayı ve teknik bloklar render edilmez; sohbet daha hızlı kalır.",
    )
    show_chat_context_chart = st.toggle(
        "Yanıtta bağlam grafiğini göster",
        key=f"chat_show_context_chart_{assistant_profile}",
        help="Kapalıyken eşleşen ürün grafiği render edilmez; sohbet yanıtı daha hızlı gelir.",
    )

    st.markdown("##### Hazır Soru Önerileri")
    if is_concierge:
        concierge_prompts: list[tuple[str, str, str]] = [
            ("En çok satan ürünler", "Bana en çok satan ürünleri göster.", "top_seller"),
            ("Moda öneri (TheLook)", "Yazlık şort için fiyat/performans ürün öner.", "fashion"),
            ("Kombin önerisi", "Kadın için günlük kombin önerisi çıkar.", "outfit"),
            ("Sneaker önerisi", "Kadın için fiyat/performans sneaker öner.", "sneaker"),
            ("İade riski düşük", "İade oranı düşük 3 ürün öner.", "low_return"),
            ("Bütçe dostu ürünler", "50-100 fiyat aralığında 3 ürün öner.", "budget"),
        ]
        if source_mode == "olist_only":
            concierge_prompts.append(
                ("Kategori liderleri (Olist)", "Olist verisinde en güçlü 3 kategoriyi göster.", "olist_categories")
            )
    else:
        concierge_prompts = [
            ("Sipariş takibi", "Siparişim nerede? order_id: 4d7dc7fe5a388ead18c9355d74c49998", "ops_tracking"),
            ("Gecikme risk özeti", "Bu hafta gecikme riski en yüksek rota gruplarını özetle.", "ops_delay"),
            ("Churn önceliklendirme", "En kritik müşteri kaybı segmentleri için aksiyon özeti çıkar.", "ops_churn"),
            ("Taşıyıcı aksiyon planı", "Kritik gecikme siparişleri için 24 saatlik aksiyon planı çıkar.", "ops_action"),
            ("Bölgesel risk", "Müşteri bölgesi bazında ortalama gecikme riskini özetle.", "ops_geo"),
            ("Model kalite yorumu", "Son model kalite göstergelerini risk yönetimi açısından yorumla.", "ops_quality"),
        ]

    for row_start in range(0, len(concierge_prompts), 3):
        row_items = concierge_prompts[row_start : row_start + 3]
        row_cols = st.columns(3)
        for col, (label, prompt_text, key_suffix) in zip(row_cols, row_items):
            btn_key = f"quick_{assistant_profile}_{source_mode}_{key_suffix}"
            if col.button(label, width='stretch', key=btn_key):
                st.session_state[queued_prompt_key] = prompt_text
                st.rerun()

    render_messages = _chat_render_window(active_messages, max_messages=10)
    if len(active_messages) > len(render_messages):
        st.caption(f"Sohbet performansı için önceki {len(active_messages) - len(render_messages)} mesaj gizlendi.")

    latest_assistant_idx: int | None = None
    latest_assistant_msg: dict[str, Any] | None = None
    for idx in range(len(active_messages) - 1, -1, -1):
        msg = active_messages[idx]
        if str(msg.get("role") or "assistant") == "assistant":
            latest_assistant_idx = idx
            latest_assistant_msg = msg
            break

    for msg in render_messages:
        role = str(msg.get("role") or "assistant")
        with st.chat_message(role, avatar=_chat_avatar_for_role(role)):
            st.markdown(msg["content"])
            meta = msg.get("meta") or {}
            if role == "assistant" and meta:
                m1, m2, m3, m4 = st.columns(4)
                m1.caption(f"Mod: {meta.get('mode', '-')}")
                m2.caption(f"Model: {meta.get('model', '-')}")
                m3.caption(f"Güven: {float(meta.get('confidence', 0.0)):.2f}")
                m4.caption(f"Kaynak modu: {_humanize_source_mode(meta.get('source_mode'))}")
                is_latest_assistant = msg is latest_assistant_msg
                if show_chat_technical and is_latest_assistant:
                    _render_chat_technical_details(meta)
                    contexts = meta.get("contexts") or []
                    if contexts:
                        with st.expander("Kullanılan bağlam kayıtları"):
                            ctx_df = pd.DataFrame(contexts[:8])
                            _render_context_drilldown(ctx_df=ctx_df, key_suffix=f"{assistant_profile}_hist_latest")

    follow_ups: list[str] = []
    if latest_assistant_msg:
        latest_content = str(latest_assistant_msg.get("content") or "")
        latest_meta = latest_assistant_msg.get("meta") or {}
        meta_follow_ups = latest_meta.get("follow_ups") or []
        if isinstance(meta_follow_ups, list):
            follow_ups = [str(x).strip() for x in meta_follow_ups if str(x).strip()][:3]
        if not follow_ups:
            follow_ups = _suggest_follow_ups(
                mode=str(latest_meta.get("mode") or ""),
                content=latest_content,
                assistant_profile=assistant_profile,
                contexts=latest_meta.get("contexts") or [],
                source_mode=str(latest_meta.get("source_mode") or source_mode),
            )
    if follow_ups:
        st.caption("Takip soru önerileri")
        fcols = st.columns(3)
        followup_key_seed = latest_assistant_idx if latest_assistant_idx is not None else len(active_messages)
        for fidx, question in enumerate(follow_ups[:3], start=1):
            btn_key = f"followup_{assistant_profile}_{followup_key_seed}_{fidx}"
            if fcols[fidx - 1].button(question, key=btn_key, width='stretch'):
                st.session_state[queued_prompt_key] = question
                st.rerun()

    if is_concierge:
        input_placeholder = "Sorunuzu yazın. Örnek: 'Bana en çok satan kadın sneaker öner.'"
    else:
        input_placeholder = "Sorunuzu yazın. Örnek: 'Siparişim nerede? order_id: ...'"

    typed_prompt = st.chat_input(
        input_placeholder,
        key=f"chat_input_{assistant_profile}",
    )
    queued_prompt = st.session_state.get(queued_prompt_key)
    prompt = typed_prompt or queued_prompt
    st.session_state[queued_prompt_key] = None
    if not prompt:
        return

    prompt_for_model = prompt
    if short_answer_mode:
        prompt_for_model = (
            f"{prompt}\n\n"
            "Yanıt stili:\n"
            "- Önce tek cümle kısa özet ver.\n"
            "- En fazla 3 öneri yaz.\n"
            "- Gereksiz tekrar ve uzun açıklamalardan kaçın.\n"
            "- Veriye dayalı gerekçeyi kısa tut."
        )

    active_messages.append({"role": "user", "content": prompt})
    st.session_state[messages_key] = active_messages
    with st.chat_message("user", avatar=_chat_avatar_for_role("user")):
        st.markdown(prompt)
    chatbot = get_chatbot_service()

    with st.chat_message("assistant", avatar=_chat_avatar_for_role("assistant")):
        with st.spinner("Yanıt hazırlanıyor..."):
            result = chatbot.chat(
                user_message=prompt_for_model,
                top_k=top_k,
                chat_history=active_messages,
                active_context=st.session_state.get(active_context_key) or {},
                topic_lock=bool(st.session_state.get("topic_lock")),
                source_mode=source_mode,
                assistant_profile=assistant_profile,
            )

        answer = result.get("answer") or "Bu bilgiye sahip değilim."
        contexts = result.get("contexts") or []
        if show_chat_context_chart:
            chart_df = _build_chat_context_chart_df(contexts=contexts, limit=8)
        else:
            chart_df = pd.DataFrame()

        if not chart_df.empty:
            answer_col, chart_col = st.columns([2, 1])
            with answer_col:
                st.markdown(answer)
            with chart_col:
                st.caption("Eşleşen ürünler (yatay)")
                _render_chat_context_chart(chart_df)
            st.session_state[chart_key] = chart_df.to_dict(orient="records")
        else:
            st.markdown(answer)
            st.session_state[chart_key] = []

        x1, x2, x3, x4 = st.columns(4)
        x1.caption(f"Mod: {result.get('mode', '-')}")
        x2.caption(f"Model: {result.get('model', '-')}")
        x3.caption(f"Güven: {float(result.get('confidence', 0.0)):.2f}")
        x4.caption(f"Kaynak modu: {_humanize_source_mode(result.get('source_mode'))}")
        if show_chat_technical:
            _render_chat_technical_details(
                {
                    "query_enrichment": result.get("query_enrichment"),
                    "request_telemetry": result.get("request_telemetry"),
                    "guardrails": result.get("guardrails"),
                    "source_mode_reason": result.get("source_mode_reason"),
                }
            )

            if contexts:
                with st.expander("Kullanılan bağlam kayıtları"):
                    ctx_df = pd.DataFrame(contexts[:8])
                    _render_context_drilldown(ctx_df=ctx_df, key_suffix=f"{assistant_profile}_latest")

        for warning in result.get("security_warnings") or []:
            st.warning(f"Güvenlik: {warning}")

        follow_ups = _suggest_follow_ups(
            mode=str(result.get("mode") or ""),
            content=answer,
            assistant_profile=assistant_profile,
            contexts=contexts,
            source_mode=str(result.get("source_mode") or source_mode),
        )

    active_messages.append(
        {
            "role": "assistant",
            "content": answer,
            "meta": {
                "mode": result.get("mode"),
                "model": result.get("model"),
                "confidence": result.get("confidence"),
                "contexts": contexts,
                "request_telemetry": result.get("request_telemetry"),
                "source_mode": result.get("source_mode") or st.session_state.get(source_mode_key) or "all",
                "query_enrichment": result.get("query_enrichment"),
                "guardrails": result.get("guardrails"),
                "source_mode_reason": result.get("source_mode_reason"),
                "assistant_profile": result.get("assistant_profile") or assistant_profile,
                "follow_ups": follow_ups,
            },
        }
    )
    st.session_state[messages_key] = _trim_chat_history(active_messages, max_messages=20)
    active_ctx = result.get("active_context")
    if isinstance(active_ctx, dict):
        st.session_state[active_context_key] = {
            "order_id": active_ctx.get("order_id"),
            "user_id": active_ctx.get("user_id"),
        }


def _render_quality_panel() -> None:
    st.subheader("Model Kalite İzleme")
    quality_metrics = fetch_churn_quality_metrics()
    qm1, qm2, qm3, qm4, qm5, qm6 = st.columns(6)
    qm1.metric("ROC-AUC", f"{quality_metrics.get('roc_auc', 0.0):.4f}")
    qm2.metric("PR-AUC", f"{quality_metrics.get('pr_auc', 0.0):.4f}")
    qm3.metric("Log Loss", f"{quality_metrics.get('log_loss', 0.0):.4f}")
    qm4.metric("Maks F1", f"{quality_metrics.get('max_f1', 0.0):.4f}")
    qm5.metric("Brier Skoru", f"{quality_metrics.get('brier_score', 0.0):.4f}")
    qm6.metric("ECE", f"{quality_metrics.get('ece', 0.0):.4f}")

    quality_views = ["Model Performans", "Kalibrasyon & Drift", "RAG Kalite"]
    sub_view = st.radio(
        "Kalite alt görünümü",
        options=quality_views,
        horizontal=True,
        label_visibility="collapsed",
        key="quality_sub_view",
    )

    def _metric_with_delta(df: pd.DataFrame, metric_col: str) -> tuple[float, str]:
        if df.empty or metric_col not in df.columns:
            return 0.0, "n/a"
        latest = float(df.iloc[-1][metric_col])
        if len(df) < 2:
            return latest, "n/a"
        previous = float(df.iloc[-2][metric_col])
        return latest, _trend_delta(latest, previous)

    if sub_view == "Model Performans":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Gecikme Model Karşılaştırma")
            model_df = fetch_delay_model_comparison()
            model_view = _rename_for_ui(
                model_df,
                {
                    "model_name": "Model Adı",
                    "mae": "Ortalama Mutlak Hata (MAE)",
                    "rmse": "Kök Ortalama Kare Hata (RMSE)",
                    "r2_score": "Açıklanan Varyans (R²)",
                },
            )
            st.dataframe(model_view, width='stretch', hide_index=True)
            if not model_df.empty:
                model_plot = model_df.copy()
                model_plot["model_display_name"] = (
                    model_plot["model_name"]
                    .astype(str)
                    .replace(
                        {
                            "delay_prediction_bt_model": "Gecikme Modeli (Boosted Tree Regressor)",
                            "delay_prediction_model": "Gecikme Modeli (Linear Regression)",
                        }
                    )
                )
                fig = px.bar(
                    model_plot,
                    x="model_display_name",
                    y="rmse",
                    color="model_display_name",
                    text="rmse",
                    color_discrete_sequence=["#06b6d4", "#f97316"],
                    labels={
                        "model_display_name": "Model Adı",
                        "rmse": "Kök Ortalama Kare Hata (RMSE)",
                    },
                )
                fig.update_traces(hovertemplate="Model: %{x}<br>RMSE: %{y:.4f}<extra></extra>")
                fig.update_layout(height=300, margin=dict(l=8, r=8, t=8, b=8), showlegend=False)
                st.plotly_chart(fig, width='stretch')
                _render_chart_note(
                    summary="Aynı veri üzerinde model hatalarını (özellikle RMSE) karşılaştırır.",
                    meaning="RMSE ne kadar düşükse model gecikme tahmininde o kadar tutarlıdır.",
                )
                _render_export_buttons(
                    data_df=model_plot[["model_display_name", "mae", "rmse", "r2_score"]],
                    fig=fig,
                    filename_prefix="gecikme_model_karsilastirma",
                    key_prefix="qa_model_rmse",
                )

        with c2:
            st.markdown("#### Doğruluk@K (Precision@K)")
            p_df = fetch_precision_at_k()
            p_view = _rename_for_ui(
                p_df,
                {
                    "k_percent": "K Yüzdesi",
                    "selected_rows": "Seçilen Satır",
                    "precision_at_k": "Precision@K",
                    "evaluated_at": "Değerlendirme Zamanı",
                },
            )
            st.dataframe(p_view, width='stretch', hide_index=True)
            if not p_df.empty:
                fig = px.line(
                    p_df,
                    x="k_percent",
                    y="precision_at_k",
                    markers=True,
                    color_discrete_sequence=["#22c55e"],
                    labels={
                        "k_percent": "K Yüzdesi",
                        "precision_at_k": "Precision@K",
                    },
                )
                fig.update_traces(hovertemplate="K%%: %{x}<br>Precision@K: %{y:.4f}<extra></extra>")
                fig.update_layout(height=300, margin=dict(l=8, r=8, t=8, b=8))
                st.plotly_chart(fig, width='stretch')
                _render_chart_note(
                    summary="En riskli ilk %K müşteri diliminde modelin isabet gücünü gösterir.",
                    meaning="Düşük K seviyesinde yüksek değer görmek kampanya hedeflemede yüksek verim anlamına gelir.",
                )
                _render_export_buttons(
                    data_df=p_df[["k_percent", "selected_rows", "precision_at_k"]],
                    fig=fig,
                    filename_prefix="precision_at_k_trend",
                    key_prefix="qa_precision",
                )

                precision_runs = _trend_snapshot(
                    p_df,
                    time_col="evaluated_at",
                    metric_col="precision_at_k",
                    last_n=8,
                    agg="mean",
                )
                prec_val, prec_delta = _metric_with_delta(precision_runs, "precision_at_k")
                st.metric("Precision@K (run avg)", f"{prec_val:.4f}", prec_delta)

    elif sub_view == "Kalibrasyon & Drift":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Müşteri Kaybı Kalibrasyonu")
            churn_calibration = fetch_churn_calibration()
            churn_calibration_view = _rename_for_ui(
                churn_calibration,
                {
                    "bucket_id": "Kova Kimliği",
                    "sample_size": "Örneklem Boyutu",
                    "avg_predicted_prob": "Tahmin Olasılık Ortalaması",
                    "actual_positive_rate": "Gerçek Pozitif Oranı",
                    "calibration_gap": "Kalibrasyon Farkı",
                    "evaluated_at": "Değerlendirme Zamanı",
                },
            )
            st.dataframe(churn_calibration_view, width='stretch', hide_index=True)

            calibration_runs = pd.DataFrame()
            if not churn_calibration.empty and "calibration_gap" in churn_calibration.columns:
                cal_work = churn_calibration.copy()
                cal_work["abs_calibration_gap"] = pd.to_numeric(cal_work["calibration_gap"], errors="coerce").abs()
                calibration_runs = _trend_snapshot(
                    cal_work,
                    time_col="evaluated_at",
                    metric_col="abs_calibration_gap",
                    last_n=8,
                    agg="mean",
                )
            gap_val, gap_delta = _metric_with_delta(calibration_runs, "abs_calibration_gap")
            st.metric("Ortalama |Calibration Gap|", f"{gap_val:.4f}", gap_delta, delta_color="inverse")

        with c2:
            st.markdown("#### Simülasyon Drift")
            sim_df = fetch_simulation_validation()
            sim_compact = sim_df.copy()
            if not sim_compact.empty:
                sim_compact = sim_compact.head(8).copy()
                if "status" in sim_df.columns:
                    alerts = sim_df[sim_df["status"].astype(str).str.upper() == "ALERT"]
                    if not alerts.empty:
                        latest_alert = alerts.head(1).copy()
                        if "validation_ts" in sim_compact.columns and "validation_ts" in latest_alert.columns:
                            known_ts = set(sim_compact["validation_ts"].astype(str).tolist())
                            alert_ts = str(latest_alert.iloc[0]["validation_ts"])
                            if alert_ts not in known_ts:
                                sim_compact = pd.concat([sim_compact, latest_alert], ignore_index=True)
                        else:
                            sim_compact = pd.concat([sim_compact, latest_alert], ignore_index=True)
            sim_view = _rename_for_ui(
                sim_compact,
                {
                    "validation_ts": "Doğrulama Zamanı",
                    "psi": "PSI",
                    "ks_stat": "KS İstatistiği",
                    "psi_threshold": "PSI Eşiği",
                    "ks_threshold": "KS Eşiği",
                    "status": "Durum",
                    "real_sample_size": "Gerçek Örneklem Boyutu",
                    "sim_sample_size": "Simülasyon Örneklem Boyutu",
                },
            )
            st.dataframe(sim_view, width='stretch', hide_index=True)
            if not sim_df.empty:
                latest = sim_df.iloc[0]
                _render_chart_note(
                    summary=(
                        f"Son doğrulama: durum={latest.get('status', 'Bilinmiyor')}, "
                        f"PSI={float(latest.get('psi', 0.0)):.4f}, KS={float(latest.get('ks_stat', 0.0)):.4f}"
                    ),
                    meaning="PSI/KS eşikleri aşıldığında simülasyon ve model kalibrasyonunu yeniden çalıştırmalısın.",
                )
                psi_runs = _trend_snapshot(
                    sim_df,
                    time_col="validation_ts",
                    metric_col="psi",
                    last_n=8,
                    agg="mean",
                )
                psi_val, psi_delta = _metric_with_delta(psi_runs, "psi")
                st.metric("PSI", f"{psi_val:.4f}", psi_delta, delta_color="inverse")

    else:
        st.markdown("#### RAG Değerlendirme Özeti")
        rag_eval = fetch_rag_eval_summary()
        rag_eval_view = _rename_for_ui(
            rag_eval,
            {
                "evaluated_at": "Değerlendirme Zamanı",
                "questions_evaluated": "Değerlendirilen Soru Sayısı",
                "source_hit_rate": "Kaynak İsabet Oranı",
                "groundedness_rate": "Bağlama Uygunluk Oranı",
                "hallucination_rate": "Halüsinasyon Oranı",
                "avg_context_overlap": "Ortalama Bağlam Örtüşmesi",
            },
        )
        st.dataframe(rag_eval_view, width='stretch', hide_index=True)
        if not rag_eval.empty and "evaluated_at" in rag_eval.columns:
            rag_sorted = rag_eval.sort_values("evaluated_at")
            line_fig = go.Figure()
            if "groundedness_rate" in rag_sorted.columns:
                line_fig.add_trace(
                    go.Scatter(
                        x=rag_sorted["evaluated_at"],
                        y=rag_sorted["groundedness_rate"],
                        mode="lines+markers",
                        name="Bağlama Uygunluk",
                        line=dict(color="#22c55e"),
                    )
                )
            if "hallucination_rate" in rag_sorted.columns:
                line_fig.add_trace(
                    go.Scatter(
                        x=rag_sorted["evaluated_at"],
                        y=rag_sorted["hallucination_rate"],
                        mode="lines+markers",
                        name="Halüsinasyon",
                        line=dict(color="#ef4444"),
                    )
                )
            line_fig.update_layout(
                height=320,
                margin=dict(l=8, r=8, t=8, b=8),
                xaxis_title="Değerlendirme Zamanı",
                yaxis_title="Oran",
            )
            st.plotly_chart(line_fig, width='stretch')
            _render_chart_note(
                summary="Bağlama uygunluk artışı ve halüsinasyon düşüşü RAG kalitesindeki iyileşmeyi gösterir.",
                meaning="Hedef: kaynak isabeti yüksek kalırken halüsinasyon oranını istikrarlı şekilde düşürmek.",
            )
            export_cols = ["evaluated_at"]
            if "groundedness_rate" in rag_sorted.columns:
                export_cols.append("groundedness_rate")
            if "hallucination_rate" in rag_sorted.columns:
                export_cols.append("hallucination_rate")
            _render_export_buttons(
                data_df=rag_sorted[export_cols],
                fig=line_fig,
                filename_prefix="rag_kalite_trendi",
                key_prefix="qa_rag_line",
            )

            grounded_runs = _trend_snapshot(
                rag_eval,
                time_col="evaluated_at",
                metric_col="groundedness_rate",
                last_n=8,
                agg="mean",
            )
            hallucination_runs = _trend_snapshot(
                rag_eval,
                time_col="evaluated_at",
                metric_col="hallucination_rate",
                last_n=8,
                agg="mean",
            )
            m1, m2 = st.columns(2)
            grd_val, grd_delta = _metric_with_delta(grounded_runs, "groundedness_rate")
            hal_val, hal_delta = _metric_with_delta(hallucination_runs, "hallucination_rate")
            m1.metric("Groundedness", f"{grd_val:.4f}", grd_delta)
            m2.metric("Halüsinasyon Oranı", f"{hal_val:.4f}", hal_delta, delta_color="inverse")

    with st.expander("Son veri sorgu uyarıları", expanded=False):
        if st.button("Sorgu uyarılarını yükle", key="load_query_errors_quality", width='stretch'):
            st.session_state["show_query_errors_quality"] = True
        if bool(st.session_state.get("show_query_errors_quality")):
            query_errors = fetch_recent_query_errors()
            if query_errors:
                for err in query_errors:
                    st.warning(
                        f"[{_fmt_utc(err.get('observed_at'))}] {err.get('query_name')}: {err.get('error')}"
                    )
            else:
                st.success("Son dönemde sorgu hatası kaydı yok.")


def main() -> None:
    _ensure_state()

    active_main_view = st.radio(
        "Ana görünüm",
        options=["Operasyon Merkezi", "Model Kalite İzleme"],
        index=0 if st.session_state.get("main_view", "ops") == "ops" else 1,
        horizontal=True,
        label_visibility="collapsed",
        key="main_view_selector",
    )
    st.session_state["main_view"] = "ops" if active_main_view == "Operasyon Merkezi" else "quality"

    if st.session_state["main_view"] == "ops":
        st.caption("Canlı operasyon görünümü: risk metrikleri, etkileşimli analizler ve aksiyon merkezi")
        show_assistant_panel = st.toggle(
            "Asistan panelini göster",
            key="ops_show_assistant_panel",
            help="Kapattığında yalnızca dashboard render edilir ve geçişler daha hızlı olur.",
        )
        if show_assistant_panel:
            dashboard_col, assistant_col = st.columns([1.55, 1], gap="large")
            with dashboard_col:
                _render_operations_panel()
            with assistant_col:
                _render_chatbot_panel()
        else:
            _render_operations_panel()
    else:
        st.caption("Model performans ve güvenilirlik görünümü: kıyas, kalibrasyon, drift ve RAG kalite")
        _render_quality_panel()


if __name__ == "__main__":
    main()
