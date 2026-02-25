# E-Commerce AI Hub - Streamlit Operations Runbook

Bu doküman, Streamlit uygulamasını demo ve canlı kullanımda hızlı, tutarlı ve güvenilir çalıştırmak için pratik işletim rehberidir.

## 1) Amaç ve kapsam

- Kapsam:
  - `/Users/gizemtotkanli/projects/ai-hub-cloud/src/frontend/app.py`
  - `/Users/gizemtotkanli/projects/ai-hub-cloud/src/backend/ops_chatbot.py`
  - `/Users/gizemtotkanli/projects/ai-hub-cloud/config/gcp_config.yaml`
  - BigQuery pipeline scriptleri (`/Users/gizemtotkanli/projects/ai-hub-cloud/scripts/*`)
- Hedef:
  - Dashboard sekme geçişlerinde beklemeyi azaltmak
  - Concierge/Operations asistan yanıt gecikmesini düşürmek
  - Sentinel aksiyon üretimini stabil ve açıklanabilir tutmak

## 2) Hız için mevcut mimari kararları

- Frontend tarafı:
  - `ops_fast_mode` varsayılan `true`: ağır paneller optimize edilir.
  - `ops_show_assistant_panel` varsayılan `false`: ilk render yükü azalır.
  - Bölüm bazlı render (`özet/grafik/coğrafi/moda/aksiyon`): sadece aktif sekmenin verisi çekilir.
  - `@st.cache_data` ile farklı TTL seviyelerinde cache.
- Chatbot tarafı:
  - `catalog_fast_path`: top-seller / budget / low-return niyetlerinde hızlı fallback yoluna gidebilir.
  - Query enrichment cache + catalog cache ile tekrar sorgularda hızlanma.
  - LLM çeviri için timeout/retry/rate-limit kontrolü.
- Sentinel tarafı:
  - Tek satır seçime zorlayarak gereksiz çoğul hesaplamayı önler.
  - Seçilen siparişi harita odağına taşıyarak analizi lokalize eder.

## 3) Demo/canlı öncesi hazırlık (zorunlu)

Repo kökünde:

```bash
cd /Users/gizemtotkanli/projects/ai-hub-cloud
source venv/bin/activate
python scripts/security_preflight_check.py
/Users/gizemtotkanli/projects/ai-hub-cloud/venv/bin/pytest -q tests/unit
```

Veri tazeliği ve model çıktıları güncel değilse:

```bash
bash scripts/run_phase2_all.sh
python scripts/refresh_product_embeddings_incremental.py
python scripts/evaluate_rag_quality.py
```

Sonrasında uygulama:

```bash
streamlit run src/frontend/app.py
```

## 4) UI kullanım kuralı (performans odaklı)

- İlk açılışta:
  - `Hızlı etkileşim modu` açık kalsın.
  - Asistan paneli yalnız gerekli olduğunda açılsın.
- Sekme geçişlerinde:
  - Gerekmediği sürece sürekli sekme zıplaması yapma; her sekmede metriklerin yüklenmesini bekle.
  - Aynı sekmede filtre oynuyorsan tek bir parametreyi değiştir, peş peşe çoklu değişiklikten kaçın.
- Sentinel:
  - Aynı anda yalnız tek satır seç.
  - “Seçili siparişi haritada aç” sonrası coğrafi sekmeye geçişi bekle, ardından yeni seçim yap.

## 5) Chatbot tuning matrisi

Ana ayarlar (`/Users/gizemtotkanli/projects/ai-hub-cloud/config/gcp_config.yaml`):

- `guardrails.chat.timeout_seconds: 12`
- `guardrails.chat.translation_timeout_seconds: 8`
- `guardrails.chat.retry_attempts: 2`
- `guardrails.chat.max_requests_per_minute: 72`
- `guardrails.chat.translation_skip_for_simple_intent: true`
- `guardrails.chat.enable_fast_catalog_shortcuts: true`
- `guardrails.chat.query_enrichment_cache_ttl_seconds: 1800`
- `guardrails.chat.catalog_cache_ttl_seconds: 600`

Ne işe yarar:

- Timeout düşürme: uzun bekleyen çağrıları hızlı sonlandırır.
- Retry azaltma: toplam bekleme zincirini kısa tutar.
- Fast catalog path: özellikle Concierge’de “en çok satan / bütçe / düşük iade” sorularını hızlandırır.
- Translation skip: kısa ve deterministik niyetlerde gereksiz çeviri çağrısını engeller.

## 6) Sentinel tuning matrisi

Ana ayarlar (`/Users/gizemtotkanli/projects/ai-hub-cloud/config/gcp_config.yaml`):

- `guardrails.sentinel.timeout_seconds: 12`
- `guardrails.sentinel.retry_attempts: 2`
- `guardrails.sentinel.max_requests_per_minute: 72`

Operasyon notu:

- Churn tarafında eşik çok yüksekse (`0.65+`) boş sonuç gelebilir.
- Bu durumda UI’daki “Eşiği 0.60 için dene” akışı, hızlıca görünümü genişletmek için kullanılmalı.

## 7) “Yavaşlık” triage akışı

### A) Tüm dashboard yavaşsa

1. UI’de veri tazeliği panelini kontrol et:
   - Eski tablo sayısı arttıysa pipeline çalıştır.
2. `Hızlı etkileşim modu` açık mı kontrol et.
3. Aynı anda çok fazla grafik/sekme açılıyorsa tek sekmeye düş.
4. Gerekirse Streamlit restart:

```bash
pkill -f "streamlit run src/frontend/app.py" || true
streamlit run src/frontend/app.py
```

### B) Sadece chatbot yavaşsa

1. Önce Concierge + `Sadece TheLook` ile kısa niyet sorusu test et.
2. Telemetride retry/timeout artıyorsa:
   - kaynak modu `Tümü` yerine domain'e uygun mod seç.
   - Top-K’yi orta seviyede tut (çok yüksek Top-K gereksiz maliyet üretir).
3. Gerekirse embedding refresh çalıştır.

### C) Sadece Sentinel yavaşsa

1. Tek kayıt seçildiğini doğrula.
2. Önce delay aksiyonunu dene (daha belirgin sayısal bağlam).
3. Harita odağı açık kaldıysa temizleyip tekrar üret.

## 8) Kalite kırmızı bayrakları (yayın öncesi)

- RAG değerlendirmede:
  - Hallucination oranı artıyor, grounding düşüyorsa yayın öncesi eval tekrarı yap.
- Drift:
  - PSI/KS eşik üstü durumlar varsa canlı anlatımda “alert” ve aksiyon planını açıkla.
- Kalibrasyon:
  - ECE/Brier yüksekse “ranking güçlü, calibration iyileştirme backlog’da” şeklinde net söyle.

## 9) Yayın/demoya çıkmadan checklist

- [ ] `security_preflight_check` temiz
- [ ] Unit test geçiyor
- [ ] Veri tazeliği panelinde kritik tablo “Eski” değil
- [ ] RAG eval son koşu güncel
- [ ] Sentinel churn + delay iki tarafta da en az bir aksiyon örneği hazır
- [ ] Concierge’de kombin + düşük iade + bütçe soruları önceden denenmiş
- [ ] Model kalite sekmesinde metrik ekran görüntüleri hazır

## 10) Hız için önerilen standart demo senaryosu

1. Uygulama açılışı (`ops_fast_mode=true`, asistan paneli başlangıçta kapalı)
2. Özet Kartlar -> Operasyon Grafikleri -> Coğrafi görünüm (tek sıra)
3. Aksiyon Merkezi:
   - Delay kaydı seç -> Sentinel aksiyon üret
   - Haritada aç -> odağı göster
4. Concierge:
   - “en çok satan”, “bütçe dostu”, “iade riski düşük”, “kombin önerisi”
5. Model kalite:
   - Delay karşılaştırma + Precision@K + Drift + RAG eval özeti

## 11) Notlar

- `.pytest_cache` yazma uyarıları ortam/sandbox kaynaklı olabilir; test sonucu geçtiyse fonksiyonel engel değildir.
- Büyük veri yenilemeleri sırasında dashboard gecikmesi doğal artar; demo öncesi pipeline tamamlanmış olmalıdır.
