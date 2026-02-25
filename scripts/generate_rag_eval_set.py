#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "tests" / "data" / "rag_eval_set.jsonl"


INTENT_TEMPLATES = [
    "Kargo gecikmesini azaltmak için {focus} açısından en uygun kategorileri öner.",
    "{focus} odaklı kampanya için ilk 3 kategori önerisi yap.",
    "Teslimat hızını korurken {focus} hedefi için hangi kategorilere öncelik verilmeli?",
    "Operasyon riski düşük ve {focus} güçlü ürün gruplarını sırala.",
    "{focus} ve kargo maliyeti dengesinde en mantıklı ürün tipleri hangileri?",
]

FOCUS_AREAS = [
    "fiyat/performans",
    "düşük kargo maliyeti",
    "yüksek satış hacmi",
    "hafif ürün stratejisi",
    "yüksek ciro potansiyeli",
    "hızlı teslimat",
]

CONSTRAINTS = [
    "yalnızca güçlü kaynaklara dayan",
    "düşük satışlı kategorileri ele",
    "tekrarlı kategori vermeden yanıtla",
    "kısa ve maddeli yanıt ver",
    "önce risk gerekçesini yaz",
]

EXPECT_TERMS = [
    ["kaynak", "doc_id"],
    ["fiyat", "kargo"],
    ["kategori", "öneri"],
    ["satış", "performans"],
    ["teslimat", "risk"],
]


def build_eval_rows(n: int = 60) -> list[dict]:
    rows: list[dict] = []
    for idx in range(n):
        template = INTENT_TEMPLATES[idx % len(INTENT_TEMPLATES)]
        focus = FOCUS_AREAS[idx % len(FOCUS_AREAS)]
        constraint = CONSTRAINTS[(idx // len(INTENT_TEMPLATES)) % len(CONSTRAINTS)]
        question = f"{template.format(focus=focus)} Ayrıca {constraint}."
        exp = EXPECT_TERMS[idx % len(EXPECT_TERMS)]
        rows.append(
            {
                "id": f"rag_eval_{idx + 1:03d}",
                "question": question,
                "expect_terms": exp,
                "must_include_source": True,
            }
        )
    return rows


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = build_eval_rows(60)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} eval questions -> {OUT_PATH}")


if __name__ == "__main__":
    main()
