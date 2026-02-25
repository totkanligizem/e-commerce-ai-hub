#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from statistics import mean
import sys

from google.cloud import bigquery
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EVAL_PATH = ROOT / "tests" / "data" / "rag_eval_set.jsonl"
TOKEN_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+")

from scripts.generate_rag_eval_set import build_eval_rows
from src.backend.settings import load_config, resolve_dataset_id, resolve_project_id
from src.backend.vector_search import VertexRAGService


def _tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def _ensure_eval_set() -> list[dict]:
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not EVAL_PATH.exists():
        with EVAL_PATH.open("w", encoding="utf-8") as f:
            for row in build_eval_rows(60):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows: list[dict] = []
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _contains_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def main() -> None:
    config = load_config()
    dataset_id = resolve_dataset_id(config)
    project_id = resolve_project_id(config)
    bq_location = ((config.get("bigquery") or {}).get("location") or "EU")
    eval_cfg = (config.get("guardrails") or {}).get("evaluation") or {}
    max_questions = int(
        os.getenv("RAG_EVAL_MAX_QUESTIONS")
        or eval_cfg.get("max_questions_per_run", 20)
    )
    grounded_threshold = float(eval_cfg.get("min_context_overlap_for_grounded", 0.22))
    hallucination_threshold = float(eval_cfg.get("min_context_overlap_for_hallucination", 0.12))

    eval_rows = _ensure_eval_set()[:max_questions]
    rag = VertexRAGService()
    bq = bigquery.Client(project=project_id)

    records: list[dict] = []
    source_hit_flags: list[float] = []
    grounded_flags: list[float] = []
    hallucination_flags: list[float] = []
    overlap_values: list[float] = []

    for row in eval_rows:
        question = str(row.get("question", "")).strip()
        if not question:
            continue

        result = rag.answer(question=question, top_k=rag.default_top_k)
        answer = result.get("answer", "")
        contexts = result.get("contexts", []) or []

        doc_ids = [str(c.get("doc_id", "")) for c in contexts if c.get("doc_id")]
        answer_has_source = "kaynak" in answer.lower() and any(doc_id in answer for doc_id in doc_ids)
        expect_terms = row.get("expect_terms", []) or []
        expect_hit = _contains_any(answer, expect_terms)

        context_text = " ".join(str(c.get("content", "")) for c in contexts)
        ans_tokens = _tokenize(answer)
        ctx_tokens = _tokenize(context_text)
        overlap = 0.0
        if ans_tokens:
            overlap = len(ans_tokens & ctx_tokens) / float(len(ans_tokens))
        overlap_values.append(overlap)

        grounded = overlap >= grounded_threshold
        hallucination = overlap < hallucination_threshold or not answer_has_source

        source_hit_flags.append(1.0 if answer_has_source else 0.0)
        grounded_flags.append(1.0 if grounded else 0.0)
        hallucination_flags.append(1.0 if hallucination else 0.0)

        records.append(
            {
                "eval_id": row.get("id"),
                "question": question,
                "answer": answer,
                "context_count": len(contexts),
                "source_hit": bool(answer_has_source),
                "expect_term_hit": bool(expect_hit),
                "context_overlap": float(overlap),
                "grounded": bool(grounded),
                "hallucination_flag": bool(hallucination),
                "evaluated_at": pd.Timestamp.utcnow(),
            }
        )

    if not records:
        raise RuntimeError("No evaluation rows processed.")

    results_df = pd.DataFrame(records)
    summary_df = pd.DataFrame(
        [
            {
                "evaluated_at": pd.Timestamp.utcnow(),
                "questions_evaluated": len(records),
                "source_hit_rate": float(mean(source_hit_flags)),
                "groundedness_rate": float(mean(grounded_flags)),
                "hallucination_rate": float(mean(hallucination_flags)),
                "avg_context_overlap": float(mean(overlap_values)),
            }
        ]
    )

    results_table = f"{project_id}.{dataset_id}.rag_eval_results"
    summary_table = f"{project_id}.{dataset_id}.rag_eval_summary"

    append_cfg = bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
    bq.load_table_from_dataframe(results_df, results_table, job_config=append_cfg, location=bq_location).result()
    bq.load_table_from_dataframe(summary_df, summary_table, job_config=append_cfg, location=bq_location).result()

    print("RAG evaluation completed.")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
