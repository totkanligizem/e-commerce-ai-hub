from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.local_hybrid_search import LocalHybridVectorSearch

load_dotenv(ROOT / ".env", override=True)


if __name__ == "__main__":
    searcher = LocalHybridVectorSearch()
    question = "hızlı teslimat için hafif ve uygun fiyatlı ürün öner"
    results = searcher.search(question, top_k=5)

    print("QUESTION:")
    print(question)
    print("\nTOP RESULTS:")
    for idx, item in enumerate(results, start=1):
        print(
            f"{idx}. {item.product_key} | {item.source_dataset} | "
            f"hybrid={item.hybrid_score:.4f} semantic={item.semantic_score:.4f} lexical={item.lexical_score:.4f}"
        )
        print(f"   {item.title}")
