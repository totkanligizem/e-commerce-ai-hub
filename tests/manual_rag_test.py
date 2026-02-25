from __future__ import annotations

import json
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.vector_search import VertexRAGService

load_dotenv(ROOT / ".env", override=True)


if __name__ == "__main__":
    rag = VertexRAGService()
    question = "Kargo gecikmesini azaltmak icin hangi urun tipleri daha avantajli?"
    result = rag.answer(question=question, top_k=5)

    print("QUESTION:")
    print(result["question"])
    print("\nANSWER:")
    print(result["answer"])
    print("\nCONTEXTS:")
    print(json.dumps(result["contexts"], ensure_ascii=False, indent=2))
