"""Pre-compute and cache HuggingFace transformer embeddings for the corpus."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.search_engine import HybridSearchEngine


def main() -> None:
    print("Initializing HybridSearchEngine with transformer embeddings...")
    engine = HybridSearchEngine(allow_model_download=True)
    print(f"Loaded {len(engine.docs)} documents.")
    print(f"Active embedding backend: {engine.embedder.active_backend} ({engine.embedder.dim} dims)")
    bench = engine.evaluate_benchmark()
    print("Benchmark Summary (Semantic Hybrid vs Keyword BM25):")
    print(bench["summary"])


if __name__ == "__main__":
    main()
