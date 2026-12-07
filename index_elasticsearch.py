"""CLI to push the Indian research corpus and dense embeddings into Elasticsearch."""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.search_engine import ElasticsearchClient, HybridSearchEngine


def main() -> None:
    es_url = os.environ.get("ELASTICSEARCH_URL", "http://127.0.0.1:9200")
    client = ElasticsearchClient(base_url=es_url)
    if not client.is_available():
        print(f"Elasticsearch not reachable at {es_url}. Start it with `docker compose up -d`.")
        sys.exit(1)

    engine = HybridSearchEngine(allow_model_download=False)
    ok = client.ensure_index_and_bulk_load(engine.docs, engine.embeddings)
    if ok:
        print(f"Successfully indexed {len(engine.docs)} documents into {es_url}/{client.index_name}")
    else:
        print("Failed to index documents into Elasticsearch.")
        sys.exit(1)


if __name__ == "__main__":
    main()
