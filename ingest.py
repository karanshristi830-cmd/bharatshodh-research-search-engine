"""Unified ingestion pipeline CLI and programmatic runner."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

from .schema import ResearchDocument, validate_document
from .sources import OAIPMHHarvester, OpenAlexIndiaHarvester, deduplicate_documents

logger = logging.getLogger(__name__)

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "indian_research_corpus.json"


class IngestionPipeline:
    """Aggregates, normalizes, deduplicates, and persists Indian research metadata."""

    def __init__(self, corpus_path: Path | str = DEFAULT_CORPUS_PATH) -> None:
        self.corpus_path = Path(corpus_path)

    def load_corpus(self) -> list[ResearchDocument]:
        """Load existing normalized records from disk."""
        if not self.corpus_path.exists():
            return []
        raw = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        docs = [ResearchDocument.from_dict(item) for item in raw]
        return [d for d in docs if validate_document(d)]

    def save_corpus(self, docs: Iterable[ResearchDocument]) -> list[ResearchDocument]:
        """Deduplicate and save records to disk."""
        clean = deduplicate_documents(d for d in docs if validate_document(d))
        clean.sort(key=lambda d: (d.year, d.citation_count), reverse=True)
        self.corpus_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [d.to_dict() for d in clean]
        self.corpus_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return clean

    def ingest_openalex(self, queries: list[str] | None = None, limit_per_query: int = 20) -> list[ResearchDocument]:
        """Fetch live public Indian research papers from OpenAlex and merge into corpus."""
        harvester = OpenAlexIndiaHarvester()
        existing = self.load_corpus()
        fetched: list[ResearchDocument] = []
        target_queries = queries or [
            "machine learning agriculture India",
            "satellite remote sensing ISRO India",
            "Indic language natural language processing",
            "tuberculosis genomics ICMR India",
            "solar microgrid renewable energy India",
        ]
        for q in target_queries:
            fetched.extend(harvester.fetch(query=q, limit=limit_per_query))
        merged = self.save_corpus([*existing, *fetched])
        return merged

    def ingest_oai_pmh(
        self,
        endpoint_url: str,
        repository_name: str,
        default_institution: str = "Indian University",
        default_doc_type: str = "PhD Thesis",
        limit: int = 25,
    ) -> list[ResearchDocument]:
        """Fetch records from a public OAI-PMH Indian repository and merge into corpus."""
        harvester = OAIPMHHarvester()
        existing = self.load_corpus()
        fetched = harvester.fetch(
            endpoint_url=endpoint_url,
            repository_name=repository_name,
            default_institution=default_institution,
            default_doc_type=default_doc_type,
            limit=limit,
        )
        return self.save_corpus([*existing, *fetched])


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest public Indian research metadata.")
    parser.add_argument("--source", choices=["openalex", "oai"], default="openalex")
    parser.add_argument("--query", type=str, default=None, help="Topic query for OpenAlex")
    parser.add_argument("--url", type=str, default="https://shodhganga.inflibnet.ac.in/oai/request")
    parser.add_argument("--repo", type=str, default="Shodhganga (INFLIBNET)")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    pipeline = IngestionPipeline()
    if args.source == "openalex":
        queries = [args.query] if args.query else None
        docs = pipeline.ingest_openalex(queries=queries, limit_per_query=args.limit)
    else:
        docs = pipeline.ingest_oai_pmh(args.url, repository_name=args.repo, limit=args.limit)
    print(f"Corpus updated: {len(docs)} documents stored at {pipeline.corpus_path}")


if __name__ == "__main__":
    main()
