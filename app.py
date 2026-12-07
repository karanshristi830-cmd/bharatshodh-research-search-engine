"""Flask REST API & static React server for the National Research Paper Search Engine."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from ingestion.ingest import IngestionPipeline
from .search_engine import HybridSearchEngine, SearchFilters

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def create_app(corpus_path: Path | str | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    engine = HybridSearchEngine(corpus_path=corpus_path, allow_model_download=False)
    app.config["SEARCH_ENGINE"] = engine

    @app.after_request
    def _add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        return jsonify(
            {
                "status": "ok",
                "engine": eng.active_engine,
                "embedding_backend": eng.embedder.active_backend,
                "embedding_dim": eng.embedder.dim,
                "indexed_documents": len(eng.docs),
            }
        )

    @app.route("/api/stats", methods=["GET"])
    def stats():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        return jsonify(eng.get_corpus_stats())

    @app.route("/api/search", methods=["GET"])
    def search():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        q = request.args.get("q", "")
        mode = request.args.get("mode", "hybrid")
        page = max(1, _parse_int(request.args.get("page")) or 1)
        size = min(50, max(1, _parse_int(request.args.get("size")) or 10))
        filters = SearchFilters(
            subject=request.args.get("subject"),
            repository=request.args.get("repository"),
            institution=request.args.get("institution"),
            doc_type=request.args.get("doc_type"),
            year_from=_parse_int(request.args.get("year_from")),
            year_to=_parse_int(request.args.get("year_to")),
        )
        return jsonify(eng.search(query=q, mode=mode, filters=filters, page=page, size=size))

    @app.route("/api/compare", methods=["GET"])
    def compare():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify({"error": "Query parameter 'q' is required for comparison."}), 400
        size = min(10, max(1, _parse_int(request.args.get("size")) or 5))
        filters = SearchFilters(
            subject=request.args.get("subject"),
            repository=request.args.get("repository"),
            institution=request.args.get("institution"),
            doc_type=request.args.get("doc_type"),
            year_from=_parse_int(request.args.get("year_from")),
            year_to=_parse_int(request.args.get("year_to")),
        )
        return jsonify(eng.compare_modes(query=q, filters=filters, size=size))

    @app.route("/api/papers/<doc_id>", methods=["GET"])
    def paper_detail(doc_id: str):
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        detail = eng.get_paper(doc_id)
        if detail is None:
            return jsonify({"error": f"Document '{doc_id}' not found."}), 404
        return jsonify(detail)

    @app.route("/api/evaluate", methods=["GET"])
    def evaluate():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        return jsonify(eng.evaluate_benchmark())

    @app.route("/api/ingest", methods=["POST"])
    def ingest():
        eng: HybridSearchEngine = app.config["SEARCH_ENGINE"]
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        source = str(payload.get("source", "openalex")).lower()
        limit = min(50, max(1, int(payload.get("limit", 10))))

        pipeline = IngestionPipeline(eng.pipeline.corpus_path)
        before_count = len(eng.docs)
        if source == "oai":
            endpoint = str(
                payload.get("url") or "https://shodhganga.inflibnet.ac.in/oai/request"
            )
            repo_name = str(payload.get("repository") or "Shodhganga (INFLIBNET)")
            docs = pipeline.ingest_oai_pmh(endpoint, repository_name=repo_name, limit=limit)
        else:
            topic = str(payload.get("query") or "sustainable agriculture AI India").strip()
            docs = pipeline.ingest_openalex(queries=[topic], limit_per_query=limit)

        after_count = eng.reload()
        return jsonify(
            {
                "status": "completed",
                "source": source,
                "before_count": before_count,
                "after_count": after_count,
                "added": max(0, len(docs) - before_count),
            }
        )

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    app = create_app()
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Starting National Research Paper Search Engine at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
