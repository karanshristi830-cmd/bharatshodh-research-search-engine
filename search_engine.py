"""Hybrid semantic + BM25 retrieval engine with Elasticsearch & local vector support."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence

import numpy as np
import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from ingestion.ingest import IngestionPipeline
from ingestion.schema import ResearchDocument

from .embeddings import SemanticEmbedder

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
MAPPINGS_PATH = Path(__file__).resolve().parent.parent / "elasticsearch" / "mappings.json"


def _tokenize(text: str) -> list[str]:
    """Tokenize and filter English stopwords for BM25 lexical scoring."""
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in ENGLISH_STOP_WORDS]


class BM25Index:
    """Field-weighted Okapi BM25 index mirroring Elasticsearch multi_match."""

    FIELD_WEIGHTS: dict[str, float] = {
        "title": 3.0,
        "keywords": 2.2,
        "authors": 1.4,
        "institution": 1.2,
        "abstract": 1.0,
    }

    def __init__(self, docs: Sequence[ResearchDocument], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs = len(docs)
        self.doc_freqs: Counter[str] = Counter()
        self.field_tfs: list[dict[str, Counter[str]]] = []
        self.doc_lengths: list[float] = []

        for doc in docs:
            per_field: dict[str, Counter[str]] = {
                "title": Counter(_tokenize(doc.title)),
                "keywords": Counter(_tokenize(" ".join(doc.keywords))),
                "authors": Counter(_tokenize(" ".join(doc.authors))),
                "institution": Counter(_tokenize(doc.institution)),
                "abstract": Counter(_tokenize(doc.abstract)),
            }
            self.field_tfs.append(per_field)
            unique_terms: set[str] = set()
            weighted_len = 0.0
            for fname, counts in per_field.items():
                unique_terms.update(counts.keys())
                weighted_len += sum(counts.values()) * self.FIELD_WEIGHTS[fname]
            self.doc_lengths.append(weighted_len)
            for term in unique_terms:
                self.doc_freqs[term] += 1

        self.avgdl = (sum(self.doc_lengths) / self.num_docs) if self.num_docs else 1.0

    def score_all(self, query: str) -> tuple[np.ndarray, list[list[str]]]:
        """Compute BM25 scores and matched lexical terms for all documents."""
        q_tokens = _tokenize(query)
        scores = np.zeros(self.num_docs, dtype=np.float32)
        matched_terms: list[list[str]] = [[] for _ in range(self.num_docs)]
        if not q_tokens or self.num_docs == 0:
            return scores, matched_terms

        unique_q = list(dict.fromkeys(q_tokens))
        for idx in range(self.num_docs):
            dl = max(self.doc_lengths[idx], 1.0)
            per_field = self.field_tfs[idx]
            doc_score = 0.0
            hits: list[str] = []
            for term in unique_q:
                df = self.doc_freqs.get(term, 0)
                if df == 0:
                    continue
                tf_weighted = sum(
                    per_field[fname].get(term, 0) * weight
                    for fname, weight in self.FIELD_WEIGHTS.items()
                )
                if tf_weighted <= 0:
                    continue
                hits.append(term)
                idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
                denom = tf_weighted + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                doc_score += idf * ((tf_weighted * (self.k1 + 1.0)) / max(denom, 1e-9))
            scores[idx] = doc_score
            matched_terms[idx] = hits
        return scores, matched_terms


@dataclass
class SearchFilters:
    """Filter parameters matching Requirement R3."""

    subject: str | None = None
    repository: str | None = None
    institution: str | None = None
    doc_type: str | None = None
    year_from: int | None = None
    year_to: int | None = None

    def matches(self, doc: ResearchDocument) -> bool:
        if self.subject and self.subject.lower() != "all" and doc.subject != self.subject:
            return False
        if self.repository and self.repository.lower() != "all" and doc.repository != self.repository:
            return False
        if (
            self.institution
            and self.institution.lower() != "all"
            and self.institution.lower() not in doc.institution.lower()
        ):
            return False
        if self.doc_type and self.doc_type.lower() != "all" and doc.doc_type != self.doc_type:
            return False
        if self.year_from is not None and doc.year < self.year_from:
            return False
        if self.year_to is not None and doc.year > self.year_to:
            return False
        return True


def _compute_facets(docs: Sequence[ResearchDocument]) -> dict[str, list[dict[str, Any]]]:
    """Compute Elasticsearch-style term aggregations over matching documents."""
    subjects = Counter(d.subject for d in docs)
    repositories = Counter(d.repository for d in docs)
    institutions = Counter(d.institution for d in docs)
    doc_types = Counter(d.doc_type for d in docs)
    years = Counter(d.year for d in docs)

    def _fmt(counter: Counter[Any], limit: int = 20, sort_key_desc: bool = False) -> list[dict[str, Any]]:
        items = counter.items()
        if sort_key_desc:
            ordered = sorted(items, key=lambda kv: kv[0], reverse=True)
        else:
            ordered = sorted(items, key=lambda kv: (-kv[1], str(kv[0])))
        return [{"value": k, "count": v} for k, v in ordered[:limit]]

    return {
        "subjects": _fmt(subjects),
        "repositories": _fmt(repositories),
        "institutions": _fmt(institutions, limit=25),
        "doc_types": _fmt(doc_types),
        "years": _fmt(years, limit=15, sort_key_desc=True),
    }


class ElasticsearchClient:
    """Optional live Elasticsearch 8.x REST adapter for hybrid kNN + BM25 retrieval."""

    def __init__(self, base_url: str | None = None, index_name: str = "indian_research_papers") -> None:
        self.base_url = (base_url or os.environ.get("ELASTICSEARCH_URL") or "").rstrip("/")
        self.index_name = index_name

    def is_available(self) -> bool:
        if not self.base_url:
            return False
        try:
            resp = requests.get(f"{self.base_url}/_cluster/health", timeout=1.5)
            return resp.status_code == 200
        except Exception:
            return False

    def ensure_index_and_bulk_load(
        self, docs: Sequence[ResearchDocument], embeddings: np.ndarray
    ) -> bool:
        if not self.is_available():
            return False
        try:
            head = requests.head(f"{self.base_url}/{self.index_name}", timeout=3)
            if head.status_code == 404 and MAPPINGS_PATH.exists():
                mapping_body = json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))
                mapping_body["mappings"]["properties"]["embedding"]["dims"] = int(embeddings.shape[1])
                requests.put(
                    f"{self.base_url}/{self.index_name}",
                    json=mapping_body,
                    timeout=10,
                ).raise_for_status()

            lines: list[str] = []
            for doc, vec in zip(docs, embeddings):
                lines.append(json.dumps({"index": {"_index": self.index_name, "_id": doc.id}}))
                body = doc.to_dict()
                body["embedding"] = [float(x) for x in vec.tolist()]
                lines.append(json.dumps(body))
            payload = "\n".join(lines) + "\n"
            requests.post(
                f"{self.base_url}/_bulk?refresh=true",
                data=payload.encode("utf-8"),
                headers={"Content-Type": "application/x-ndjson"},
                timeout=30,
            ).raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Elasticsearch bulk indexing skipped: %s", exc)
            return False


class HybridSearchEngine:
    """Unified semantic + lexical search engine serving the API and UI."""

    def __init__(
        self,
        corpus_path: Path | str | None = None,
        allow_model_download: bool = False,
    ) -> None:
        self.pipeline = (
            IngestionPipeline(corpus_path) if corpus_path else IngestionPipeline()
        )
        self.embedder = SemanticEmbedder(
            prefer_transformer=True,
            allow_download=allow_model_download,
        )
        self.es_client = ElasticsearchClient()
        self.docs: list[ResearchDocument] = []
        self.doc_by_id: dict[str, ResearchDocument] = {}
        self.idx_by_id: dict[str, int] = {}
        self.embeddings: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self.bm25: BM25Index | None = None
        self.active_engine = "local-hybrid"
        self.reload()

    def reload(self) -> int:
        """Load corpus from disk and rebuild vector + BM25 indices."""
        self.docs = self.pipeline.load_corpus()
        self.doc_by_id = {doc.id: doc for doc in self.docs}
        self.idx_by_id = {doc.id: i for i, doc in enumerate(self.docs)}
        texts = [
            f"{d.title}. {d.abstract} Keywords: {', '.join(d.keywords)}. Subject: {d.subject}."
            for d in self.docs
        ]
        doc_ids = [d.id for d in self.docs]
        self.embeddings = self.embedder.fit_corpus(doc_ids, texts)
        self.bm25 = BM25Index(self.docs)

        if self.es_client.is_available() and len(self.docs) > 0:
            if self.es_client.ensure_index_and_bulk_load(self.docs, self.embeddings):
                self.active_engine = "elasticsearch-8-hybrid"
            else:
                self.active_engine = "local-hybrid"
        else:
            self.active_engine = "local-hybrid"
        return len(self.docs)

    def search(
        self,
        query: str = "",
        mode: str = "hybrid",
        filters: SearchFilters | None = None,
        page: int = 1,
        size: int = 10,
    ) -> dict[str, Any]:
        """Execute semantic, lexical, or hybrid retrieval with faceted filters."""
        t0 = time.perf_counter()
        active_filters = filters or SearchFilters()
        mode_norm = mode.lower().strip()
        if mode_norm not in {"hybrid", "semantic", "lexical"}:
            mode_norm = "hybrid"

        q = query.strip()
        n = len(self.docs)
        if n == 0:
            return {
                "query": q,
                "mode": mode_norm,
                "engine": self.active_engine,
                "embedding_backend": self.embedder.active_backend,
                "total": 0,
                "page": page,
                "size": size,
                "took_ms": 0.0,
                "results": [],
                "facets": _compute_facets([]),
            }

        filtered_indices = [i for i, d in enumerate(self.docs) if active_filters.matches(d)]

        if not q:
            # Browse mode sorted by recency & citation impact
            ordered = sorted(
                filtered_indices,
                key=lambda i: (self.docs[i].year, self.docs[i].citation_count),
                reverse=True,
            )
            matched_docs = [self.docs[i] for i in ordered]
            total = len(ordered)
            start = max(0, (page - 1) * size)
            page_indices = ordered[start : start + size]
            results = [
                self._serialize_hit(
                    self.docs[i],
                    rank=start + pos + 1,
                    score=1.0,
                    semantic_score=0.0,
                    lexical_score=0.0,
                    matched_terms=[],
                    mode="browse",
                )
                for pos, i in enumerate(page_indices)
            ]
            took_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "query": q,
                "mode": "browse",
                "engine": self.active_engine,
                "embedding_backend": self.embedder.active_backend,
                "total": total,
                "page": page,
                "size": size,
                "took_ms": took_ms,
                "results": results,
                "facets": _compute_facets(matched_docs),
            }

        # Compute dense semantic cosine similarities
        q_vec = self.embedder.encode_query(q)
        raw_sem = (self.embeddings @ q_vec).astype(np.float32)
        sem_norm = np.clip((raw_sem + 0.1) / 1.1, 0.0, 1.0)

        # Compute BM25 lexical scores with saturation scaling so single incidental
        # keyword hits do not overwhelm high-confidence semantic matches.
        assert self.bm25 is not None
        raw_bm25, matched_terms_all = self.bm25.score_all(q)
        max_bm25 = float(np.max(raw_bm25)) if n > 0 else 0.0
        lex_norm = (raw_bm25 / max_bm25) if max_bm25 > 0 else np.zeros(n, dtype=np.float32)
        lex_sat = np.where(raw_bm25 > 0, raw_bm25 / (raw_bm25 + 6.0), 0.0).astype(np.float32)

        # Reciprocal Rank Fusion (RRF) for hybrid mode
        sem_order = np.argsort(-raw_sem)
        lex_order = np.argsort(-raw_bm25)
        sem_ranks = np.empty(n, dtype=np.float32)
        lex_ranks = np.empty(n, dtype=np.float32)
        sem_ranks[sem_order] = np.arange(1, n + 1, dtype=np.float32)
        lex_ranks[lex_order] = np.arange(1, n + 1, dtype=np.float32)

        rrf_k = 40.0
        rrf_scores = (1.0 / (rrf_k + sem_ranks)) + (
            0.5 * (1.0 / (rrf_k + lex_ranks)) * (raw_bm25 > 0).astype(np.float32)
        )
        max_rrf = float(np.max(rrf_scores)) if n > 0 else 1.0
        rrf_norm = rrf_scores / max(max_rrf, 1e-9)

        if mode_norm == "semantic":
            final_scores = sem_norm
            candidate_indices = [i for i in filtered_indices if sem_norm[i] > 0.12]
            if not candidate_indices:
                candidate_indices = filtered_indices
        elif mode_norm == "lexical":
            final_scores = lex_norm
            # Strict keyword-only mode returns only lexical matches (demonstrates keyword gap!)
            candidate_indices = [i for i in filtered_indices if raw_bm25[i] > 0.0]
        else:
            # Calibrated hybrid blend of semantic cosine + saturated BM25 + RRF
            final_scores = 0.65 * sem_norm + 0.20 * lex_sat + 0.15 * rrf_norm
            candidate_indices = [
                i for i in filtered_indices if sem_norm[i] > 0.15 or raw_bm25[i] > 0.0
            ]
            if not candidate_indices:
                candidate_indices = filtered_indices

        ordered = sorted(
            candidate_indices,
            key=lambda i: (float(final_scores[i]), float(sem_norm[i]), self.docs[i].citation_count),
            reverse=True,
        )
        matched_docs = [self.docs[i] for i in ordered]
        total = len(ordered)
        start = max(0, (page - 1) * size)
        page_indices = ordered[start : start + size]

        results = [
            self._serialize_hit(
                self.docs[i],
                rank=start + pos + 1,
                score=float(final_scores[i]),
                semantic_score=float(raw_sem[i]),
                lexical_score=float(lex_norm[i]),
                matched_terms=matched_terms_all[i],
                mode=mode_norm,
            )
            for pos, i in enumerate(page_indices)
        ]

        took_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query": q,
            "mode": mode_norm,
            "engine": self.active_engine,
            "embedding_backend": self.embedder.active_backend,
            "total": total,
            "page": page,
            "size": size,
            "took_ms": took_ms,
            "results": results,
            "facets": _compute_facets(matched_docs if matched_docs else [self.docs[i] for i in filtered_indices]),
        }

    def compare_modes(
        self, query: str, filters: SearchFilters | None = None, size: int = 5
    ) -> dict[str, Any]:
        """Run Semantic/Hybrid vs Keyword-only BM25 side-by-side on the same query."""
        hybrid_res = self.search(query=query, mode="hybrid", filters=filters, page=1, size=size)
        lexical_res = self.search(query=query, mode="lexical", filters=filters, page=1, size=size)

        hybrid_ids = {r["id"] for r in hybrid_res["results"]}
        lexical_ids = {r["id"] for r in lexical_res["results"]}
        semantic_unique = len(hybrid_ids - lexical_ids)
        return {
            "query": query,
            "hybrid": hybrid_res,
            "lexical": lexical_res,
            "comparison": {
                "hybrid_total": hybrid_res["total"],
                "lexical_total": lexical_res["total"],
                "overlap_top_k": len(hybrid_ids & lexical_ids),
                "conceptual_discoveries": semantic_unique,
            },
        }

    def get_paper(self, doc_id: str, related_k: int = 4) -> dict[str, Any] | None:
        """Retrieve a paper by ID along with semantically related Indian papers."""
        doc = self.doc_by_id.get(doc_id)
        if doc is None:
            return None
        idx = self.idx_by_id[doc_id]
        sims = self.embeddings @ self.embeddings[idx]
        order = np.argsort(-sims)
        related: list[dict[str, Any]] = []
        for other_idx in order:
            if int(other_idx) == idx:
                continue
            other = self.docs[int(other_idx)]
            related.append(
                {
                    **other.to_dict(),
                    "similarity": round(float(sims[int(other_idx)]), 4),
                }
            )
            if len(related) >= related_k:
                break
        return {"paper": doc.to_dict(), "related": related}

    def get_corpus_stats(self) -> dict[str, Any]:
        """Return aggregate repository, subject, and year analytics."""
        facets = _compute_facets(self.docs)
        return {
            "total_documents": len(self.docs),
            "engine": self.active_engine,
            "embedding_backend": self.embedder.active_backend,
            "embedding_dim": self.embedder.dim,
            "facets": facets,
        }

    def evaluate_benchmark(self) -> dict[str, Any]:
        """Run reproducible Precision@5 & MRR benchmark: Hybrid Semantic vs Keyword BM25."""
        benchmark_cases = [
            {
                "query": "farm stubble burning smoke tracked from orbit",
                "expected_keywords": ["paddy residue", "resourcesat", "indo-gangetic", "incineration"],
            },
            {
                "query": "cheap household filters removing toxic minerals from village wells",
                "expected_keywords": ["graphene", "arsenic", "fluoride", "ceramic"],
            },
            {
                "query": "converting vernacular scripts across northern and southern tongues",
                "expected_keywords": ["indo-aryan", "dravidian", "devanagari", "gurmukhi"],
            },
            {
                "query": "chilling vegetables off-grid using sunlight and farm waste",
                "expected_keywords": ["solar-biogas", "cold-chain", "microgrids"],
            },
            {
                "query": "cashless phone transactions helping street hawkers obtain bank credit",
                "expected_keywords": ["upi", "micro-enterprise", "microloans"],
            },
            {
                "query": "spotting craters and boulders before moon spacecraft touchdown",
                "expected_keywords": ["lunar", "hazard avoidance", "regolith"],
            },
        ]

        def _is_relevant(hit: dict[str, Any], expected_kws: list[str]) -> bool:
            blob = f"{hit['title']} {hit['abstract']}".lower()
            return any(kw in blob for kw in expected_kws)

        rows: list[dict[str, Any]] = []
        hyb_p5_list: list[float] = []
        lex_p5_list: list[float] = []
        hyb_mrr_list: list[float] = []
        lex_mrr_list: list[float] = []

        for case in benchmark_cases:
            q = case["query"]
            kws = case["expected_keywords"]
            hyb = self.search(q, mode="hybrid", size=5)["results"]
            lex = self.search(q, mode="lexical", size=5)["results"]

            def _metrics(hits: list[dict[str, Any]]) -> tuple[float, float]:
                if not hits:
                    return 0.0, 0.0
                rel_count = sum(1 for h in hits if _is_relevant(h, kws))
                p5 = rel_count / 5.0
                mrr = 0.0
                for rank_i, h in enumerate(hits, start=1):
                    if _is_relevant(h, kws):
                        mrr = 1.0 / rank_i
                        break
                return p5, mrr

            hp5, hmrr = _metrics(hyb)
            lp5, lmrr = _metrics(lex)
            hyb_p5_list.append(hp5)
            lex_p5_list.append(lp5)
            hyb_mrr_list.append(hmrr)
            lex_mrr_list.append(lmrr)
            rows.append(
                {
                    "query": q,
                    "hybrid_p5": round(hp5, 2),
                    "lexical_p5": round(lp5, 2),
                    "hybrid_mrr": round(hmrr, 2),
                    "lexical_mrr": round(lmrr, 2),
                    "hybrid_top1": hyb[0]["title"] if hyb else "No match",
                    "lexical_top1": lex[0]["title"] if lex else "No match",
                }
            )

        return {
            "summary": {
                "queries_evaluated": len(benchmark_cases),
                "hybrid_avg_p5": round(sum(hyb_p5_list) / len(hyb_p5_list), 3),
                "lexical_avg_p5": round(sum(lex_p5_list) / len(lex_p5_list), 3),
                "hybrid_avg_mrr": round(sum(hyb_mrr_list) / len(hyb_mrr_list), 3),
                "lexical_avg_mrr": round(sum(lex_mrr_list) / len(lex_mrr_list), 3),
            },
            "cases": rows,
        }

    @staticmethod
    def _serialize_hit(
        doc: ResearchDocument,
        rank: int,
        score: float,
        semantic_score: float,
        lexical_score: float,
        matched_terms: list[str],
        mode: str,
    ) -> dict[str, Any]:
        payload = doc.to_dict()
        payload["rank"] = rank
        payload["score"] = round(score, 4)
        payload["semantic_similarity"] = round(max(0.0, semantic_score) * 100, 1)
        payload["lexical_score"] = round(lexical_score * 100, 1)
        payload["matched_terms"] = matched_terms
        payload["match_mode"] = mode
        return payload
