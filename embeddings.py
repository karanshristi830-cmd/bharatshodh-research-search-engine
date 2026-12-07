"""NLP semantic embedding engine with HuggingFace Transformer + offline LSA fallback."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "embeddings_cache.npz"
)

# Domain synonym/concept bridge for lightweight offline semantic fallback
DOMAIN_CONCEPT_MAP: dict[str, str] = {
    "stubble": "paddy biomass residue incineration burning air quality punjab",
    "burning": "incineration combustion thermal anomaly biomass emissions",
    "satellite": "remote sensing orbital resourcesat sentinel isro earth observation",
    "space": "orbital spacecraft lunar isro propulsion satellite",
    "lunar": "moon chandrayaan planetary regolith lander",
    "regional language": "indic hindi punjabi tamil bengali telugu devanagari gurmukhi multilingual",
    "translation": "machine translation cross-lingual nlp neural encoder",
    "handwritten": "ocr manuscript digitization character recognition",
    "water purification": "arsenic fluoride remediation filtration graphene membrane potable",
    "nanomaterials": "nanoparticles graphene nanostructure ceramic",
    "tuberculosis": "mycobacterium rifampicin drug resistance sputum genomics",
    "solar": "photovoltaic perovskite clean energy microgrid renewable",
    "farming": "agriculture crop soil moisture smallholder yield agronomy",
    "flood": "inundation drainage monsoon stormwater disaster",
    "upi": "digital payment fintech microfinance financial inclusion",
    "quantum": "post-quantum lattice cryptography security",
}


def expand_conceptual_text(text: str) -> str:
    """Enrich text with Indian academic domain bridges for offline LSA mode."""
    lower = text.lower()
    additions = [exp for key, exp in DOMAIN_CONCEPT_MAP.items() if key in lower]
    if not additions:
        return text
    return f"{text} {' '.join(additions)}"


class SemanticEmbedder:
    """Computes L2-normalized semantic vector representations for research texts."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        prefer_transformer: bool = True,
        allow_download: bool = False,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
    ) -> None:
        self.model_name = model_name
        self.prefer_transformer = prefer_transformer
        self.allow_download = allow_download
        self.cache_path = Path(cache_path)

        self.active_backend = "lsa"
        self.dim = 128
        self._tokenizer = None
        self._model = None
        self._torch = None

        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

        if self.prefer_transformer:
            self._try_load_transformer()

    def _try_load_transformer(self) -> bool:
        """Load HuggingFace transformer model if locally cached or downloads allowed."""
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            local_only = not self.allow_download
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=local_only
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, local_files_only=local_only
            )
            self._model.eval()
            self._torch = torch
            self.active_backend = f"transformer ({self.model_name})"
            self.dim = int(self._model.config.hidden_size)
            logger.info("Loaded transformer embedder: %s (%dd)", self.model_name, self.dim)
            return True
        except Exception as exc:
            logger.info(
                "Transformer model '%s' not loaded (%s); using fast LSA semantic fallback.",
                self.model_name,
                exc,
            )
            self._tokenizer = None
            self._model = None
            self.active_backend = "lsa-semantic"
            return False

    @property
    def is_transformer(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _encode_transformer(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        assert self._tokenizer is not None and self._model is not None and self._torch is not None
        torch = self._torch
        vectors: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                )
                outputs = self._model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                mean_pooled = summed / counts
                vecs = mean_pooled.cpu().numpy().astype(np.float32)
                vectors.append(normalize(vecs, norm="l2"))
        return np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype=np.float32)

    def _fit_lsa(self, texts: Sequence[str]) -> np.ndarray:
        expanded = [expand_conceptual_text(t) for t in texts]
        self._tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
        )
        tfidf_matrix = self._tfidf.fit_transform(expanded)
        n_components = max(8, min(160, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        reduced = self._svd.fit_transform(tfidf_matrix).astype(np.float32)
        self.dim = int(reduced.shape[1])
        self.active_backend = "lsa-semantic"
        return normalize(reduced, norm="l2").astype(np.float32)

    def _encode_lsa_query(self, texts: Sequence[str]) -> np.ndarray:
        if self._tfidf is None or self._svd is None:
            raise RuntimeError("LSA embedder must be fit on corpus before encoding queries.")
        expanded = [expand_conceptual_text(t) for t in texts]
        tfidf_matrix = self._tfidf.transform(expanded)
        reduced = self._svd.transform(tfidf_matrix).astype(np.float32)
        return normalize(reduced, norm="l2").astype(np.float32)

    @staticmethod
    def _corpus_fingerprint(doc_ids: Sequence[str], texts: Sequence[str], backend: str) -> str:
        hasher = hashlib.sha256()
        hasher.update(backend.encode("utf-8"))
        for doc_id, text in zip(doc_ids, texts):
            hasher.update(doc_id.encode("utf-8"))
            hasher.update(str(len(text)).encode("utf-8"))
        return hasher.hexdigest()

    def fit_corpus(self, doc_ids: Sequence[str], texts: Sequence[str]) -> np.ndarray:
        """Compute or load cached embeddings for the indexed corpus."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self.is_transformer:
            fp = self._corpus_fingerprint(doc_ids, texts, self.active_backend)
            if self.cache_path.exists():
                try:
                    cached = np.load(self.cache_path, allow_pickle=False)
                    if str(cached["fingerprint"]) == fp and cached["embeddings"].shape[0] == len(texts):
                        logger.info("Loaded cached transformer embeddings from %s", self.cache_path)
                        return cached["embeddings"].astype(np.float32)
                except Exception as exc:
                    logger.warning("Ignoring invalid embedding cache: %s", exc)

            matrix = self._encode_transformer(texts)
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(self.cache_path, fingerprint=fp, embeddings=matrix)
            except Exception as exc:
                logger.warning("Could not write embedding cache: %s", exc)
            return matrix

        return self._fit_lsa(texts)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single natural-language search query into an L2-normalized vector."""
        if not query.strip():
            return np.zeros((self.dim,), dtype=np.float32)
        if self.is_transformer:
            return self._encode_transformer([query])[0]
        return self._encode_lsa_query([query])[0]
