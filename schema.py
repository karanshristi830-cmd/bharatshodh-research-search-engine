"""Normalized metadata schema for Indian research repository records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import re
from typing import Any


SUBJECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Regional Language & Digital Humanities": (
        "hindi",
        "punjabi",
        "tamil",
        "bengali",
        "telugu",
        "marathi",
        "sanskrit",
        "indic",
        "devanagari",
        "gurmukhi",
        "multilingual",
        "machine translation",
        "speech recognition",
        "ocr",
        "manuscript",
        "regional language",
    ),
    "Computer Science & AI": (
        "machine learning",
        "deep learning",
        "artificial intelligence",
        "neural",
        "nlp",
        "natural language",
        "computer vision",
        "cybersecurity",
        "blockchain",
        "cloud computing",
        "iot",
        "algorithm",
        "software",
        "data mining",
        "transformer",
    ),
    "Agriculture & Food Technology": (
        "agriculture",
        "crop",
        "soil",
        "monsoon",
        "irrigation",
        "paddy",
        "wheat",
        "rice",
        "stubble",
        "millet",
        "agronomy",
        "precision farming",
        "food",
        "fertilizer",
        "yield",
    ),
    "Biotechnology & Healthcare": (
        "health",
        "clinical",
        "tuberculosis",
        "malaria",
        "dengue",
        "diabetes",
        "cancer",
        "genom",
        "vaccine",
        "ayurveda",
        "pharma",
        "drug",
        "biotech",
        "medical",
        "disease",
        "icmr",
        "aiims",
    ),
    "Aerospace & Space Technology": (
        "satellite",
        "isro",
        "remote sensing",
        "chandrayaan",
        "propulsion",
        "orbital",
        "spacecraft",
        "radar",
        "sar",
        "earth observation",
        "aerospace",
        "uav",
        "drone",
        "avionic",
        "navic",
    ),
    "Renewable Energy & Environment": (
        "solar",
        "photovoltaic",
        "wind energy",
        "hydrogen",
        "battery",
        "climate",
        "air quality",
        "pollution",
        "wastewater",
        "water purification",
        "hydrology",
        "groundwater",
        "river",
        "biodiversity",
        "sustainability",
    ),
    "Materials Science & Engineering": (
        "nanomaterial",
        "nanoparticle",
        "graphene",
        "composite",
        "polymer",
        "alloy",
        "semiconductor",
        "catalyst",
        "concrete",
        "manufacturing",
        "ceramic",
        "perovskite",
    ),
    "Economics, Policy & Governance": (
        "policy",
        "economy",
        "governance",
        "digital india",
        "upi",
        "fintech",
        "education",
        "rural",
        "microfinance",
        "sustainable development",
        "supply chain",
        "public health policy",
    ),
}


def normalize_subject(raw_subject: str | None, text_hint: str = "") -> str:
    """Map raw repository topics/keywords into canonical subject categories."""
    raw_lower = (raw_subject or "").lower()
    hint_lower = text_hint.lower()
    best_subject = "Multidisciplinary Studies"
    best_score = 0
    for subject, terms in SUBJECT_KEYWORDS.items():
        raw_hits = sum(3 for term in terms if term in raw_lower)
        hint_hits = sum(1 for term in terms if term in hint_lower)
        score = raw_hits + hint_hits
        if score > best_score:
            best_score = score
            best_subject = subject
    if best_score > 0:
        return best_subject
    if raw_subject and raw_subject.strip():
        return raw_subject.strip()
    return "Multidisciplinary Studies"


def compute_doc_id(title: str, repository: str, doi: str | None = None) -> str:
    """Generate a deterministic, URL-safe document ID."""
    seed = (doi or f"{repository.lower()}::{re.sub(r'\\s+', ' ', title.lower().strip())}")
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
    return f"in-res-{digest}"


@dataclass
class ResearchDocument:
    """Normalized representation of a public Indian research record."""

    id: str
    title: str
    abstract: str
    authors: list[str]
    year: int
    institution: str
    repository: str
    doc_type: str
    subject: str
    keywords: list[str] = field(default_factory=list)
    url: str = ""
    doi: str = ""
    language: str = "English"
    citation_count: int = 0
    ingested_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize document to JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResearchDocument":
        """Construct a ResearchDocument from a raw dictionary."""
        title = str(payload.get("title", "")).strip()
        repository = str(payload.get("repository", "Indian Repository")).strip()
        doi = str(payload.get("doi") or "").strip()
        doc_id = str(payload.get("id") or compute_doc_id(title, repository, doi or None))
        authors = [str(a).strip() for a in (payload.get("authors") or []) if str(a).strip()]
        keywords = [str(k).strip() for k in (payload.get("keywords") or []) if str(k).strip()]
        year = int(payload.get("year") or 2024)
        abstract = str(payload.get("abstract") or "").strip()
        subject = normalize_subject(payload.get("subject"), f"{title} {abstract} {' '.join(keywords)}")
        return cls(
            id=doc_id,
            title=title,
            abstract=abstract,
            authors=authors or ["Research Scholar"],
            year=year,
            institution=str(payload.get("institution") or "Indian Academic Institution").strip(),
            repository=repository,
            doc_type=str(payload.get("doc_type") or "Journal Article").strip(),
            subject=subject,
            keywords=keywords,
            url=str(payload.get("url") or "").strip(),
            doi=doi,
            language=str(payload.get("language") or "English").strip(),
            citation_count=int(payload.get("citation_count") or 0),
            ingested_at=str(
                payload.get("ingested_at")
                or datetime.now(timezone.utc).isoformat(timespec="seconds")
            ),
        )


def validate_document(doc: ResearchDocument) -> bool:
    """Validate that a record meets minimum indexing quality requirements."""
    return bool(
        doc.title
        and len(doc.title) >= 8
        and doc.abstract
        and len(doc.abstract) >= 40
        and 1950 <= doc.year <= 2030
    )
