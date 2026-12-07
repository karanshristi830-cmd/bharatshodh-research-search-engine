"""Multi-repository ingestion package for Indian research metadata."""

from .schema import ResearchDocument, normalize_subject, validate_document
from .ingest import IngestionPipeline

__all__ = [
    "ResearchDocument",
    "IngestionPipeline",
    "normalize_subject",
    "validate_document",
]
