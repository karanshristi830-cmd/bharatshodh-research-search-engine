"""Public repository connectors for Indian academic metadata harvesting."""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from typing import Iterable
import requests

from .schema import ResearchDocument, compute_doc_id, normalize_subject, validate_document

logger = logging.getLogger(__name__)


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex inverted index format."""
    if not inverted_index:
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return ""
    tokens = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                tokens[pos] = word
    return " ".join(tok for tok in tokens if tok).strip()


def _infer_indian_repository(institution: str, source_name: str, doc_type: str) -> str:
    """Classify the Indian repository bucket for display and cross-repo filtering."""
    inst_l = institution.lower()
    src_l = (source_name or "").lower()
    if "shodhganga" in src_l or "thesis" in doc_type.lower() or "dissertation" in doc_type.lower():
        return "Shodhganga (INFLIBNET)"
    if "csir" in inst_l or "niscpr" in src_l or "nopr" in src_l:
        return "CSIR-NIScPR NOPR"
    if "indian institute of science" in inst_l or "iisc" in inst_l:
        return "IISc ePrints"
    if "isro" in inst_l or "space applications" in inst_l or "vikram sarabhai" in inst_l:
        return "ISRO Digital Archive"
    if "drdo" in inst_l or "defence" in inst_l:
        return "DRDO DESIDOC"
    if "icmr" in inst_l or "aiims" in inst_l or "medical" in inst_l:
        return "ICMR / Medical Archive"
    if "indian institute of technology" in inst_l or "national institute of technology" in inst_l:
        return "IIT / NIT Institutional Index"
    return "OpenAlex India"


class OpenAlexIndiaHarvester:
    """Harvests public Indian-institution research metadata from OpenAlex API."""

    BASE_URL = "https://api.openalex.org/works"

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "NationalResearchSearchEngine/1.0 (CAP205 Academic Prototype)"}
        )

    def fetch(self, query: str | None = None, limit: int = 40) -> list[ResearchDocument]:
        """Fetch publicly accessible works authored at Indian institutions."""
        params: dict[str, str | int] = {
            "filter": "authorships.institutions.country_code:IN,has_abstract:true,publication_year:2018-2026",
            "per-page": min(max(limit, 1), 100),
            "sort": "cited_by_count:desc",
            "mailto": "cap205-research-prototype@lpu.in",
        }
        if query:
            params["search"] = query

        time.sleep(0.35)

        try:
            resp = self.session.get(self.BASE_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("OpenAlex fetch failed: %s", exc)
            return []

        docs: list[ResearchDocument] = []
        for item in payload.get("results", []):
            title = (item.get("display_name") or item.get("title") or "").strip()
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            if not title or len(abstract) < 40:
                continue

            authors: list[str] = []
            institution = "Indian Academic Institution"
            for authorship in item.get("authorships", []):
                author_name = (authorship.get("author") or {}).get("display_name")
                if author_name:
                    authors.append(author_name)
                for inst in authorship.get("institutions", []):
                    if inst.get("country_code") == "IN" and inst.get("display_name"):
                        institution = inst["display_name"]
                        break

            primary_loc = item.get("primary_location") or {}
            source_name = ((primary_loc.get("source") or {}).get("display_name") or "").strip()
            raw_type = (item.get("type") or "article").lower()
            if "dissertation" in raw_type or "thesis" in raw_type:
                doc_type = "PhD Thesis"
            elif "proceedings" in raw_type or "conference" in source_name.lower():
                doc_type = "Conference Paper"
            elif "report" in raw_type:
                doc_type = "Technical Report"
            else:
                doc_type = "Journal Article"

            keywords = [
                c["display_name"]
                for c in (item.get("concepts") or [])[:6]
                if c.get("display_name")
            ]
            primary_topic = ((item.get("primary_topic") or {}).get("display_name") or "")
            subject = normalize_subject(primary_topic, f"{title} {abstract} {' '.join(keywords)}")
            repository = _infer_indian_repository(institution, source_name, doc_type)
            doi = (item.get("doi") or "").replace("https://doi.org/", "").strip()
            url = (
                primary_loc.get("landing_page_url")
                or item.get("doi")
                or item.get("id")
                or ""
            )

            doc = ResearchDocument(
                id=compute_doc_id(title, repository, doi or None),
                title=title,
                abstract=abstract,
                authors=authors[:6] or ["Indian Research Author"],
                year=int(item.get("publication_year") or 2024),
                institution=institution,
                repository=repository,
                doc_type=doc_type,
                subject=subject,
                keywords=keywords,
                url=url,
                doi=doi,
                language="English",
                citation_count=int(item.get("cited_by_count") or 0),
            )
            if validate_document(doc):
                docs.append(doc)
        return docs[:limit]


class OAIPMHHarvester:
    """Standards-compliant OAI-PMH Dublin Core harvester for Indian repositories.

    Supports public endpoints such as:
    - Shodhganga (INFLIBNET): https://shodhganga.inflibnet.ac.in/oai/request
    - CSIR-NIScPR NOPR: https://nopr.niscpr.res.in/oai/request
    - IISc ePrints: https://eprints.iisc.ac.in/cgi/oai2
    """

    NS = {
        "oai": "http://www.openarchives.org/OAI/2.0/",
        "dc": "http://purl.org/dc/elements/1.1/",
        "oai_dc": "http://www.openarchives.org/OAI/2.0/oai_dc/",
    }

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "NationalResearchSearchEngine/1.0 (OAI-PMH Metadata Harvester)"}
        )

    def fetch(
        self,
        endpoint_url: str,
        repository_name: str,
        default_institution: str = "Indian University",
        default_doc_type: str = "PhD Thesis",
        limit: int = 25,
    ) -> list[ResearchDocument]:
        """Harvest public Dublin Core metadata records via OAI-PMH."""
        try:
            resp = self.session.get(
                endpoint_url,
                params={"verb": "ListRecords", "metadataPrefix": "oai_dc"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return self.parse_oai_xml(
                resp.text,
                repository_name=repository_name,
                default_institution=default_institution,
                default_doc_type=default_doc_type,
                limit=limit,
            )
        except Exception as exc:
            logger.warning("OAI-PMH harvest failed for %s: %s", endpoint_url, exc)
            return []

    def parse_oai_xml(
        self,
        xml_text: str,
        repository_name: str,
        default_institution: str = "Indian University",
        default_doc_type: str = "PhD Thesis",
        limit: int = 25,
    ) -> list[ResearchDocument]:
        """Parse an OAI-PMH ListRecords XML payload into ResearchDocument records."""
        root = ET.fromstring(xml_text)
        docs: list[ResearchDocument] = []
        for record in root.findall(".//oai:record", self.NS):
            dc = record.find(".//oai_dc:dc", self.NS)
            if dc is None:
                continue

            def _texts(tag: str) -> list[str]:
                return [
                    el.text.strip()
                    for el in dc.findall(f"dc:{tag}", self.NS)
                    if el.text and el.text.strip()
                ]

            titles = _texts("title")
            descriptions = _texts("description")
            if not titles or not descriptions:
                continue
            title = titles[0]
            abstract = max(descriptions, key=len)
            creators = _texts("creator")
            subjects = _texts("subject")
            dates = _texts("date")
            publishers = _texts("publisher")
            identifiers = _texts("identifier")
            languages = _texts("language")

            year = 2023
            for d in dates:
                digits = "".join(ch for ch in d[:4] if ch.isdigit())
                if len(digits) == 4 and 1950 <= int(digits) <= 2030:
                    year = int(digits)
                    break

            url = next((i for i in identifiers if i.startswith("http")), "")
            doi = next((i for i in identifiers if "10." in i and not i.startswith("http")), "")
            institution = publishers[0] if publishers else default_institution
            subject = normalize_subject(" ".join(subjects), f"{title} {abstract}")
            language = languages[0] if languages else "English"

            doc = ResearchDocument(
                id=compute_doc_id(title, repository_name, doi or None),
                title=title,
                abstract=abstract,
                authors=creators or ["Research Scholar"],
                year=year,
                institution=institution,
                repository=repository_name,
                doc_type=default_doc_type,
                subject=subject,
                keywords=subjects[:6],
                url=url,
                doi=doi,
                language=language,
            )
            if validate_document(doc):
                docs.append(doc)
                if len(docs) >= limit:
                    break
        return docs


def deduplicate_documents(docs: Iterable[ResearchDocument]) -> list[ResearchDocument]:
    """Deduplicate records by normalized title or DOI, keeping richer metadata."""
    seen: dict[str, ResearchDocument] = {}
    for doc in docs:
        key = doc.doi.lower().strip() if doc.doi else " ".join(doc.title.lower().split())
        existing = seen.get(key)
        if existing is None or len(doc.abstract) > len(existing.abstract):
            seen[key] = doc
    return list(seen.values())
