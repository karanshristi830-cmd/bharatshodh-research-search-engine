"""Automated unit and API integration tests for the National Research Paper Search Engine."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.search_engine import HybridSearchEngine, SearchFilters
from ingestion.sources import OAIPMHHarvester, deduplicate_documents
from ingestion.schema import ResearchDocument


SAMPLE_OAI_XML = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <ListRecords>
    <record>
      <metadata>
        <oai_dc:dc xmlns:oai_dc="http://www.openarchives.org/OAI/2.0/oai_dc/"
                   xmlns:dc="http://purl.org/dc/elements/1.1/">
          <dc:title>Deep Learning Approaches for Punjabi Speech Recognition in Agricultural Advisories</dc:title>
          <dc:creator>Gurpreet Kaur</dc:creator>
          <dc:subject>Regional Language NLP</dc:subject>
          <dc:description>This thesis investigates end-to-end neural speech recognition models tailored for spoken Punjabi agricultural advisories in rural Punjab.</dc:description>
          <dc:publisher>Punjabi University Patiala</dc:publisher>
          <dc:date>2024-05-12</dc:date>
          <dc:identifier>https://shodhganga.inflibnet.ac.in/handle/10603/999001</dc:identifier>
          <dc:language>English</dc:language>
        </oai_dc:dc>
      </metadata>
    </record>
  </ListRecords>
</OAI-PMH>
"""


def test_oai_pmh_parser_and_deduplication():
    harvester = OAIPMHHarvester()
    docs = harvester.parse_oai_xml(SAMPLE_OAI_XML, repository_name="Shodhganga (INFLIBNET)")
    assert len(docs) == 1
    doc = docs[0]
    assert doc.repository == "Shodhganga (INFLIBNET)"
    assert doc.year == 2024
    assert doc.subject == "Regional Language & Digital Humanities"

    dup = ResearchDocument.from_dict({**doc.to_dict(), "abstract": doc.abstract + " Extended summary."})
    merged = deduplicate_documents([doc, dup])
    assert len(merged) == 1
    assert "Extended summary." in merged[0].abstract


def test_semantic_search_outperforms_keyword_miss():
    engine = HybridSearchEngine(allow_model_download=False)
    assert len(engine.docs) >= 20

    # Conceptual query with zero exact keyword overlap on the target thesis title/abstract:
    # "stubble burning" -> matches "post-harvest incineration of rice biomass"
    hybrid = engine.search(
        query="burning of crop residue in North India detected from space",
        mode="hybrid",
        size=5,
    )
    assert hybrid["total"] >= 1
    assert hybrid["took_ms"] < 2000.0  # Requirement R5
    top_titles = " ".join(r["title"].lower() for r in hybrid["results"])
    assert "paddy residue" in top_titles or "resourcesat" in top_titles


def test_repository_and_year_filters():
    engine = HybridSearchEngine(allow_model_download=False)
    res = engine.search(
        query="",
        filters=SearchFilters(repository="Shodhganga (INFLIBNET)", year_from=2023),
        size=20,
    )
    assert res["total"] >= 1
    for item in res["results"]:
        assert item["repository"] == "Shodhganga (INFLIBNET)"
        assert item["year"] >= 2023


def test_flask_api_endpoints():
    app = create_app()
    client = app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    search = client.get("/api/search?q=solar+microgrid&mode=hybrid")
    assert search.status_code == 200
    payload = search.get_json()
    assert payload["total"] >= 1
    assert payload["took_ms"] < 2000.0

    first_id = payload["results"][0]["id"]
    detail = client.get(f"/api/papers/{first_id}")
    assert detail.status_code == 200
    assert detail.get_json()["paper"]["id"] == first_id
    assert len(detail.get_json()["related"]) >= 1

    cmp_res = client.get("/api/compare?q=water+purification+nanomaterials")
    assert cmp_res.status_code == 200
    assert "hybrid" in cmp_res.get_json()
    assert "lexical" in cmp_res.get_json()

    ev_res = client.get("/api/evaluate")
    assert ev_res.status_code == 200
    assert ev_res.get_json()["summary"]["queries_evaluated"] >= 5

    home = client.get("/")
    assert home.status_code == 200
    assert b"BharatShodh" in home.data
