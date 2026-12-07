# National Research Paper Search Engine (BharatShodh)

**A Semantic, NLP-Driven Discovery Platform for Indian Research Repositories**  
Course: **CAP205 — Next Gen Computing Project I** (School of Computer Applications, Lovely Professional University)  
Team: **Shristi, Bhumika, Navjot Singh** · Supervisor: **Dr. Ramandeep Kaur**

---

## Architecture Overview

1. **Multi-Repository Ingestion (`ingestion/`)**
   - Aggregates publicly accessible metadata and abstracts across **Shodhganga (INFLIBNET)**, **CSIR-NIScPR NOPR**, **IISc ePrints**, **ISRO Digital Archive**, **DRDO DESIDOC**, **ICMR**, **IIT/NIT Institutional Index**, and **OpenAlex India**.
   - Includes a standards-compliant **OAI-PMH Dublin Core** XML harvester (`OAIPMHHarvester`) and **OpenAlex Indian-institution** REST harvester (`OpenAlexIndiaHarvester`) with automatic deduplication and subject normalization.

2. **NLP Semantic Embeddings (`backend/embeddings.py`)**
   - Supports HuggingFace Transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim mean-pooled L2-normalized vectors via `transformers` + `torch`) with disk-cached embeddings (`data/embeddings_cache.npz`).
   - Automatically falls back to an instant offline **TF-IDF + TruncatedSVD (LSA) + Domain Concept Bridge** semantic embedder if no local transformer cache is present.

3. **Elasticsearch + Hybrid Retrieval Pipeline (`backend/search_engine.py`, `elasticsearch/`)**
   - Combines **Dense Vector Cosine Similarity** with **Field-Weighted Okapi BM25** via **Reciprocal Rank Fusion (RRF)** (`hybrid`, `semantic`, and `lexical` modes).
   - Includes `elasticsearch/mappings.json` (`dense_vector` + `academic_english` analyzer + keyword facets) and `docker-compose.yml` for optional live Elasticsearch 8 integration (`ELASTICSEARCH_URL=http://127.0.0.1:9200`).

4. **Python Flask API & React 18 UI (`backend/app.py`, `backend/static/`, `frontend/`)**
   - REST API endpoints: `/api/health`, `/api/stats`, `/api/search`, `/api/compare`, `/api/papers/<id>`, `/api/evaluate`, `/api/ingest`.
   - Built-in React 18 interface served directly at `http://127.0.0.1:8000` (with zero Node.js runtime dependency), plus standard Vite + React source project under `frontend/`.

---

## Quick Start

```powershell
# 1. Start the backend API + React UI
C:\Users\Shristi\anaconda3\python.exe -m backend.app
```

Open **http://127.0.0.1:8000** in your browser.

### Optional Commands

```powershell
# Run automated unit & API tests
C:\Users\Shristi\anaconda3\python.exe -m pytest -v

# Pre-compute transformer embeddings (one-time download)
C:\Users\Shristi\anaconda3\python.exe scripts/build_embeddings.py

# Harvest additional Indian research papers from OpenAlex
C:\Users\Shristi\anaconda3\python.exe -m ingestion.ingest --source openalex --query "quantum computing India" --limit 15

# Optional: Start Elasticsearch 8 via Docker and index corpus
docker compose up -d
C:\Users\Shristi\anaconda3\python.exe scripts/index_elasticsearch.py
```
