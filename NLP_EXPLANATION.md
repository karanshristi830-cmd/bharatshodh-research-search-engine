# NLP & Semantic Ranking Explanation

## Why Keyword Search Fails for Research Discovery
Traditional repository search (e.g., Shodhganga or library OPACs) uses lexical matching. If a user searches:
> *"farm stubble burning smoke tracked from orbit"*

a relevant thesis titled:
> *"Multi-Temporal Assessment of Post-Harvest Paddy Residue Incineration in the Indo-Gangetic Plains Using Resourcesat-2 LISS-IV and Sentinel-2"*

may contain few or zero exact query words (`stubble`, `burning`, `smoke`, `orbit`), causing keyword-only search to miss or under-rank it.

## How Our NLP Pipeline Solves This
1. **Transformer Representation (`all-MiniLM-L6-v2`)**:
   - Each title, abstract, keyword list, and subject is encoded into a **384-dimensional dense vector** using mean pooling over token embeddings followed by L2 normalization.
   - Natural-language queries are encoded into the same vector space, allowing cosine similarity (`embeddings @ query_vector`) to match semantic concepts (`paddy residue incineration` ↔ `stubble burning`, `Resourcesat-2` ↔ `orbit`).
2. **Hybrid Fusion (Semantic + BM25 + RRF)**:
   - Pure semantic search excels at paraphrased concepts; BM25 excels at exact acronyms/identifiers (`UPI`, `ISRO`, `NavIC`, `DRDO`).
   - `HybridSearchEngine` combines calibrated semantic similarity (`0.65`), saturated BM25 (`raw_bm25 / (raw_bm25 + 6.0)` weighted `0.20`), and Reciprocal Rank Fusion (`0.15`).
3. **Observed Prototype Evaluation**:
   - Across the 6-query conceptual benchmark (`HybridSearchEngine.evaluate_benchmark`), Hybrid search achieved **1.0 MRR** and **0.267 Precision@5** compared to **0.833 MRR** and **0.233 Precision@5** for Keyword-only BM25, at **15.73 ms** query latency.
