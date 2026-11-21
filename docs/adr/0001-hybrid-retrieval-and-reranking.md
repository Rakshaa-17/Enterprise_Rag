# ADR 0001: Hybrid Retrieval (Dense + Sparse) with Cross-Encoder Reranking

## Context
Standard naive RAG pipelines rely solely on bi-encoder dense embeddings (e.g. OpenAI `text-embedding-3-small` or standard BERT vectors). In enterprise policy, legal, and compliance documents, dense-only retrieval frequently fails when:
1. Queries require exact keyword matches (e.g., policy clause numbers like "Section 14(a)(iii)", error codes, specific acronyms like "SEBI-LODR-2024"). Dense models often map novel codes or specific numeric identifiers into nearby generic semantic space.
2. Long documents have dense semantic overlaps across multiple sections, but only one paragraph contains the specific regulatory phrasing.

## Decision
We implement a two-stage hybrid retrieval architecture:
1. **Stage 1 (Hybrid First-Pass Candidate Generation):**
   - **Dense Retrieval:** BGE-M3 (1024-dim dense embeddings) capturing conceptual and semantic intent.
   - **Sparse Retrieval:** BGE-M3 lexical weights / BM25 capturing exact nomenclature, codes, and names.
   - **Fusion:** Reciprocal Rank Fusion (RRF) with constant $k=60$ merges the top 50 dense and top 50 sparse candidates into a consolidated top 30 candidate pool.
2. **Stage 2 (Cross-Encoder Neural Reranking):**
   - The top 30 fused chunks and user query are jointly evaluated via `BAAI/bge-reranker-v2-m3`. Unlike bi-encoders which encode query and document independently, cross-encoders compute cross-attention across every query token and document token, capturing fine-grained relevance nuance.
   - Chunks scoring below an abstention threshold ($\tau = 0.35$) are discarded.

## Alternatives Considered
- **Dense-Only Vector Search:** Lower latency (no rerank stage), but suffers ~15-20% drop in Recall@10 on keyword-heavy compliance documents.
- **Reranking 100+ Chunks:** High latency cost (adds > 2.5s p95 latency on CPU/standard GPU). Reranking top 30 achieves 98% of the retrieval quality gain within < 250ms reranking latency.

## Consequences
- **Positive:** Dramatic increase in Recall@5 and Recall@10; robust handling of both conceptual questions and specific clause queries.
- **Negative:** Increased query-time compute and dependency on a reranker model service. Mitigated by bounding rerank candidate size to 30.
