# Technical Specification: Enterprise Knowledge Copilot

**Version:** 1.0.0  
**Status:** DRAFT / IN REVIEW  
**Author:** AI Engineering Team  
**Target Roles:** Senior AI Engineer / GenAI Platform Engineer / Applied AI  

---

## 1. Executive Summary & Objective

The **Enterprise Knowledge Copilot** is a production-grade, permission-aware Retrieval-Augmented Generation (RAG) platform. It allows enterprise employees to query internal policy, compliance, regulatory, and technical documents with guaranteed exact-source citations, strictly enforcing granular Access Control Lists (ACLs) at the vector search layer.

Unlike tutorial RAG prototypes, this platform enforces:
1. **Zero-Trust Access Control:** Multi-tenant ACL filtering executed directly inside vector store payload indexes (`Filter` during search, not post-query filtering).
2. **Production Retrieval Quality:** Hybrid dense (BGE-M3) + sparse (BM25/SPLADE) retrieval fused via Reciprocal Rank Fusion (RRF), followed by cross-encoder neural reranking.
3. **Calibrated Abstention:** Guarded refusal ("The provided documents do not contain sufficient evidence to answer this question") when evidence confidence falls below calibrated thresholds.
4. **End-to-End Observability:** Distributed OpenTelemetry tracing with Langfuse and Prometheus metrics capturing per-stage latency, token economics, and model costs.
5. **Continuous Evaluation Gate:** Pre-merge CI eval harness (150+ golden question dataset) asserting Retrieval Recall@10, Generation Faithfulness, Citation Precision, and 0% ACL leakage.

---

## 2. System Architecture

```
                       ┌──────────────────────────────────────────────┐
                       │          Client Layer (Web UI / API)         │
                       └──────────────────────┬───────────────────────┘
                                              │ JWT (OIDC Bearer)
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   FastAPI API Gateway                                       │
│  - OIDC Validation (Keycloak) -> Extract User Groups/Roles                                 │
│  - Rate Limiting & Token Quotas (Redis Token Bucket)                                        │
│  - Request Guardrails: PII Redaction (Presidio) & Injection Classification                  │
└──────────────────┬───────────────────────────────────────────────────┬──────────────────────┘
                   │ Ingestion Trigger                                 │ Query Trigger
                   ▼                                                   ▼
┌───────────────────────────────────────┐   ┌─────────────────────────────────────────────────┐
│        Ingestion Pipeline             │   │             Query & Retrieval Graph             │
│  - Document Intake (PDF, DOCX, HTML)  │   │  1. Query Pre-processing & Hypothetical Rewrite │
│  - Layout & Table Parsing (Docling)   │   │  2. Hybrid Retrieval (Qdrant Dense + Sparse)    │
│  - Semantic Hierarchy Chunking        │   │     * Injected ACL Filter: `groups ∩ doc_acls`  │
│  - Dense & Sparse Embedding (BGE-M3)  │   │  3. Reciprocal Rank Fusion (RRF)                │
│  - Delta Hashing & Versioning         │   │  4. Cross-Encoder Reranker (bge-reranker-v2-m3) │
│  - Vector Upsert with ACL Payload     │   │  5. Context Construction & Citation Grounding   │
└──────────────────┬────────────────────┘   │  6. Generation (LiteLLM -> Claude / GPT-4o)     │
                   │                        │  7. Guardrails Out: Citation & Fact Verifier    │
                   ▼                        └────────────────────────┬────────────────────────┘
┌───────────────────────────────────────┐                            │
│           Storage Layer               │                            ▼
│  - Qdrant: Dense + Sparse Vectors     │   ┌─────────────────────────────────────────────────┐
│  - PostgreSQL: ACLs, Audit, Metadata  │   │            Observability & Evaluation           │
│  - Redis: Semantic Cache & Rate Limit │   │  - OpenTelemetry Tracing -> Langfuse            │
│  - MinIO (S3): Raw Document Store     │   │  - Prometheus / Grafana System Metrics          │
└───────────────────────────────────────┘   │  - CI Eval Gate: RAGAS + Custom Test Harness    │
                                            └─────────────────────────────────────────────────┘
```

---

## 3. Core Subsystems

### 3.1 Document Ingestion & Parsing
- **Engine:** `Docling` (with fallback to `PyMuPDF`).
- **Capabilities:** Extracts hierarchical document structure (H1, H2, H3), detects document headers/footers, and retains tabular structures as Markdown or HTML representations inside chunk metadata.
- **Chunking Strategy:** Structure-aware semantic chunking (chunk size: 512–800 tokens, overlap: 100 tokens), preserving parent section titles in chunk header prefixes:
  ```
  [Document: IT_Security_Policy_v2.pdf | Section: Section 4.2 Password Requirements | Version: 2.1 | ACL: [engineering, it-admin]]
  ...chunk text...
  ```
- **Deduplication:** SHA-256 content hashing at document and chunk level to prevent duplicate embedding compute on document revisions.

### 3.2 Dual Embedding & Hybrid Vector Storage
- **Embedding Model:** `BAAI/bge-m3` generating:
  - 1024-dimensional dense vectors (semantic similarity).
  - Lexical sparse vectors (exact term match, token importance).
- **Vector Database:** `Qdrant`.
- **Payload Indexing:**
  - `doc_id`: `keyword`
  - `version`: `integer`
  - `allowed_groups`: `keyword[]` (indexed for instant filter execution)
  - `section_path`: `text`

### 3.3 Access Control Enforcement (Zero-Leakage Security)
- Every user JWT contains claims: `sub`, `roles`, and `groups` (e.g., `["engineering", "us-employees"]`).
- During vector retrieval, the query MUST inject a deterministic filter:
  ```json
  {
    "filter": {
      "must": [
        {
          "key": "allowed_groups",
          "match": {
            "any": ["engineering", "us-employees", "public"]
          }
        }
      ]
    }
  }
  ```
- **Invariant:** Unauthorized chunks are physically excluded from distance calculation inside Qdrant. No unauthorized text ever enters the LLM prompt context window.

### 3.4 Hybrid Fusion & Reranking Pipeline
1. **Dense Retrieval:** Top-K=50 candidates from Qdrant via cosine distance.
2. **Sparse Retrieval:** Top-K=50 candidates from Qdrant via sparse dot product / BM25.
3. **Reciprocal Rank Fusion (RRF):**
   $$RRF\_Score(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{60 + rank_m(d)}$$
4. **Cross-Encoder Reranking:** Top 30 candidates are passed through `bge-reranker-v2-m3` to produce a unified relevance score.
5. **Abstention Cutoff:** If the top-1 reranked score $< \tau_{abstain}$ (e.g. 0.35), bypass LLM generation and immediately return:
   > *"No relevant policy or documentation found matching your access permissions."*

### 3.5 Generation & Citation Grounding
- **Prompt Architecture:** Strict context grounding instruction. Retrieved chunks are passed with unique bracketed tags `[Doc-ID:Chunk-Index]`.
- **Constraint:** The model is prohibited from making any claim not directly backed by an inline citation `[Doc-ID:Chunk-Index]`.
- **Citation Post-Verifier:** A lightweight deterministic parser checks whether every citation in the response exists in the retrieved context and actually supports the claim sentence.

---

## 4. Evaluation & CI Gate Framework

### 4.1 Golden Evaluation Dataset
- **Volume:** 150 curated QA pairs (expanded to 300 in production).
  - 60% Single-hop factual questions (direct answer in 1 chunk).
  - 20% Multi-hop synthesis questions (requires aggregating 2+ chunks).
  - 10% Unanswerable questions (out of domain, must abstain).
  - 10% Adversarial ACL negative tests (probe documents the simulated user does NOT have permission to see).

### 4.2 Metrics & Pass/Fail Thresholds
| Metric | Minimum Target | Target (Polished) | Failure Action in CI |
| :--- | :--- | :--- | :--- |
| **Retrieval Recall@10** | $\ge 0.85$ | $\ge 0.92$ | Block PR if drops $> 2.0\%$ |
| **Generation Faithfulness** | $\ge 0.88$ | $\ge 0.94$ | Block PR if drops $> 2.0\%$ |
| **Citation Precision** | $\ge 0.90$ | $\ge 0.95$ | Block PR if drops $> 3.0\%$ |
| **Abstention Accuracy** | $\ge 0.95$ | $\ge 0.98$ | Block PR if false positive $> 5\%$ |
| **ACL Leak Rate** | **0.00%** | **0.00%** | **Immediate hard failure (0 tolerance)** |

---

## 5. Technology Stack Summary

| Component | Choice | Reason |
| :--- | :--- | :--- |
| Runtime & Language | Python 3.12 + FastAPI + Pydantic v2 | High async concurrency, typed schemas |
| Package Manager | `uv` | 10-100x faster dependency resolution |
| Vector Store | Qdrant | Native hybrid (dense + sparse), high-perf payload filtering |
| Embeddings | BAAI/bge-m3 | SOTA dense + sparse representation, multilingual |
| Reranker | BAAI/bge-reranker-v2-m3 | High-precision cross-encoder |
| LLM Gateway | LiteLLM | Multi-model fallback (OpenAI, Anthropic, local vLLM/Ollama) |
| Relational Storage | PostgreSQL (asyncpg / SQLAlchemy 2) | Document metadata, audit logs, user groups |
| Cache & Queuing | Redis | Semantic caching, rate limits, async background jobs |
| Document Parsing | Docling / PyMuPDF | Structural markdown and table layout preservation |
| Observability | OpenTelemetry + Langfuse + Prometheus | Full distributed tracing, token accounting, SLOs |
| Containerization | Docker Compose + Helm Charts | Reproducible local dev and Kubernetes deploy |

---

## 6. Implementation Milestones

- **Milestone 1 (Vertical Slice):** Repo skeleton, Compose stack, Docling ingestion, naive vector search, Langfuse tracing, naive baseline.
- **Milestone 2 (Eval Harness & Hybrid Rerank):** Golden dataset, automated evaluation runner, hybrid dense+sparse retrieval, cross-encoder reranker, ablation table.
- **Milestone 3 (Security & Permissions):** Keycloak OIDC integration, Qdrant payload-level ACL filtering, Presidio PII redaction, prompt injection guardrail, citation verifier, abstention logic.
- **Milestone 4 (Platform Polish & Scaling):** Delta deduplication, Redis semantic cache, Prometheus/Grafana dashboards, CI eval gate workflow.
- **Milestone 5 (Production Readiness):** Helm charts, k6 load testing, failure drills (vector store down, reranker timeout), architecture documentation & runbooks.
