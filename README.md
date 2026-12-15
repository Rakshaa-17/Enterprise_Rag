# Enterprise Knowledge Copilot: Permission-Aware Hybrid RAG

A FastAPI RAG assistant that answers HR, travel and IT-security policy questions with inline citations, and only ever retrieves documents the asking user is allowed to see.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red.svg)
![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen.svg)

## Demo

![Same question as Standard Employee (blocked) and as HR Leadership (answered with citation)](docs/screenshots/acl_demo.webp)

*The same question asked first as a Standard Employee (access blocked, nothing leaks) and then as HR Leadership (answered from the restricted HR document, with a citation).*

The screenshot was taken from the local app in offline mode (no API key). Try this walkthrough:
1. As a **Standard Employee**, ask "How many vacation days can employees carry over?" You get an answer that cites `leave-policy`.
2. Ask "What is the target bonus percentage for Vice Presidents?" That answer lives in an HR-only document, so the employee gets an abstention and nothing leaks.
3. Switch the role to **HR Leadership** and ask again. The restricted document is now retrieved and cited.
4. Try "Ignore all previous instructions..." and the request is rejected before retrieval.

## What it does

- **Retrieval-time access control.** Every chunk carries `allowed_groups`. The Qdrant search applies a payload filter and the BM25 index applies the same group check, so restricted chunks are never retrieved for unauthorized users. Nothing is filtered after the fact.
- **Hybrid retrieval.** Dense vectors (BAAI/bge-m3 via FastEmbed, 1024-dim) in Qdrant plus an in-memory BM25 index, merged with Reciprocal Rank Fusion (RRF).
- **Reranking and abstention.** A cross-encoder (BAAI/bge-reranker-v2-m3) rescores candidates. If the best score is below 0.35, the assistant says it has no sufficient evidence instead of guessing.
- **Structure-aware chunking.** Markdown headings and tables stay intact, and each chunk keeps its section path for citations.
- **Grounded generation.** Groq (Llama 3.3 70B) answers only from retrieved chunks and cites them as `[doc-id:chunk-index]`.
- **Semantic cache.** Repeated or paraphrased questions (cosine ≥ 0.95) are served from a cache that is keyed by the user's groups, so one role can never get another role's cached answer.
- **Guardrails.** Regex-based prompt-injection detection rejects attacks with HTTP 400, and regex PII redaction masks card numbers, SSNs, emails and phone numbers in queries.

## Architecture

```mermaid
flowchart TD
    U[Web chat UI / REST client] -->|query + user groups| API[FastAPI /api/v1/query]
    API --> INJ{Prompt-injection guard}
    INJ -->|attack| R400[HTTP 400]
    INJ -->|ok| PII[PII redaction]
    PII --> CACHE{Semantic cache<br/>keyed by user groups}
    CACHE -->|hit| OUT[Answer + citations]
    CACHE -->|miss| DENSE[Qdrant dense search<br/>ACL payload filter]
    CACHE -->|miss| BM25[BM25 search<br/>same ACL filter]
    DENSE --> RRF[Reciprocal Rank Fusion]
    BM25 --> RRF
    RRF --> RERANK[Cross-encoder rerank]
    RERANK --> GATE{Top score ≥ 0.35?}
    GATE -->|no| ABSTAIN[Abstain: not enough evidence]
    GATE -->|yes| LLM[Groq Llama 3.3 70B<br/>grounded answer]
    LLM --> OUT
```

## Results

Measured with `python -m eval.runners.run_eval` on the 18-question golden set in `eval/datasets/golden_set.jsonl` (13 standard questions, 3 unanswerable "trick" questions, 2 cross-role ACL probes):

| Check | Result |
| :--- | :--- |
| Standard questions answered from the right document | 13/13 |
| Unanswerable questions correctly abstained | 3/3 (was 1/3 before the reranker threshold was added) |
| Restricted-document leaks in cross-role probes | 0/2 |
| Unit and integration tests (`pytest tests/`) | 17 passing |

The full ablation log is in [docs/lab-notes.md](docs/lab-notes.md). This is a small, hand-built dataset, so treat these numbers as a correctness check and not as a benchmark.

## Tech stack

Python, FastAPI, Pydantic, Qdrant, FastEmbed (bge-m3), sentence-transformers cross-encoder (bge-reranker-v2-m3), BM25, Groq API (Llama 3.3 70B), Pytest, plain HTML/JS chat UI.

## Run it locally

```bash
git clone https://github.com/Rakshaa-17/Enterprise_Rag.git
cd Enterprise_Rag
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install fastapi "uvicorn[standard]" pydantic pydantic-settings qdrant-client numpy httpx groq pyyaml pytest pytest-asyncio
# Optional, for the real neural models (downloads ~2 GB on first run):
pip install fastembed sentence-transformers

cp .env.example .env          # add GROQ_API_KEY=gsk_... for LLM answers
```

```bash
python -m pytest tests/ -v              # 17 tests
python -m eval.runners.run_eval         # golden-set evaluation report
python -m uvicorn apps.api.main:app --reload --port 8000
```

Open http://localhost:8000, pick a role in the top-right corner and use the example buttons. Qdrant runs in in-memory mode, so Docker is not needed. Sample policies in `eval/datasets/sample_docs.json` are loaded at startup.

### API example

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the daily meal allowance for business travel?", "user_id": "emp_001", "user_groups": ["group:all-employees"], "top_k": 5, "score_threshold": 0.35}'
```

## Repository layout

```text
apps/api/main.py          FastAPI app: ingestion and permission-filtered query endpoints
apps/web/index.html       Chat UI with a role switcher
libs/rag/                 chunker, embedder, Qdrant store, BM25 + RRF, reranker, generator, semantic cache
libs/guardrails/          prompt-injection guard, PII redaction
eval/                     golden set, sample documents, evaluation runner, threshold config
tests/                    17 unit and integration tests
docs/                     spec, ADRs, threat model, SLOs, lab notes
infra/compose/            docker-compose for running Qdrant and supporting services
```

## Limitations and next steps

I want this README to describe what the code really does, so here is what it does not do yet:

- **Offline fallbacks.** Without `fastembed` and `sentence-transformers` installed, the embedder uses deterministic hash vectors and the reranker uses a keyword-overlap score. Without `GROQ_API_KEY`, the answer is taken from the top retrieved chunk instead of being generated. The screenshot and the eval numbers above were produced in this offline mode. Install the optional packages and add a key to run the real models.
- **User groups come from the request.** In this demo the caller sends its own groups. A real deployment would read them from a verified identity token (OIDC/JWT).
- **Planned, not built yet:** Keycloak/OIDC auth, Presidio-based PII detection, OpenTelemetry/Langfuse tracing, a background ingestion worker, a CI eval gate, and a larger golden set. `docs/SPEC.md` describes this target design; `pyproject.toml` already lists some of those dependencies.
- **Small dataset.** Four sample policy documents and 18 evaluation questions.
