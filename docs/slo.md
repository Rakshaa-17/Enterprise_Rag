# Service Level Objectives (SLOs) & Production Runbook

## 1. Target Service Level Objectives (SLOs)

| Metric | Target | Measurement Window | Action on Violation |
| :--- | :--- | :--- | :--- |
| **API Availability** | $\ge 99.9\%$ | 30 days rolling | Alert PagerDuty / SRE on-call |
| **P95 Total Response Latency** | $\le 4.0\text{ s}$ | 5-minute rolling window | Scale FastAPI workers / check LLM upstream |
| **Time-to-First-Token (TTFT)** | $\le 1.2\text{ s}$ | 5-minute rolling window | Inspect SSE streaming buffer / network |
| **P95 Retrieval Latency (Qdrant)** | $\le 150\text{ ms}$ | 1-minute rolling window | Check Qdrant payload index memory / CPU |
| **P95 Reranker Latency** | $\le 350\text{ ms}$ | 1-minute rolling window | Fallback to un-reranked RRF results |
| **ACL Leak Rate** | **0.00%** | Continuous | Immediate automated incident declaration & traffic cutoff |
| **Abstention Accuracy** | $\ge 95.0\%$ | Daily golden-set replay | Review threshold $\tau$ calibration |

---

## 2. Failure Drills & Graceful Degradation Strategies

### Failure Scenario 1: Cross-Encoder Reranker Service Degraded / Slow
- **Detection:** Reranker span latency $> 500\text{ ms}$ or returns HTTP 5xx / timeout.
- **Graceful Degradation:**
  - Fast-circuit breaker trips.
  - Query graph skips cross-encoder reranking and serves the top-K directly from Reciprocal Rank Fusion (RRF).
  - API response attaches a header/metadata warning: `degraded_retrieval: true` for auditability.

### Failure Scenario 2: Upstream LLM Provider Outage (e.g. OpenAI / Anthropic 503)
- **Detection:** LiteLLM receives consecutive 5xx or rate limit exceptions.
- **Graceful Degradation:**
  - Automatic fallback chain configured in LiteLLM: Primary (`Claude 3.5 Sonnet` / `GPT-4o`) $\to$ Secondary (`Gemini 1.5 Pro`) $\to$ Tertiary (Local self-hosted `vLLM` / `Ollama`).

### Failure Scenario 3: Qdrant Vector Store Ingestion Lag or High CPU
- **Detection:** Ingestion queue backlog in Redis exceeding 100 documents.
- **Graceful Degradation:**
  - Backpressure applied at ingestion endpoint (HTTP 429 Retry-After).
  - Search queries remain prioritized over write/upsert operations.
