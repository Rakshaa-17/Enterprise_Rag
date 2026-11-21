# ADR 0003: Continuous Golden-Set Evaluation & Pre-Merge CI Gating

## Context
A major operational vulnerability in production GenAI systems is "silent quality regression":
- Changing a chunking strategy (e.g. from 500 to 800 tokens) may improve one query while breaking answers to dozens of others.
- Modifying a system prompt to prevent one edge case may cause hallucinations in general queries.
- Upgrading an embedding model or vector distance metric may cause subtle retrieval rank drift.

Without an automated offline evaluation gate, engineers make prompt and retrieval tweaks blindly, relying on anecdotal testing.

## Decision
We establish a continuous evaluation gate in CI (`.github/workflows/eval-gate.yml`) backed by a version-controlled golden evaluation dataset:
1. **Dataset Structure (`eval/datasets/golden_set.jsonl`):**
   - 150+ curated evaluation items representing distinct query distributions: single-hop (60%), multi-hop (20%), out-of-domain unanswerable (10%), adversarial / ACL boundary probes (10%).
   - Each item specifies: `question`, `user_groups`, `expected_chunk_ids`, `ground_truth_answer`, `is_answerable`.
2. **Automated Metrics Pipeline:**
   - **Retrieval Metrics:** Recall@5, Recall@10, Mean Reciprocal Rank (MRR), Normalized Discounted Cumulative Gain (nDCG@10).
   - **Generation Metrics:** Faithfulness (fact extraction cross-checked with context), Citation Precision/Recall, Abstention Accuracy.
   - **Security Metric:** ACL Leak Rate (must be strictly 0.00%).
3. **CI Gate Enforcement:**
   - Any Pull Request modifying ingestion logic, chunking parameters, prompts, embedding models, or retrieval algorithms runs the automated eval runner against a deterministic fast smoke subset (30 questions) and a nightly full run (150+ questions).
   - If Recall@10 drops by $> 2.0$ points or Faithfulness drops below $0.88$, or if a single ACL boundary is breached, the CI build **fails** and blocks merging.

## Alternatives Considered
- **Online-Only User Feedback (Thumbs Up / Down):** Useful for telemetry, but too late to catch regressions before they reach production.
- **Manual Prompt Inspection:** Unscalable, subjective, and non-reproducible.

## Consequences
- **Positive:** Every architectural improvement is quantitatively validated with hard metrics (producing an ablation table in the project README).
- **Negative:** Running LLM-as-a-judge evaluations in CI consumes API tokens and takes ~3-5 minutes. Mitigated by using an offline synthetic smoke test in CI and full evaluation on scheduled nightly runs.
