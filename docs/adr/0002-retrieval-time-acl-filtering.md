# ADR 0002: Vector Payload Pre-Filtering for Zero-Leakage Access Control (ACL)

## Context
In an enterprise environment, documents have strict access boundaries (e.g., HR executive compensation policies, confidential legal filings, engineering infrastructure runbooks).
A common architectural anti-pattern in naive RAG implementations is **Post-Retrieval Filtering**:
1. Retrieve top-K chunks globally.
2. Filter out chunks the user does not have permission to view.
3. Pass remaining chunks to the LLM.

**Why Post-Retrieval Filtering Fails:**
- **Recall Collapse:** If the top-10 chunks are all from a confidential document that the user is not permitted to see, all 10 are filtered out, leaving 0 chunks even if the user has legitimate access to an answer in rank 11–20.
- **Timing & Privacy Leakage:** Attackers can infer the existence of confidential documents via response latency or pagination discrepancies.
- **Prompt Injection Leaks:** If the authorization check happens inside the prompt (e.g., asking the LLM "Only show information if user is HR"), it is completely vulnerable to prompt injection jailbreaks (OWASP LLM01, LLM02).

## Decision
We enforce **Retrieval-Time Pre-Filtering** directly inside the Qdrant vector database engine:
1. Every chunk ingested into Qdrant is stamped with payload metadata: `allowed_groups: list[str]` (e.g. `["group:hr-exec", "role:admin"]`).
2. An index of type `keyword` is created on `allowed_groups` in Qdrant.
3. When a user sends a query, their authenticated JWT token is validated at the FastAPI gateway, extracting their verified user groups (e.g. `["group:engineering", "group:all-employees"]`).
4. The Qdrant query executes a hardware-accelerated payload filter during HNSW index traversal:
   ```json
   {
     "filter": {
       "must": [
         {
           "key": "allowed_groups",
           "match": {
             "any": ["group:engineering", "group:all-employees"]
           }
         }
       ]
     }
   }
   ```
5. Qdrant traverses the graph considering *only* permitted vector nodes.

## Alternatives Considered
- **Separate Vector Collection per User / Group:** Causes collection sprawl, huge memory overhead, and complicated multi-group queries.
- **Post-Query ACL Filtering:** Unacceptable recall degradation and security risk.

## Consequences
- **Positive:** Zero ACL leakage. Guaranteed that any chunk retrieved is strictly authorized. True Top-K candidate count is preserved.
- **Negative:** Vector queries without index optimization can have slight latency overhead if payload index is missing. Mitigated by defining explicit payload schema indexes on collection setup.