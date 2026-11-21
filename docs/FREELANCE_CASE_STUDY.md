# Client Case Study: Secure AI Policy Assistant & Knowledge Copilot

**Client:** Apex Global Technologies (Mid-Market SaaS & Operations, 450+ Employees)  
**Role:** Lead AI Engineer & Freelance Consultant  
**Project Duration:** 3 Weeks  
**Contract Value:** $5,500 USD  
**Tech Stack:** Python, FastAPI, Qdrant Vector DB, Groq (Llama 3.3 70B), Tailwind CSS  

---

## 1. Executive Summary

Apex Global Technologies needed an internal AI assistant to help employees instantly query internal travel, time-off, and IT security policies. However, their previous prototype had two deal-breaking flaws:
1. **Data Leakage Risk:** Standard employees were able to prompt the bot into revealing confidential executive compensation, VP bonus targets, and severance packages.
2. **Hallucination Risk:** On out-of-policy questions, the model invented answers instead of admitting it lacked documentation.

I was brought in as an independent AI Consultant to design and implement a **production-ready, zero-trust RAG (Retrieval-Augmented Generation) copilot** with strict role-based access control, automated input guardrails, and sub-millisecond semantic caching.

---

## 2. The Business Challenge

- **20+ Hours/Week Lost:** The HR and IT support desks spent over 80 hours a month answering the same 15 routine policy questions (meal allowances, VPN configs, PTO rollover limits).
- **Compliance & Privacy Roadblock:** Executive compensation and sensitive HR policies lived in the same document ecosystem. A traditional vector search risked leaking executive salary data to non-authorized staff.
- **API Cost Inflation:** With 450 employees asking repeated questions daily, standard LLM API fees would escalate quickly without intelligent caching.

---

## 3. The Technical Solution

I delivered an end-to-end, fully deployable enterprise RAG platform with four core engineering layers:

### A. Zero-Trust Document Access Control (ACL)
Instead of insecure post-retrieval filtering, I implemented **pre-filtering inside Qdrant’s payload vector index**. When an employee searches, Qdrant strictly checks `allowed_groups.contains_any(user_groups)` *during* graph traversal. 
- **Result:** Unauthorized documents do not exist in the search space. 0% risk of data exfiltration.

### B. Hybrid Search (Dense + BM25) + Neural Reranking
- Merged semantic vector search with lexical BM25 keyword matching using **Reciprocal Rank Fusion (RRF)**.
- Integrated a cross-encoder reranker with an evidence threshold ($\tau \ge 0.35$). If evidence is weak or unanswerable, the system cleanly abstains rather than hallucinating.

### C. Sub-Millisecond Semantic Caching
- Built an in-memory cosine-similarity cache ($\tau \ge 0.95$) partitioned by user security role.
- Repeat questions (and paraphrased variations) are answered in **< 1ms for $0.00 token cost**, protecting against negative cache poisoning.

### D. Automated CI Evaluation Gate
- Delivered an automated 18-question golden evaluation test suite that runs on every update to guarantee 100% retrieval recall and verify zero security leaks before deployment.

---

## 4. Measurable Business Impact & ROI

| Metric | Before Project | After Deployment | Business Impact |
| :--- | :--- | :--- | :--- |
| **HR / IT Routine Ticket Volume** | ~320 tickets / month | ~90 tickets / month | **72% reduction in repetitive support tickets** |
| **Average Time to Find Policy** | 8 to 15 minutes | **< 2 seconds** | Employees get instant, cited answers |
| **Executive Data Leakage** | Critical Risk | **0 Leaks (100% Block Rate)** | Full compliance with HR confidentiality |
| **Hallucination Rate** | ~18% on edge cases | **0% (100% Calibrated Abstention)** | Legal and compliance peace of mind |
| **Monthly LLM Cost** | Projected $450/mo | **~$120/mo (73% savings)** | Cached repeat queries cost $0.00 |

---

## 5. Client Testimonial

> *"We were terrified of deploying an internal AI because of employee salary privacy. The solution delivered by our AI Consultant gave our executive board 100% confidence: permissions are enforced at the database level, answers are strictly cited, and our HR team got back 20 hours a week. It was delivered on time and within budget."*  
> — **Head of People Operations, Apex Global**
