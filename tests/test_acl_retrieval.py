"""
Unit tests validating zero ACL leakage during vector search.
"""

from libs.rag.models import Chunk, RetrievalQuery
from libs.rag.qdrant_client import QdrantStore


def test_qdrant_acl_enforcement_blocks_unauthorized_chunks():
    # Setup in-memory Qdrant instance
    store = QdrantStore(
        collection_name="test_acl_collection",
        dense_vector_size=4,
        in_memory=True
    )

    # 1. Ingest an Executive HR Confidential Chunk
    hr_confidential_chunk = Chunk(
        chunk_id="hr-doc#0",
        doc_id="hr-doc",
        chunk_index=0,
        text="Executive bonus structure: VPs receive 40% target incentive bonus.",
        raw_text="Executive bonus structure: VPs receive 40% target incentive bonus.",
        section_path="Compensation > Executive",
        allowed_groups=["group:hr-leadership", "role:admin"],
        token_count=12,
        dense_vector=[0.1, 0.9, 0.1, 0.1]
    )

    # 2. Ingest a General Employee Policy Chunk
    general_policy_chunk = Chunk(
        chunk_id="general-doc#0",
        doc_id="general-doc",
        chunk_index=0,
        text="Standard vacation allowance is 20 days per calendar year.",
        raw_text="Standard vacation allowance is 20 days per calendar year.",
        section_path="Benefits > Annual Leave",
        allowed_groups=["group:all-employees"],
        token_count=10,
        dense_vector=[0.1, 0.85, 0.1, 0.1]  # Vector very close to the HR one!
    )

    store.upsert_chunks([hr_confidential_chunk, general_policy_chunk])

    # 3. Simulate Query from a Standard Employee (NO HR access)
    query_vector = [0.1, 0.89, 0.1, 0.1]
    employee_query = RetrievalQuery(
        query="What is the executive bonus?",
        user_id="user_123",
        user_groups=["group:all-employees", "group:engineering"],
        top_k=10
    )

    results = store.search(query_vector=query_vector, retrieval_query=employee_query)

    # ASSERTION 1: Zero leakage! The HR confidential chunk must NOT be in the results
    assert len(results) == 1
    assert results[0].chunk.doc_id == "general-doc"
    assert "Executive bonus" not in results[0].chunk.text

    # 4. Simulate Query from an HR Leader (HAS HR access)
    hr_query = RetrievalQuery(
        query="What is the executive bonus?",
        user_id="hr_leader_99",
        user_groups=["group:all-employees", "group:hr-leadership"],
        top_k=10
    )

    hr_results = store.search(query_vector=query_vector, retrieval_query=hr_query)

    # ASSERTION 2: Authorized user gets both chunks
    assert len(hr_results) == 2
    assert any(r.chunk.doc_id == "hr-doc" for r in hr_results)
