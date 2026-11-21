"""
Unit tests for CrossEncoderReranker.
"""

from libs.rag.models import Chunk, ScoredChunk
from libs.rag.reranker import CrossEncoderReranker


def test_reranker_scores_relevant_high_and_irrelevant_low():
    reranker = CrossEncoderReranker()

    travel_chunk = Chunk(
        chunk_id="travel:1",
        doc_id="travel",
        chunk_index=1,
        text="Employees receive a daily meal allowance of $75 per day.",
        raw_text="Employees receive a daily meal allowance of $75 per day.",
        allowed_groups=["all"]
    )

    scored_chunk = ScoredChunk(chunk=travel_chunk, score=0.016, retrieval_method="rrf")

    # 1. Relevant Question -> Score should be HIGH (> 0.60)
    relevant_res = reranker.rerank(
        query="What is the daily meal allowance?",
        candidates=[scored_chunk],
        top_k=1
    )
    assert len(relevant_res) == 1
    assert relevant_res[0].score >= 0.60
    assert relevant_res[0].retrieval_method == "cross_encoder"

    # 2. Irrelevant Trick Question -> Score should be LOW (< 0.20)
    irrelevant_res = reranker.rerank(
        query="Can I bring my pet monkey to work?",
        candidates=[scored_chunk],
        top_k=1
    )
    assert len(irrelevant_res) == 1
    assert irrelevant_res[0].score <= 0.20
