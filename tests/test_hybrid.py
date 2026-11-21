"""
Unit tests for BM25 and Reciprocal Rank Fusion (RRF).
"""

from libs.rag.models import Chunk, ScoredChunk
from libs.rag.hybrid import BM25Index, reciprocal_rank_fusion


def test_bm25_exact_keyword_matching_and_acls():
    chunk1 = Chunk(
        chunk_id="policy:1",
        doc_id="policy",
        chunk_index=1,
        text="All employees must follow error code SEC-402 strictly.",
        raw_text="All employees must follow error code SEC-402 strictly.",
        allowed_groups=["group:engineering"]
    )
    chunk2 = Chunk(
        chunk_id="policy:2",
        doc_id="policy",
        chunk_index=2,
        text="Executive salary details for code SEC-402.",
        raw_text="Executive salary details for code SEC-402.",
        allowed_groups=["group:executives"]
    )

    bm25 = BM25Index()
    bm25.index_chunks([chunk1, chunk2])

    # 1. Search as engineering -> Should only find chunk1, NOT chunk2
    results = bm25.search(query="SEC-402", user_groups=["group:engineering"], top_k=5)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "policy:1"
    assert results[0].retrieval_method == "bm25"


def test_rrf_promotes_consensus_document():
    doc_a = Chunk(chunk_id="doc_a", doc_id="a", chunk_index=0, text="A", raw_text="A", allowed_groups=["all"])
    doc_b = Chunk(chunk_id="doc_b", doc_id="b", chunk_index=0, text="B", raw_text="B", allowed_groups=["all"])
    doc_c = Chunk(chunk_id="doc_c", doc_id="c", chunk_index=0, text="C", raw_text="C", allowed_groups=["all"])

    # Dense Judge: 1. Doc A, 2. Doc B, 3. Doc C
    dense_results = [
        ScoredChunk(chunk=doc_a, score=0.9, retrieval_method="dense"),
        ScoredChunk(chunk=doc_b, score=0.8, retrieval_method="dense"),
        ScoredChunk(chunk=doc_c, score=0.7, retrieval_method="dense"),
    ]

    # Keyword Judge: 1. Doc B, 2. Doc C, 3. Doc A
    sparse_results = [
        ScoredChunk(chunk=doc_b, score=5.0, retrieval_method="bm25"),
        ScoredChunk(chunk=doc_c, score=3.0, retrieval_method="bm25"),
        ScoredChunk(chunk=doc_a, score=1.0, retrieval_method="bm25"),
    ]

    # Fuse them
    fused = reciprocal_rank_fusion(dense_results, sparse_results, k=60, top_k=3)

    # Doc B was rank 2 (dense) + rank 1 (sparse) -> Highest combined score!
    assert fused[0].chunk.chunk_id == "doc_b"
    assert fused[0].retrieval_method == "rrf_hybrid"
