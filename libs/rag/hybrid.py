"""
Hybrid Search & Reciprocal Rank Fusion (RRF).
Combines Dense Semantic Search (Vectors) with Sparse Keyword Search (BM25).
Enforces ADR 0001.
"""

import math
import re
from collections import Counter
from typing import List, Dict, Set
from libs.rag.models import Chunk, ScoredChunk, RetrievalQuery


class BM25Index:
    """
    Lightweight, fast in-memory BM25 index for keyword search.
    Enforces per-user ACL permissions during search.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: List[Chunk] = []
        self.doc_len: List[int] = []
        self.avg_dl: float = 0.0
        self.doc_freqs: Dict[str, int] = Counter()
        self.idf: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        """Simple lowercase word tokenizer."""
        return re.findall(r"\b\w+\b", text.lower())

    def index_chunks(self, chunks: List[Chunk]) -> None:
        """Builds BM25 index over a list of chunks."""
        self.chunks = chunks
        self.doc_len = []
        self.doc_freqs = Counter()

        for chunk in chunks:
            tokens = self._tokenize(chunk.text)
            self.doc_len.append(len(tokens))
            unique_tokens = set(tokens)
            for t in unique_tokens:
                self.doc_freqs[t] += 1

        n_docs = len(chunks)
        self.avg_dl = sum(self.doc_len) / n_docs if n_docs > 0 else 0.0

        # Calculate IDF (Inverse Document Frequency)
        self.idf = {}
        for term, freq in self.doc_freqs.items():
            # Standard Lucene-style BM25 IDF formula
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def search(
        self,
        query: str,
        user_groups: List[str],
        top_k: int = 10
    ) -> List[ScoredChunk]:
        """
        Executes BM25 keyword search, strictly filtering out chunks
        that the user is not permitted to see.
        """
        query_tokens = self._tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        user_group_set = set(user_groups)
        scores: List[tuple[int, float]] = []

        for idx, chunk in enumerate(self.chunks):
            # ACL Security Check: user must have at least one matching group
            if not any(g in user_group_set for g in chunk.allowed_groups):
                continue

            chunk_tokens = self._tokenize(chunk.text)
            token_counts = Counter(chunk_tokens)
            dl = self.doc_len[idx]

            chunk_score = 0.0
            for qt in query_tokens:
                if qt not in token_counts:
                    continue
                tf = token_counts[qt]
                idf = self.idf.get(qt, 0.0)
                # BM25 core equation
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                chunk_score += idf * (numerator / denominator)

            if chunk_score > 0.0:
                scores.append((idx, chunk_score))

        # Sort descending by score
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:top_k]:
            results.append(
                ScoredChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    retrieval_method="bm25"
                )
            )
        return results


def reciprocal_rank_fusion(
    dense_results: List[ScoredChunk],
    sparse_results: List[ScoredChunk],
    k: int = 60,
    top_k: int = 10,
) -> List[ScoredChunk]:
    """
    Combines two ranked candidate lists using Reciprocal Rank Fusion (RRF).
    
    Formula: Score(doc) = 1 / (60 + rank_dense) + 1 / (60 + rank_sparse)
    """
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Chunk] = {}

    # Score Dense results by rank position
    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.chunk_id
        chunk_map[cid] = item.chunk
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))

    # Score Sparse (BM25) results by rank position
    for rank, item in enumerate(sparse_results, start=1):
        cid = item.chunk.chunk_id
        chunk_map[cid] = item.chunk
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))

    # Sort merged candidates by combined RRF score
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    fused_results: List[ScoredChunk] = []
    for cid, score in sorted_items[:top_k]:
        fused_results.append(
            ScoredChunk(
                chunk=chunk_map[cid],
                score=score,
                retrieval_method="rrf_hybrid"
            )
        )

    return fused_results
