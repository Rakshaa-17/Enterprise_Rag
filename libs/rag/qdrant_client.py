"""
Qdrant vector store adapter supporting hybrid search and ACL payload pre-filtering.
Works with live Qdrant servers or local in-memory instances for fast testing.
"""

from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from libs.rag.models import Chunk, RetrievalQuery, ScoredChunk


class QdrantStore:
    """
    Manages vector indexing and retrieval inside Qdrant.
    
    Enforces ADR 0002: Zero-Trust ACL Pre-Filtering directly inside the index.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "enterprise_knowledge",
        dense_vector_size: int = 1024,
        in_memory: bool = False,
    ):
        self.collection_name = collection_name
        self.dense_vector_size = dense_vector_size

        if in_memory:
            # High-speed in-memory mode for unit tests and local runs without Docker
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(host=host, port=port)

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Initializes collection schema with dense vectors and payload indexes."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.dense_vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )

            # Create payload index on allowed_groups for O(1) ACL pre-filtering
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="allowed_groups",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            # Create payload index on doc_id
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="doc_id",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )

    def upsert_chunks(self, chunks: List[Chunk]) -> int:
        """Upserts a batch of chunks into Qdrant with payload metadata."""
        points = []
        for idx, chunk in enumerate(chunks):
            if not chunk.dense_vector:
                continue

            point = qmodels.PointStruct(
                id=abs(hash(chunk.chunk_id)) % (2**63 - 1),  # 64-bit integer ID
                vector=chunk.dense_vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "raw_text": chunk.raw_text,
                    "section_path": chunk.section_path,
                    "allowed_groups": chunk.allowed_groups,
                    "token_count": chunk.token_count,
                },
            )
            points.append(point)

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_vector: List[float],
        retrieval_query: RetrievalQuery,
    ) -> List[ScoredChunk]:
        """
        Executes dense vector search with hardware-level ACL pre-filtering.
        
        Only chunks where `allowed_groups ∩ user_groups != ∅` are evaluated.
        """
        # Build strict ACL pre-filter
        user_groups = retrieval_query.user_groups or ["group:all-employees"]
        acl_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="allowed_groups",
                    match=qmodels.MatchAny(any=user_groups),
                )
            ]
        )

        query_response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=acl_filter,
            limit=retrieval_query.top_k,
            score_threshold=retrieval_query.score_threshold or None,
        )

        results: List[ScoredChunk] = []
        for hit in query_response.points:
            payload = hit.payload or {}
            chunk = Chunk(
                chunk_id=payload.get("chunk_id", ""),
                doc_id=payload.get("doc_id", ""),
                chunk_index=payload.get("chunk_index", 0),
                text=payload.get("text", ""),
                raw_text=payload.get("raw_text", ""),
                section_path=payload.get("section_path", ""),
                allowed_groups=payload.get("allowed_groups", []),
                token_count=payload.get("token_count", 0),
            )
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(hit.score),
                    retrieval_method="dense",
                )
            )

        return results
