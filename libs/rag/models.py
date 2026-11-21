"""
Core domain models for Enterprise Knowledge Copilot.
All schemas are strictly typed with Pydantic v2.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata associated with an ingested document."""
    title: str = Field(..., description="Document title or filename")
    doc_type: str = Field("policy", description="Type: policy, regulation, runbook, contract")
    department: str = Field("general", description="Owning business unit: HR, IT, Legal, Finance")
    version: str = Field("1.0", description="Document version string")
    source_url_or_path: str = Field(..., description="Original storage URI or file path")
    created_at: Optional[str] = None


class Document(BaseModel):
    """Raw or parsed document entity before chunking."""
    id: str = Field(..., description="Unique document identifier (UUID or deterministic hash)")
    content: str = Field(..., description="Full text or structured markdown content")
    metadata: DocumentMetadata
    allowed_groups: List[str] = Field(
        default_factory=lambda: ["group:all-employees"],
        description="List of user groups / roles permitted to view this document"
    )


class Chunk(BaseModel):
    """
    A discrete chunk derived from a Document, ready for embedding and indexing.
    Preserves structural context (headings, section paths) in the payload.
    """
    chunk_id: str = Field(..., description="Unique chunk UUID: doc_id#chunk_idx")
    doc_id: str = Field(..., description="Parent document ID")
    chunk_index: int = Field(..., description="Sequential index within parent document")
    text: str = Field(..., description="Chunk content including contextual header")
    raw_text: str = Field(..., description="Raw chunk body without the header")
    section_path: str = Field("", description="Breadcrumb path, e.g. 'Section 4 > Password Rules'")
    page_number: Optional[int] = Field(None, description="Source page number in original PDF")
    allowed_groups: List[str] = Field(
        ...,
        description="Inherited ACL groups. Used for strict pre-filtering inside vector index"
    )
    token_count: int = Field(0, description="Number of tokens in chunk")
    dense_vector: Optional[List[float]] = Field(None, description="Dense embedding vector")
    sparse_vector: Optional[Dict[int, float]] = Field(None, description="Sparse vector (token_id: weight)")


class RetrievalQuery(BaseModel):
    """Inbound retrieval query with caller security context."""
    query: str = Field(..., min_length=2, max_length=1000, description="User question")
    user_id: str = Field(..., description="Authenticated user ID")
    user_groups: List[str] = Field(
        default_factory=list,
        description="Verified user groups extracted from OIDC JWT token"
    )
    top_k: int = Field(10, ge=1, le=50, description="Number of candidates to retrieve")
    score_threshold: float = Field(0.0, ge=0.0, le=1.0, description="Minimum relevance cutoff")


class ScoredChunk(BaseModel):
    """Chunk enriched with similarity / reranker score."""
    chunk: Chunk
    score: float = Field(..., description="Similarity or cross-encoder relevance score")
    retrieval_method: str = Field("dense", description="Source: dense, sparse, rrf, reranked")


class Citation(BaseModel):
    """Verified source citation for grounded generation."""
    doc_id: str
    doc_title: str
    section_path: str
    page_number: Optional[int]
    quote: str = Field(..., description="Exact snippet supporting the claim")


class RAGResponse(BaseModel):
    """Final answer returned to client with audit and economics metadata."""
    query: str
    answer: str
    is_abstained: bool = Field(
        False,
        description="True if confidence was below threshold or no permitted docs found"
    )
    citations: List[Citation] = Field(default_factory=list)
    latency_ms: float = Field(..., description="Total end-to-end request latency in milliseconds")
    model_used: str
    cost_usd: Optional[float] = Field(None, description="Calculated API cost based on token usage")
    tokens_prompt: int = 0
    tokens_completion: int = 0
