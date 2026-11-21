"""
FastAPI application for Enterprise Knowledge Copilot.
Exposes ingestion and permission-filtered query endpoints.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict, Any, List, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from libs.rag.models import (
    Document,
    DocumentMetadata,
    RetrievalQuery,
    RAGResponse,
)
from libs.rag.chunker import StructureAwareChunker
from libs.rag.embedder import DenseEmbedder
from libs.rag.qdrant_client import QdrantStore
from libs.rag.hybrid import BM25Index, reciprocal_rank_fusion
from libs.rag.reranker import CrossEncoderReranker
from libs.rag.generator import GroqRAGGenerator
from libs.rag.cache import SemanticCache
from libs.guardrails.pii import PIIScrubber
from libs.guardrails.injection import InjectionGuard


# Global service container
class ServiceContainer:
    chunker: StructureAwareChunker
    embedder: DenseEmbedder
    store: QdrantStore
    bm25: BM25Index
    reranker: CrossEncoderReranker
    generator: GroqRAGGenerator
    cache: SemanticCache
    pii: PIIScrubber
    injection: InjectionGuard
    all_chunks: List[Any] = []

services = ServiceContainer()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle."""
    # Initialize components
    services.chunker = StructureAwareChunker(target_chunk_size_chars=1500, overlap_chars=200)
    services.embedder = DenseEmbedder(model_name="BAAI/bge-m3", vector_size=1024)
    services.store = QdrantStore(
        collection_name="enterprise_knowledge",
        dense_vector_size=1024,
        in_memory=True
    )
    services.bm25 = BM25Index()
    services.reranker = CrossEncoderReranker()
    services.generator = GroqRAGGenerator(model="llama-3.3-70b-versatile")
    services.cache = SemanticCache(similarity_threshold=0.95)
    services.pii = PIIScrubber()
    services.injection = InjectionGuard()
    services.all_chunks = []

    # Auto-seed sample policies on startup so knowledge base is never empty
    sample_docs_path = Path(__file__).resolve().parent.parent.parent / "eval" / "datasets" / "sample_docs.json"
    if sample_docs_path.exists():
        import json
        with open(sample_docs_path, "r", encoding="utf-8") as f:
            docs_data = json.load(f)
        for d in docs_data:
            doc_obj = Document(
                id=d["doc_id"],
                content=d["content"],
                metadata=DocumentMetadata(
                    title=d["title"],
                    department=d["department"],
                    source_url_or_path=f"file://{d['doc_id']}.md"
                ),
                allowed_groups=d["allowed_groups"]
            )
            chunks = services.chunker.chunk_document(doc_obj)
            vectors = services.embedder.embed_texts([c.text for c in chunks])
            for c, v in zip(chunks, vectors):
                c.dense_vector = v
            services.store.upsert_chunks(chunks)
            services.all_chunks.extend(chunks)
        services.bm25.index_chunks(services.all_chunks)
    services.all_chunks = []

    # Auto-seed sample policies on startup so knowledge base is never empty
    sample_docs_path = Path(__file__).resolve().parent.parent.parent / "eval" / "datasets" / "sample_docs.json"
    if sample_docs_path.exists():
        import json
        with open(sample_docs_path, "r", encoding="utf-8") as f:
            docs_data = json.load(f)
        for d in docs_data:
            doc_obj = Document(
                id=d["doc_id"],
                content=d["content"],
                metadata=DocumentMetadata(
                    title=d["title"],
                    department=d["department"],
                    source_url_or_path=f"file://{d['doc_id']}.md"
                ),
                allowed_groups=d["allowed_groups"]
            )
            chunks = services.chunker.chunk_document(doc_obj)
            vectors = services.embedder.embed_texts([c.text for c in chunks])
            for c, v in zip(chunks, vectors):
                c.dense_vector = v
            services.store.upsert_chunks(chunks)
            services.all_chunks.extend(chunks)
        services.bm25.index_chunks(services.all_chunks)
    yield


app = FastAPI(
    title="Enterprise Knowledge Copilot API",
    description="Permission-aware, measured RAG platform powered by Groq & Qdrant",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    """Payload for document ingestion."""
    doc_id: str
    title: str
    department: str = "general"
    content: str
    allowed_groups: List[str] = Field(
        default_factory=lambda: ["group:all-employees"],
        description="ACL groups permitted to access this document"
    )


class IngestResponse(BaseModel):
    doc_id: str
    chunks_created: int
    status: str = "indexed"


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serves the interactive web chat interface."""
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>Enterprise Knowledge Copilot API is running</h1>")


@app.get("/healthz")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy", "service": "enterprise-knowledge-copilot"}


@app.post("/api/v1/documents/ingest", response_model=IngestResponse)
async def ingest_document(payload: IngestRequest) -> IngestResponse:
    """
    Ingests and indexes a document:
    1. Parses document into structured entity.
    2. Runs structure-aware chunking (preserving tables & headers).
    3. Generates dense embeddings.
    4. Upserts chunks into Qdrant with payload ACL tags.
    """
    doc = Document(
        id=payload.doc_id,
        content=payload.content,
        metadata=DocumentMetadata(
            title=payload.title,
            department=payload.department,
            source_url_or_path=f"manual://{payload.doc_id}"
        ),
        allowed_groups=payload.allowed_groups
    )

    # Chunk document
    chunks = services.chunker.chunk_document(doc)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document content produced 0 chunks.")

    # Embed chunks
    texts_to_embed = [c.text for c in chunks]
    vectors = services.embedder.embed_texts(texts_to_embed)
    for c, vec in zip(chunks, vectors):
        c.dense_vector = vec

    # Upsert into Qdrant & BM25
    indexed_count = services.store.upsert_chunks(chunks)
    services.all_chunks.extend(chunks)
    services.bm25.index_chunks(services.all_chunks)

    return IngestResponse(
        doc_id=doc.id,
        chunks_created=indexed_count,
        status="indexed"
    )


@app.post("/api/v1/query", response_model=RAGResponse)
async def query_knowledge(
    query_data: RetrievalQuery,
    x_user_groups: Optional[str] = Header(default=None, description="Comma-separated user ACL groups")
) -> RAGResponse:
    """
    Enterprise query pipeline:
    1. Extracts and validates caller ACL groups.
    2. Embeds question.
    3. Executes Qdrant search with hardware-level payload ACL pre-filtering.
    4. Evaluates evidence and generates grounded answer with Groq (or abstains).
    """
    # 1. Injection Guard: Reject prompt injections
    is_safe, injection_reason = services.injection.validate_query(query_data.query)
    if not is_safe:
        raise HTTPException(status_code=400, detail=injection_reason)

    # 2. PII Guard: Scrub sensitive credit cards, SSNs, emails
    sanitized_query, _ = services.pii.scrub(query_data.query)
    query_data.query = sanitized_query

    # Parse user groups from header if provided (simulating OIDC JWT claims)
    if x_user_groups:
        groups = [g.strip() for g in x_user_groups.split(",") if g.strip()]
        query_data.user_groups = list(set(query_data.user_groups + groups))

    if not query_data.user_groups:
        query_data.user_groups = ["group:all-employees"]

    # 1. Embed query
    query_vector = services.embedder.embed_query(query_data.query)

    # 2. Check Semantic Cache (sub-millisecond instant hit!)
    cached_response = services.cache.get(
        query=query_data.query,
        query_vector=query_vector,
        user_groups=query_data.user_groups
    )
    if cached_response:
        return cached_response

    # 3. Retrieve authorized chunks (Dense + BM25 + RRF)
    raw_query_obj = RetrievalQuery(
        query=query_data.query,
        user_id=query_data.user_id,
        user_groups=query_data.user_groups,
        top_k=query_data.top_k * 2,
        score_threshold=0.0
    )
    dense_results = services.store.search(
        query_vector=query_vector,
        retrieval_query=raw_query_obj
    )
    sparse_results = services.bm25.search(
        query=query_data.query,
        user_groups=query_data.user_groups,
        top_k=query_data.top_k * 2
    )
    fused_results = reciprocal_rank_fusion(dense_results, sparse_results, top_k=query_data.top_k * 2)

    # 4. Neural Cross-Encoder Rerank
    retrieved_chunks = services.reranker.rerank(
        query=query_data.query,
        candidates=fused_results,
        top_k=query_data.top_k
    )

    # 5. Generate cited answer via Groq
    response = await services.generator.agenerate_answer(
        query=query_data.query,
        retrieved_chunks=retrieved_chunks,
        score_threshold=query_data.score_threshold,
    )

    # 5. Store in Semantic Cache for future callers (ONLY cache positive grounded answers!)
    if not response.is_abstained:
        services.cache.set(
            query=query_data.query,
            query_vector=query_vector,
            user_groups=query_data.user_groups,
            response=response
        )

    return response
