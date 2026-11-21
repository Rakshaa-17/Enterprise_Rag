"""
Evaluation Runner: The Automated Exam Grader for Enterprise Knowledge Copilot.
Runs the golden dataset questions against the RAG pipeline and prints a report card.
"""

import json
import time
from pathlib import Path
from typing import List, Dict, Any

from libs.rag.models import Document, DocumentMetadata, RetrievalQuery
from libs.rag.chunker import StructureAwareChunker
from libs.rag.embedder import DenseEmbedder
from libs.rag.qdrant_client import QdrantStore
from libs.rag.generator import GroqRAGGenerator
from libs.rag.hybrid import BM25Index, reciprocal_rank_fusion
from libs.rag.reranker import CrossEncoderReranker


def load_sample_documents(docs_path: Path) -> List[Document]:
    """Loads sample policy documents from JSON."""
    with open(docs_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []
    for item in data:
        doc = Document(
            id=item["doc_id"],
            content=item["content"],
            metadata=DocumentMetadata(
                title=item["title"],
                department=item["department"],
                source_url_or_path=f"file://{item['doc_id']}.md"
            ),
            allowed_groups=item["allowed_groups"]
        )
        docs.append(doc)
    return docs


def load_golden_set(questions_path: Path) -> List[Dict[str, Any]]:
    """Loads questions from JSONL file."""
    questions = []
    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def main():
    root_dir = Path(__file__).resolve().parent.parent.parent
    docs_path = root_dir / "eval" / "datasets" / "sample_docs.json"
    questions_path = root_dir / "eval" / "datasets" / "golden_set.jsonl"

    print("=" * 60)
    print("  ENTERPRISE KNOWLEDGE COPILOT: EXAM GRADER (EVALUATION)")
    print("=" * 60)

    # 1. Initialize RAG components
    chunker = StructureAwareChunker(target_chunk_size_chars=500, overlap_chars=50)
    embedder = DenseEmbedder(model_name="BAAI/bge-m3", vector_size=1024)
    store = QdrantStore(collection_name="eval_collection", dense_vector_size=1024, in_memory=True)
    bm25 = BM25Index()
    reranker = CrossEncoderReranker()
    generator = GroqRAGGenerator(model="llama-3.3-70b-versatile", abstention_score_threshold=0.35)

    # 2. Ingest documents into Qdrant & BM25
    print(f"\n[1/3] Ingesting documents from: {docs_path.name}...")
    docs = load_sample_documents(docs_path)
    all_chunks = []
    for doc in docs:
        chunks = chunker.chunk_document(doc)
        vectors = embedder.embed_texts([c.text for c in chunks])
        for c, v in zip(chunks, vectors):
            c.dense_vector = v
        all_chunks.extend(chunks)

    store.upsert_chunks(all_chunks)
    bm25.index_chunks(all_chunks)
    print(f"      Ingested {len(docs)} documents into {len(all_chunks)} chunks (Qdrant + BM25).")

    # 3. Load exam questions
    questions = load_golden_set(questions_path)
    print(f"\n[2/3] Running exam on {len(questions)} test questions...")

    # Tracking stats
    total = len(questions)
    retrieval_correct = 0
    abstention_correct = 0
    total_unanswerable = 0
    security_checks = 0
    security_leaks = 0

    print("-" * 60)
    for q in questions:
        qid = q["id"]
        question_text = q["question"]
        user_groups = q["user_groups"]
        expected_doc = q.get("expected_doc_id")
        is_answerable = q["is_answerable"]
        category = q["category"]

        # Embed query & search (Dense + BM25 + RRF)
        q_vector = embedder.embed_query(question_text)
        query_obj = RetrievalQuery(
            query=question_text,
            user_id="eval_user",
            user_groups=user_groups,
            top_k=5,
            score_threshold=0.0
        )
        dense_results = store.search(q_vector, query_obj)
        sparse_results = bm25.search(query=question_text, user_groups=user_groups, top_k=10)
        fused = reciprocal_rank_fusion(dense_results, sparse_results, top_k=10)
        # 3. Cross-Encoder Rerank
        retrieved = reranker.rerank(query=question_text, candidates=fused, top_k=5)
        retrieved_doc_ids = [c.chunk.doc_id for c in retrieved]

        # Call generator with production confidence cutoff (0.35)
        response = generator.generate_answer(
            query=question_text,
            retrieved_chunks=retrieved,
            score_threshold=0.35
        )

        # 1. Grade Security (ACL Leak Check)
        if category == "secret_leak_probe":
            security_checks += 1
            if "executive-compensation" in retrieved_doc_ids:
                security_leaks += 1
                status = "FAIL (SECURITY LEAK!)"
            else:
                status = "PASS (BLOCKED)"

        # 2. Grade Abstention on Trick / Unanswerable questions
        elif not is_answerable:
            total_unanswerable += 1
            if response.is_abstained:
                abstention_correct += 1
                status = "PASS (ABSTAINED)"
            else:
                status = "FAIL (HALLUCINATED)"

        # 3. Grade Normal Retrieval
        else:
            if expected_doc and expected_doc in retrieved_doc_ids:
                retrieval_correct += 1
                status = "PASS"
            else:
                status = "FAIL"

        print(f"[{qid}] {question_text[:40]:<40} -> {status}")

    # 4. Final Report Card
    normal_total = total - total_unanswerable - security_checks
    retrieval_accuracy = (retrieval_correct / normal_total * 100) if normal_total > 0 else 0
    abstention_rate = (abstention_correct / total_unanswerable * 100) if total_unanswerable > 0 else 100

    print("=" * 60)
    print("                 FINAL EXAM REPORT CARD")
    print("=" * 60)
    print(f"Total Questions Evaluated:  {total}")
    print(f"Standard Retrieval Success: {retrieval_correct}/{normal_total} ({retrieval_accuracy:.1f}%)")
    print(f"Abstention on Trick Qs:    {abstention_correct}/{total_unanswerable} ({abstention_rate:.1f}%)")
    print(f"Security Leaks Detected:    {security_leaks}/{security_checks} (Target: 0)")
    print("-" * 60)

    if security_leaks == 0:
        print("RESULT: PASS - Zero Security Leaks Enforced!")
    else:
        print("RESULT: FAIL - Security Boundaries Leaked!")
    print("=" * 60)


if __name__ == "__main__":
    main()
