"""
Unit tests for GroqRAGGenerator and Citation verification.
"""

from libs.rag.generator import GroqRAGGenerator
from libs.rag.models import Chunk, ScoredChunk


def test_generator_abstains_when_no_chunks():
    generator = GroqRAGGenerator()
    response = generator.generate_answer(
        query="What is the remote work policy?",
        retrieved_chunks=[]
    )
    assert response.is_abstained is True
    assert "No relevant documentation was found" in response.answer


def test_generator_abstains_on_low_confidence():
    generator = GroqRAGGenerator(abstention_score_threshold=0.35)
    
    weak_chunk = ScoredChunk(
        chunk=Chunk(
            chunk_id="doc#0",
            doc_id="doc",
            chunk_index=0,
            text="Irrelevant snippet",
            raw_text="Irrelevant snippet",
            allowed_groups=["group:all"]
        ),
        score=0.20,  # Below 0.35 cutoff!
        retrieval_method="dense"
    )

    response = generator.generate_answer(
        query="What is the severance package?",
        retrieved_chunks=[weak_chunk]
    )
    assert response.is_abstained is True
    assert "do not contain sufficient evidence" in response.answer


def test_citation_extraction():
    generator = GroqRAGGenerator()
    
    chunk = ScoredChunk(
        chunk=Chunk(
            chunk_id="travel-policy:1",
            doc_id="travel-policy",
            chunk_index=1,
            text="Daily meal per diem is capped at $75 per day.",
            raw_text="Daily meal per diem is capped at $75 per day.",
            section_path="Section 2: Meals",
            allowed_groups=["group:all"]
        ),
        score=0.88,
        retrieval_method="dense"
    )

    sample_answer = "The daily per diem for meals is capped at $75 [travel-policy:1]."
    citations = generator._extract_citations(sample_answer, [chunk])

    assert len(citations) == 1
    assert citations[0].doc_id == "travel-policy"
    assert citations[0].section_path == "Section 2: Meals"
