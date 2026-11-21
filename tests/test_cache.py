"""
Unit tests for Semantic Cache.
"""

from libs.rag.cache import SemanticCache
from libs.rag.models import RAGResponse


def test_semantic_cache_hit_and_security_isolation():
    cache = SemanticCache(similarity_threshold=0.95)

    cached_response = RAGResponse(
        query="What is the meal allowance?",
        answer="Meal allowance is $75 per day.",
        is_abstained=False,
        latency_ms=350.0,
        model_used="llama-3.3-70b-versatile",
        cost_usd=0.000045,
        tokens_prompt=50,
        tokens_completion=10
    )

    base_vector = [1.0, 0.0, 0.0]
    cache.set(
        query="What is the meal allowance?",
        query_vector=base_vector,
        user_groups=["group:engineering"],
        response=cached_response
    )

    # 1. Nearly identical vector (cosine similarity = 0.999) -> CACHE HIT!
    similar_vector = [0.999, 0.001, 0.0]
    result = cache.get(
        query="What is the food per diem?",
        query_vector=similar_vector,
        user_groups=["group:engineering"]
    )
    assert result is not None
    assert result.answer == "Meal allowance is $75 per day."
    assert result.cost_usd == 0.0  # Zero cost!
    assert result.latency_ms == 1.0  # Instant!

    # 2. Security Check: User from HR asks same question -> CACHE MISS (Must not share cache across roles!)
    hr_result = cache.get(
        query="What is the food per diem?",
        query_vector=similar_vector,
        user_groups=["group:hr"]
    )
    assert hr_result is None  # Different permissions = Fresh check required!
