"""
Unit tests for StructureAwareChunker.
"""

from libs.rag.chunker import StructureAwareChunker
from libs.rag.models import Document, DocumentMetadata


def test_chunker_inherits_acl_and_metadata():
    chunker = StructureAwareChunker(target_chunk_size_chars=400, overlap_chars=50)
    
    sample_content = """# Company Travel Policy

## Section 1: Overview
Employees travelling for client engagements must submit receipts within 14 business days.
All flights exceeding 6 hours are eligible for business class upgrades upon VP approval.

## Section 2: Expense Limits
| Tier | Daily Per Diem | Lodging Maximum |
| :--- | :--- | :--- |
| Tier 1 (Metro) | $100 | $350 |
| Tier 2 (Standard) | $75 | $220 |

Expenses exceeding limits without prior written authorization will not be reimbursed.
"""

    doc = Document(
        id="travel-policy-2026",
        content=sample_content,
        metadata=DocumentMetadata(
            title="Corporate Travel Guidelines 2026",
            doc_type="policy",
            department="Finance",
            version="2.1",
            source_url_or_path="s3://documents/travel-2026.pdf"
        ),
        allowed_groups=["group:finance", "group:all-employees"]
    )

    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 2, "Should create at least 2 chunks based on size & sections"
    for chunk in chunks:
        # Check ACL inheritance
        assert "group:finance" in chunk.allowed_groups
        assert "group:all-employees" in chunk.allowed_groups
        assert chunk.doc_id == "travel-policy-2026"
        # Check contextual header prefix
        assert "[Doc: Corporate Travel Guidelines 2026" in chunk.text
        assert "Department: Finance" in chunk.text

    # Verify table integrity: table headers and rows should appear together
    table_chunk = next((c for c in chunks if "| Tier |" in c.text), None)
    assert table_chunk is not None, "Table must be captured in chunk"
    assert "Tier 1 (Metro)" in table_chunk.text
    assert "Tier 2 (Standard)" in table_chunk.text
