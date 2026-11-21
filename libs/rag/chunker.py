"""
Structure-aware semantic chunker for enterprise documents.
Preserves headings, section paths, and table boundaries.
Injects contextual document headers into each chunk.
"""

import re
from typing import List
from libs.rag.models import Chunk, Document


class StructureAwareChunker:
    """
    Splits markdown / structured document text into semantically cohesive chunks.
    
    Key Features:
    1. Tracks current hierarchical section (H1, H2, H3 breadcrumbs).
    2. Respects Markdown table boundaries (avoids splitting a table row mid-way).
    3. Context Injection: Prepends document title and section breadcrumb to the chunk text
       so bi-encoder embeddings retain topical orientation.
    """

    def __init__(self, target_chunk_size_chars: int = 1500, overlap_chars: int = 200):
        self.target_chunk_size = target_chunk_size_chars
        self.overlap = overlap_chars
        # Regex to detect Markdown headings
        self.heading_pattern = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Splits a Document into a list of typed Chunks."""
        lines = doc.content.splitlines(keepends=True)
        chunks: List[Chunk] = []

        current_section = "Introduction"
        current_buffer: List[str] = []
        current_len = 0
        chunk_idx = 0
        in_table = False

        for line in lines:
            stripped = line.strip()

            # Track Markdown tables
            if stripped.startswith("|") and stripped.endswith("|"):
                in_table = True
            elif in_table and not stripped.startswith("|"):
                in_table = False

            # Check if this line is a heading
            heading_match = self.heading_pattern.match(stripped)
            if heading_match and not in_table:
                # Update current section breadcrumb
                heading_level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                current_section = f"H{heading_level}: {heading_text}"

                # If current buffer is substantial, flush it as a chunk on section boundary
                if current_len >= self.target_chunk_size * 0.6:
                    raw_body = "".join(current_buffer).strip()
                    if raw_body:
                        chunks.append(
                            self._build_chunk(doc, raw_body, current_section, chunk_idx)
                        )
                        chunk_idx += 1
                        current_buffer = []
                        current_len = 0

            current_buffer.append(line)
            current_len += len(line)

            # Flush when buffer exceeds target size (unless in middle of table)
            if current_len >= self.target_chunk_size and not in_table:
                raw_body = "".join(current_buffer).strip()
                if raw_body:
                    chunks.append(
                        self._build_chunk(doc, raw_body, current_section, chunk_idx)
                    )
                    chunk_idx += 1

                # Keep a small overlap from the end of the buffer
                overlap_text = "".join(current_buffer)[-self.overlap:]
                current_buffer = [overlap_text] if overlap_text.strip() else []
                current_len = sum(len(l) for l in current_buffer)

        # Flush any remaining text in buffer
        if current_buffer:
            raw_body = "".join(current_buffer).strip()
            if raw_body:
                chunks.append(
                    self._build_chunk(doc, raw_body, current_section, chunk_idx)
                )

        return chunks

    def _build_chunk(
        self,
        doc: Document,
        raw_body: str,
        section_path: str,
        chunk_idx: int
    ) -> Chunk:
        """Helper to create a typed Chunk with contextual header prefix."""
        # Contextual prefix for embedding precision
        context_header = (
            f"[Doc: {doc.metadata.title} | Section: {section_path} | "
            f"Department: {doc.metadata.department}]\n"
        )
        full_text = f"{context_header}\n{raw_body}"
        approx_tokens = len(full_text.split())

        return Chunk(
            chunk_id=f"{doc.id}#{chunk_idx}",
            doc_id=doc.id,
            chunk_index=chunk_idx,
            text=full_text,
            raw_text=raw_body,
            section_path=section_path,
            allowed_groups=doc.allowed_groups,
            token_count=approx_tokens,
        )
