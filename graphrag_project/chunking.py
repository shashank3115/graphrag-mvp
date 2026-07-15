from __future__ import annotations

from graphrag_project.models import Chunk, Document
from graphrag_project.utils import estimate_tokens


def _word_windows(words: list[str], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - overlap)
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        windows.append((start, end))
        if end >= len(words):
            break
        start += step
    return windows


def chunk_documents(documents: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        words = document.text.split()
        for index, (start, end) in enumerate(_word_windows(words, chunk_size, overlap)):
            chunk_text = " ".join(words[start:end]).strip()
            if not chunk_text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-chunk-{index}",
                    doc_id=document.doc_id,
                    text=chunk_text,
                    start_token=start,
                    end_token=start + estimate_tokens(chunk_text),
                )
            )
    return chunks

