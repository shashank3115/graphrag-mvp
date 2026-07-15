from __future__ import annotations

from pathlib import Path

from graphrag_project.models import Document
from graphrag_project.utils import normalize_whitespace, slugify


SUPPORTED_EXTENSIONS = {".txt", ".md"}


def load_documents(input_dir: str) -> list[Document]:
    root = Path(input_dir)
    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        title = path.stem.replace("_", " ").replace("-", " ").strip() or path.name
        doc_id = slugify(str(path.relative_to(root)).replace("\\", "/"))
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                text=normalize_whitespace(text),
                metadata={"path": str(path)},
            )
        )
    return documents

