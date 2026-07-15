from __future__ import annotations

import json

from graphrag_project.models import GraphIndex
from graphrag_project.utils import ensure_parent_dir


def save_index(index: GraphIndex, output_path: str) -> None:
    ensure_parent_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(index.to_dict(), handle, indent=2, ensure_ascii=True)


def load_index(index_path: str) -> GraphIndex:
    with open(index_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return GraphIndex.from_dict(data)

