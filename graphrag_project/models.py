from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_token: int
    end_token: int


@dataclass
class Entity:
    name: str
    entity_type: str
    description: str
    source_chunk_id: str


@dataclass
class Relationship:
    source: str
    target: str
    description: str
    strength: int
    source_chunk_id: str


@dataclass
class Claim:
    subject: str
    text: str
    source_chunk_id: str


@dataclass
class ExtractionResult:
    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)


@dataclass
class GraphNode:
    node_id: str
    name: str
    entity_type: str
    descriptions: list[str] = field(default_factory=list)
    source_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class GraphEdge:
    edge_id: str
    source: str
    target: str
    descriptions: list[str] = field(default_factory=list)
    weight: int = 1
    source_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class GraphClaim:
    claim_id: str
    subject: str
    text: str
    source_chunk_id: str


@dataclass
class Community:
    community_id: str
    level: int
    node_ids: list[str]
    edge_ids: list[str]
    child_ids: list[str] = field(default_factory=list)
    parent_id: str | None = None
    summary: dict[str, Any] | None = None


@dataclass
class GraphIndex:
    documents: list[Document]
    chunks: list[Chunk]
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    claims: list[GraphClaim]
    communities: list[Community]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": [asdict(item) for item in self.documents],
            "chunks": [asdict(item) for item in self.chunks],
            "nodes": [asdict(item) for item in self.nodes],
            "edges": [asdict(item) for item in self.edges],
            "claims": [asdict(item) for item in self.claims],
            "communities": [asdict(item) for item in self.communities],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GraphIndex":
        return cls(
            documents=[Document(**item) for item in data.get("documents", [])],
            chunks=[Chunk(**item) for item in data.get("chunks", [])],
            nodes=[GraphNode(**item) for item in data.get("nodes", [])],
            edges=[GraphEdge(**item) for item in data.get("edges", [])],
            claims=[GraphClaim(**item) for item in data.get("claims", [])],
            communities=[Community(**item) for item in data.get("communities", [])],
            metadata=data.get("metadata", {}),
        )


@dataclass
class CommunityAnswer:
    community_id: str
    answer: str
    helpfulness: int

