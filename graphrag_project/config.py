from dataclasses import dataclass, field


@dataclass
class ChunkingConfig:
    chunk_size: int = 600
    chunk_overlap: int = 100


@dataclass
class ExtractionConfig:
    max_gleaning_rounds: int = 2
    entity_types: tuple[str, ...] = (
        "PERSON",
        "ORGANIZATION",
        "LOCATION",
        "EVENT",
        "PRODUCT",
        "CONCEPT",
    )


@dataclass
class CommunityConfig:
    max_leaf_size: int = 12
    min_split_size: int = 6
    max_depth: int = 3


@dataclass
class SummaryConfig:
    max_context_tokens: int = 1600
    max_findings: int = 6


@dataclass
class QueryConfig:
    community_level: int = 1
    map_batch_tokens: int = 1400
    reduce_context_tokens: int = 1800
    response_type: str = "multi-paragraph"
    strict_llm: bool = False


@dataclass
class GraphRAGConfig:
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    community: CommunityConfig = field(default_factory=CommunityConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    query: QueryConfig = field(default_factory=QueryConfig)
