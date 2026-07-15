from __future__ import annotations

from graphrag_project.chunking import chunk_documents
from graphrag_project.community import HierarchicalCommunityDetector
from graphrag_project.config import GraphRAGConfig
from graphrag_project.extraction import build_extractor
from graphrag_project.graph_builder import GraphBuilder
from graphrag_project.ingest import load_documents
from graphrag_project.models import GraphIndex
from graphrag_project.query_engine import QueryEngine
from graphrag_project.summarization import CommunitySummarizer


class GraphRAGPipeline:
    def __init__(self, config: GraphRAGConfig, llm_client=None):
        self.config = config
        self.llm_client = llm_client

    def index_directory(self, input_dir: str) -> GraphIndex:
        documents = load_documents(input_dir)
        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunking.chunk_size,
            overlap=self.config.chunking.chunk_overlap,
        )
        extractor = build_extractor(self.llm_client, strict=self.config.query.strict_llm)
        extraction_results = [
            extractor.extract(chunk, max_gleaning_rounds=self.config.extraction.max_gleaning_rounds)
            for chunk in chunks
        ]

        graph_builder = GraphBuilder()
        nodes, edges, claims = graph_builder.build(extraction_results)

        detector = HierarchicalCommunityDetector(
            max_leaf_size=self.config.community.max_leaf_size,
            min_split_size=self.config.community.min_split_size,
            max_depth=self.config.community.max_depth,
        )
        communities = detector.detect(nodes, edges)

        summarizer = CommunitySummarizer(
            llm_client=self.llm_client,
            max_context_tokens=self.config.summary.max_context_tokens,
            max_findings=self.config.summary.max_findings,
        )
        communities = summarizer.summarize_all(communities, nodes, edges, claims)

        return GraphIndex(
            documents=documents,
            chunks=chunks,
            nodes=nodes,
            edges=edges,
            claims=claims,
            communities=communities,
            metadata={
                "chunk_size": self.config.chunking.chunk_size,
                "chunk_overlap": self.config.chunking.chunk_overlap,
                "llm_enabled": self.llm_client is not None,
            },
        )

    def answer(self, index: GraphIndex, query: str) -> str:
        engine = QueryEngine(
            llm_client=self.llm_client,
            map_batch_tokens=self.config.query.map_batch_tokens,
            reduce_context_tokens=self.config.query.reduce_context_tokens,
        )
        return engine.answer(
            index=index,
            query=query,
            community_level=self.config.query.community_level,
            response_type=self.config.query.response_type,
        )
