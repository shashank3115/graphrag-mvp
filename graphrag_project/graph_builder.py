from __future__ import annotations

from collections import defaultdict

from graphrag_project.models import (
    ExtractionResult,
    GraphClaim,
    GraphEdge,
    GraphNode,
)
from graphrag_project.utils import normalize_whitespace, slugify


class GraphBuilder:
    def build(
        self,
        extraction_results: list[ExtractionResult],
    ) -> tuple[list[GraphNode], list[GraphEdge], list[GraphClaim]]:
        nodes_by_name: dict[str, GraphNode] = {}
        edge_map: dict[tuple[str, str], GraphEdge] = {}
        claims: list[GraphClaim] = []

        for result in extraction_results:
            for entity in result.entities:
                canonical = entity.name.strip()
                node = nodes_by_name.get(canonical)
                if node is None:
                    node = GraphNode(
                        node_id=f"node-{slugify(canonical)}",
                        name=canonical,
                        entity_type=entity.entity_type,
                        descriptions=[],
                        source_chunk_ids=[],
                    )
                    nodes_by_name[canonical] = node
                if entity.description:
                    node.descriptions.append(entity.description)
                if entity.source_chunk_id not in node.source_chunk_ids:
                    node.source_chunk_ids.append(entity.source_chunk_id)

            for relationship in result.relationships:
                source = relationship.source.strip()
                target = relationship.target.strip()
                if source == target:
                    continue
                if source not in nodes_by_name:
                    nodes_by_name[source] = GraphNode(
                        node_id=f"node-{slugify(source)}",
                        name=source,
                        entity_type="CONCEPT",
                        descriptions=[],
                        source_chunk_ids=[relationship.source_chunk_id],
                    )
                if target not in nodes_by_name:
                    nodes_by_name[target] = GraphNode(
                        node_id=f"node-{slugify(target)}",
                        name=target,
                        entity_type="CONCEPT",
                        descriptions=[],
                        source_chunk_ids=[relationship.source_chunk_id],
                    )

                ordered = tuple(sorted((source, target)))
                edge = edge_map.get(ordered)
                if edge is None:
                    edge = GraphEdge(
                        edge_id=f"edge-{slugify(ordered[0])}-{slugify(ordered[1])}",
                        source=ordered[0],
                        target=ordered[1],
                        descriptions=[],
                        weight=0,
                        source_chunk_ids=[],
                    )
                    edge_map[ordered] = edge
                edge.weight += max(1, relationship.strength)
                if relationship.description:
                    edge.descriptions.append(relationship.description)
                if relationship.source_chunk_id not in edge.source_chunk_ids:
                    edge.source_chunk_ids.append(relationship.source_chunk_id)

            for claim in result.claims:
                claims.append(
                    GraphClaim(
                        claim_id=f"claim-{len(claims)}",
                        subject=claim.subject.strip(),
                        text=normalize_whitespace(claim.text),
                        source_chunk_id=claim.source_chunk_id,
                    )
                )

        return list(nodes_by_name.values()), list(edge_map.values()), claims

