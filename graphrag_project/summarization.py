from __future__ import annotations

import json

from graphrag_project.models import Community, GraphClaim, GraphEdge, GraphNode
from graphrag_project.prompts import COMMUNITY_SUMMARY_PROMPT
from graphrag_project.utils import estimate_tokens, sentence_split


class CommunitySummarizer:
    def __init__(self, llm_client=None, max_context_tokens: int = 1600, max_findings: int = 6):
        self.llm_client = llm_client
        self.max_context_tokens = max_context_tokens
        self.max_findings = max_findings

    def summarize_all(
        self,
        communities: list[Community],
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        claims: list[GraphClaim],
    ) -> list[Community]:
        node_map = {node.name: node for node in nodes}
        edge_map = {edge.edge_id: edge for edge in edges}
        claims_by_subject: dict[str, list[GraphClaim]] = {}
        for claim in claims:
            claims_by_subject.setdefault(claim.subject, []).append(claim)

        communities_by_id = {community.community_id: community for community in communities}
        for community in sorted(communities, key=lambda item: item.level, reverse=True):
            child_summaries = [
                communities_by_id[child_id].summary
                for child_id in community.child_ids
                if communities_by_id[child_id].summary
            ]
            community.summary = self._summarize_one(
                community=community,
                node_map=node_map,
                edge_map=edge_map,
                claims_by_subject=claims_by_subject,
                child_summaries=child_summaries,
            )
        return communities

    def _summarize_one(
        self,
        community: Community,
        node_map: dict[str, GraphNode],
        edge_map: dict[str, GraphEdge],
        claims_by_subject: dict[str, list[GraphClaim]],
        child_summaries: list[dict],
    ) -> dict:
        context = self._assemble_context(community, node_map, edge_map, claims_by_subject, child_summaries)
        if self.llm_client is not None:
            response = self.llm_client.complete(json.dumps(context), system=COMMUNITY_SUMMARY_PROMPT)
            try:
                parsed = json.loads(response)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return self._heuristic_summary(community, context)

    def _assemble_context(
        self,
        community: Community,
        node_map: dict[str, GraphNode],
        edge_map: dict[str, GraphEdge],
        claims_by_subject: dict[str, list[GraphClaim]],
        child_summaries: list[dict],
    ) -> dict:
        rows: list[dict] = []
        budget = 0

        prioritized_edges = sorted(
            (edge_map[edge_id] for edge_id in community.edge_ids if edge_id in edge_map),
            key=lambda edge: edge.weight,
            reverse=True,
        )
        for edge in prioritized_edges:
            source_node = node_map.get(edge.source)
            target_node = node_map.get(edge.target)
            row = {
                "edge": {"source": edge.source, "target": edge.target, "weight": edge.weight},
                "source_description": (source_node.descriptions[:1] if source_node else []),
                "target_description": (target_node.descriptions[:1] if target_node else []),
                "edge_description": edge.descriptions[:1],
                "claims": [claim.text for claim in claims_by_subject.get(edge.source, [])[:2]]
                + [claim.text for claim in claims_by_subject.get(edge.target, [])[:2]],
            }
            row_tokens = estimate_tokens(json.dumps(row))
            if budget + row_tokens > self.max_context_tokens:
                break
            rows.append(row)
            budget += row_tokens

        if not rows:
            for node_name in community.node_ids:
                node = node_map.get(node_name)
                if node is None:
                    continue
                row = {
                    "node": {"name": node.name, "entity_type": node.entity_type},
                    "description": node.descriptions[:2],
                    "claims": [claim.text for claim in claims_by_subject.get(node.name, [])[:3]],
                }
                row_tokens = estimate_tokens(json.dumps(row))
                if budget + row_tokens > self.max_context_tokens:
                    break
                rows.append(row)
                budget += row_tokens

        if child_summaries and budget < self.max_context_tokens:
            for child_summary in sorted(child_summaries, key=lambda item: estimate_tokens(json.dumps(item))):
                row_tokens = estimate_tokens(json.dumps(child_summary))
                if budget + row_tokens > self.max_context_tokens:
                    break
                rows.append({"child_summary": child_summary})
                budget += row_tokens

        return {"community_id": community.community_id, "level": community.level, "rows": rows}

    def _heuristic_summary(self, community: Community, context: dict) -> dict:
        entities: list[str] = []
        observations: list[str] = []
        for row in context.get("rows", []):
            edge = row.get("edge")
            if edge:
                entities.extend([edge["source"], edge["target"]])
                if row.get("edge_description"):
                    observations.append(row["edge_description"][0])
            child = row.get("child_summary")
            if child and child.get("summary"):
                observations.append(child["summary"])
        unique_entities = []
        for entity in entities:
            if entity not in unique_entities:
                unique_entities.append(entity)
        findings = []
        for text in observations[: self.max_findings]:
            findings.append(
                {
                    "summary": sentence_split(text)[0][:120] if sentence_split(text) else text[:120],
                    "explanation": text,
                }
            )
        if not findings:
            for row in context.get("rows", [])[: self.max_findings]:
                if row.get("node"):
                    name = row["node"]["name"]
                    description = " ".join(row.get("description", []) + row.get("claims", [])) or f"{name} appears in this community."
                    findings.append({"summary": name, "explanation": description})
        title = ", ".join(unique_entities[:3]) if unique_entities else community.community_id
        summary = (
            f"Community {community.community_id} at level {community.level} centers on "
            f"{', '.join(unique_entities[:5])}."
            if unique_entities
            else f"Community {community.community_id} contains loosely connected corpus concepts."
        )
        return {
            "title": title,
            "summary": summary,
            "rating": float(min(10, max(1, len(unique_entities) / 2))),
            "rating_explanation": "Higher ratings indicate denser or more information-rich communities.",
            "findings": findings,
        }
