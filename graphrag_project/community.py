from __future__ import annotations

from collections import defaultdict, deque

from graphrag_project.models import Community, GraphEdge, GraphNode


class HierarchicalCommunityDetector:
    def __init__(self, max_leaf_size: int = 12, min_split_size: int = 6, max_depth: int = 3):
        self.max_leaf_size = max_leaf_size
        self.min_split_size = min_split_size
        self.max_depth = max_depth

    def detect(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> list[Community]:
        adjacency = self._build_adjacency(edges)
        root_components = self._connected_components([node.name for node in nodes], adjacency)
        communities: list[Community] = []
        counter = 0

        def walk(member_names: list[str], depth: int, parent_id: str | None = None) -> str:
            nonlocal counter
            community_id = f"community-{counter}"
            counter += 1
            member_set = set(member_names)
            community_edges = [
                edge.edge_id
                for edge in edges
                if edge.source in member_set and edge.target in member_set
            ]
            community = Community(
                community_id=community_id,
                level=depth,
                node_ids=sorted(member_names),
                edge_ids=community_edges,
                parent_id=parent_id,
                child_ids=[],
            )
            communities.append(community)

            should_split = (
                depth < self.max_depth
                and len(member_names) > self.max_leaf_size
                and len(member_names) >= self.min_split_size * 2
            )
            if should_split:
                for child_members in self._split_community(member_names, adjacency):
                    if 0 < len(child_members) < len(member_names):
                        child_id = walk(child_members, depth + 1, community_id)
                        community.child_ids.append(child_id)
            return community_id

        for component in root_components:
            walk(sorted(component), 0, None)

        return communities

    def _build_adjacency(self, edges: list[GraphEdge]) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in edges:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
        return adjacency

    def _connected_components(self, names: list[str], adjacency: dict[str, set[str]]) -> list[list[str]]:
        seen: set[str] = set()
        components: list[list[str]] = []
        for name in names:
            if name in seen:
                continue
            queue = deque([name])
            seen.add(name)
            component: list[str] = []
            while queue:
                current = queue.popleft()
                component.append(current)
                for neighbor in adjacency.get(current, set()):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            components.append(component)
        return components

    def _split_community(self, members: list[str], adjacency: dict[str, set[str]]) -> list[list[str]]:
        if len(members) <= self.max_leaf_size:
            return [members]
        ordered = sorted(
            members,
            key=lambda item: (len(adjacency.get(item, set())), item),
            reverse=True,
        )
        left: list[str] = []
        right: list[str] = []
        left_set: set[str] = set()
        right_set: set[str] = set()
        for member in ordered:
            left_score = sum(1 for neighbor in adjacency.get(member, set()) if neighbor in left_set)
            right_score = sum(1 for neighbor in adjacency.get(member, set()) if neighbor in right_set)
            if len(left) <= len(right):
                target = left if left_score >= right_score else right
            else:
                target = right if right_score >= left_score else left
            target.append(member)
            if target is left:
                left_set.add(member)
            else:
                right_set.add(member)
        if not left or not right:
            midpoint = len(ordered) // 2
            left = ordered[:midpoint]
            right = ordered[midpoint:]
        return [sorted(left), sorted(right)]

