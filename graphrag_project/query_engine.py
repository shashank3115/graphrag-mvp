from __future__ import annotations

import json
from collections import defaultdict

from graphrag_project.models import Community, CommunityAnswer, GraphIndex
from graphrag_project.prompts import MAP_ANSWER_PROMPT, REDUCE_ANSWER_PROMPT
from graphrag_project.utils import estimate_tokens, sentence_split


class QueryEngine:
    def __init__(self, llm_client=None, map_batch_tokens: int = 1400, reduce_context_tokens: int = 1800):
        self.llm_client = llm_client
        self.map_batch_tokens = map_batch_tokens
        self.reduce_context_tokens = reduce_context_tokens

    def answer(self, index: GraphIndex, query: str, community_level: int = 1, response_type: str = "multi-paragraph") -> str:
        target_communities = [community for community in index.communities if community.level == community_level]
        if not target_communities:
            target_communities = [community for community in index.communities if not community.child_ids]
        batches = self._prepare_batches(target_communities)
        partial_answers = [self._map_answer(batch, query) for batch in batches]
        kept = [answer for answer in partial_answers if answer.helpfulness > 0]
        kept.sort(key=lambda item: item.helpfulness, reverse=True)
        return self._reduce_answers(kept, query, response_type)

    def _prepare_batches(self, communities: list[Community]) -> list[list[dict]]:
        summaries = [community.summary or {} for community in communities]
        summaries = sorted(summaries, key=lambda item: item.get("title", ""))
        batches: list[list[dict]] = []
        current: list[dict] = []
        current_tokens = 0
        for summary in summaries:
            summary_tokens = estimate_tokens(json.dumps(summary))
            if current and current_tokens + summary_tokens > self.map_batch_tokens:
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(summary)
            current_tokens += summary_tokens
        if current:
            batches.append(current)
        return batches

    def _map_answer(self, batch: list[dict], query: str) -> CommunityAnswer:
        if self.llm_client is not None:
            response = self.llm_client.complete(
                json.dumps({"query": query, "summaries": batch}),
                system=MAP_ANSWER_PROMPT,
            )
            try:
                parsed = json.loads(response)
                return CommunityAnswer(
                    community_id="batch",
                    answer=parsed.get("answer", ""),
                    helpfulness=int(parsed.get("helpfulness", 0)),
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        answer = self._heuristic_map_answer(batch, query)
        return CommunityAnswer(community_id="batch", answer=answer["answer"], helpfulness=answer["helpfulness"])

    def _heuristic_map_answer(self, batch: list[dict], query: str) -> dict:
        query_terms = {term.lower() for term in query.split() if len(term) > 3}
        matched_points: list[str] = []
        for summary in batch:
            blob = json.dumps(summary).lower()
            overlap = sum(1 for term in query_terms if term in blob)
            if overlap > 0:
                matched_points.append(summary.get("summary", ""))
                for finding in summary.get("findings", [])[:2]:
                    matched_points.append(finding.get("summary", ""))
        if not matched_points:
            broad_query = any(term in query.lower() for term in ("theme", "themes", "trend", "trends", "connect", "overview"))
            if broad_query:
                fallback_points: list[str] = []
                for summary in batch:
                    if summary.get("summary"):
                        fallback_points.append(summary["summary"])
                    for finding in summary.get("findings", [])[:2]:
                        if finding.get("summary"):
                            fallback_points.append(finding["summary"])
                if fallback_points:
                    answer = "\n".join(f"- {point}" for point in fallback_points[:6])
                    return {"answer": answer, "helpfulness": 35}
            return {"answer": "", "helpfulness": 0}
        answer = "\n".join(f"- {point}" for point in matched_points[:6] if point)
        helpfulness = min(100, max(10, len(matched_points) * 12))
        return {"answer": answer, "helpfulness": helpfulness}

    def _reduce_answers(self, answers: list[CommunityAnswer], query: str, response_type: str) -> str:
        if not answers:
            return "I could not find enough relevant community evidence to answer that question."
        selected: list[str] = []
        tokens = 0
        for answer in answers:
            answer_tokens = estimate_tokens(answer.answer)
            if selected and tokens + answer_tokens > self.reduce_context_tokens:
                break
            selected.append(answer.answer)
            tokens += answer_tokens

        if self.llm_client is not None:
            response = self.llm_client.complete(
                json.dumps({"query": query, "partial_answers": selected, "response_type": response_type}),
                system=REDUCE_ANSWER_PROMPT,
            )
            if response.strip():
                return response.strip()

        lines = [line.strip("- ").strip() for block in selected for line in block.splitlines() if line.strip()]
        deduped: list[str] = []
        for line in lines:
            if line and line not in deduped:
                deduped.append(line)
        intro = f"Answering: {query}\n"
        body = "\n".join(f"- {line}" for line in deduped[:10])
        return intro + body
