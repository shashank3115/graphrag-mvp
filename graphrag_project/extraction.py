from __future__ import annotations

import json
import re
import sys

from graphrag_project.llm import classify_llm_error
from graphrag_project.models import Claim, Chunk, Entity, ExtractionResult, Relationship
from graphrag_project.prompts import ENTITY_EXTRACTION_PROMPT, GLEAN_PROMPT
from graphrag_project.utils import normalize_whitespace, sentence_split


class KnowledgeExtractor:
    def extract(self, chunk: Chunk, max_gleaning_rounds: int = 0) -> ExtractionResult:
        raise NotImplementedError


class HeuristicKnowledgeExtractor(KnowledgeExtractor):
    ENTITY_PATTERN = re.compile(
        r"\b([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,4})\b"
    )
    STOPWORDS = {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "Several",
        "Many",
        "Some",
        "Public",
        "Researchers",
        "Doctors",
        "Industry",
        "Hospital",
    }

    def extract(self, chunk: Chunk, max_gleaning_rounds: int = 0) -> ExtractionResult:
        result = self._extract_once(chunk, include_secondary=False)
        for _ in range(max_gleaning_rounds):
            existing = {entity.name for entity in result.entities}
            gleaned = self._extract_once(chunk, include_secondary=True)
            new_entities = [entity for entity in gleaned.entities if entity.name not in existing]
            if not new_entities:
                break
            result.entities.extend(new_entities)
            existing.update(entity.name for entity in new_entities)
            existing_relationships = {(rel.source, rel.target, rel.description) for rel in result.relationships}
            for relationship in gleaned.relationships:
                key = (relationship.source, relationship.target, relationship.description)
                if key not in existing_relationships:
                    result.relationships.append(relationship)
                    existing_relationships.add(key)
            existing_claims = {claim.text for claim in result.claims}
            for claim in gleaned.claims:
                if claim.text not in existing_claims:
                    result.claims.append(claim)
                    existing_claims.add(claim.text)
        return result

    def _extract_once(self, chunk: Chunk, include_secondary: bool) -> ExtractionResult:
        sentences = sentence_split(chunk.text)
        entities_by_name: dict[str, Entity] = {}
        relationships: list[Relationship] = []
        claims: list[Claim] = []

        for sentence in sentences:
            names = self._extract_names(sentence, include_secondary=include_secondary)
            for name in names:
                entities_by_name.setdefault(
                    name,
                    Entity(
                        name=name,
                        entity_type=self._infer_entity_type(name),
                        description=f"{name} is discussed in the corpus.",
                        source_chunk_id=chunk.chunk_id,
                    ),
                )
            if len(names) >= 2:
                anchor = names[0]
                for other in names[1:]:
                    relationships.append(
                        Relationship(
                            source=anchor,
                            target=other,
                            description=normalize_whitespace(sentence)[:300],
                            strength=min(10, max(1, len(sentence.split()) // 8)),
                            source_chunk_id=chunk.chunk_id,
                        )
                    )
            if names:
                claims.append(
                    Claim(
                        subject=names[0],
                        text=normalize_whitespace(sentence),
                        source_chunk_id=chunk.chunk_id,
                    )
                )

        return ExtractionResult(
            entities=list(entities_by_name.values()),
            relationships=relationships,
            claims=claims,
        )

    def _extract_names(self, sentence: str, include_secondary: bool) -> list[str]:
        candidates = [match.group(1).strip(" .,;:()[]") for match in self.ENTITY_PATTERN.finditer(sentence)]
        filtered: list[str] = []
        for candidate in candidates:
            if candidate in self.STOPWORDS:
                continue
            if len(candidate) <= 2:
                continue
            if not include_secondary and " " not in candidate and candidate.endswith(("ing", "ed", "ly")):
                continue
            if candidate.isupper() and len(candidate) == 1:
                continue
            if candidate not in filtered:
                filtered.append(candidate)
        return filtered

    def _infer_entity_type(self, name: str) -> str:
        org_markers = (
            "Inc",
            "Corp",
            "Company",
            "University",
            "Bank",
            "Agency",
            "Committee",
            "Institute",
            "Commission",
            "Authority",
            "Hospital",
            "Analytics",
            "Research",
            "Energy",
            "Labs",
            "Lab",
        )
        if any(marker.lower() in name.lower() for marker in org_markers):
            return "ORGANIZATION"
        if any(token in name for token in ("AI", "policy", "governance", "benchmark")):
            return "CONCEPT"
        if " " in name:
            return "PERSON"
        return "CONCEPT"


class LLMKnowledgeExtractor(KnowledgeExtractor):
    def __init__(self, llm_client, fallback_extractor: KnowledgeExtractor | None = None, strict: bool = False):
        self.llm_client = llm_client
        self.fallback_extractor = fallback_extractor or HeuristicKnowledgeExtractor()
        self.strict = strict

    def extract(self, chunk: Chunk, max_gleaning_rounds: int = 0) -> ExtractionResult:
        try:
            result = self._run_prompt(chunk.text, chunk.chunk_id)
        except Exception as error:
            if self.strict:
                raise
            self._warn_and_fallback(error, chunk.chunk_id)
            return self.fallback_extractor.extract(chunk, max_gleaning_rounds=max_gleaning_rounds)
        for _ in range(max_gleaning_rounds):
            payload = {
                "text": chunk.text,
                "current_extraction": {
                    "entities": [entity.__dict__ for entity in result.entities],
                    "relationships": [relationship.__dict__ for relationship in result.relationships],
                    "claims": [claim.__dict__ for claim in result.claims],
                },
            }
            try:
                response = self.llm_client.complete(json.dumps(payload), system=GLEAN_PROMPT)
            except Exception as error:
                if self.strict:
                    raise
                self._warn_and_fallback(error, chunk.chunk_id)
                return self.fallback_extractor.extract(chunk, max_gleaning_rounds=0)
            parsed = self._safe_json(response)
            if not parsed or not parsed.get("missed_entities"):
                break
            additions = self._parse_result(parsed, chunk.chunk_id)
            result = self._merge(result, additions)
        return result

    def _run_prompt(self, text: str, chunk_id: str) -> ExtractionResult:
        response = self.llm_client.complete(text, system=ENTITY_EXTRACTION_PROMPT)
        parsed = self._safe_json(response)
        return self._parse_result(parsed, chunk_id)

    def _safe_json(self, response: str) -> dict:
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {"entities": [], "relationships": [], "claims": []}

    def _parse_result(self, data: dict, chunk_id: str) -> ExtractionResult:
        entities = [
            Entity(
                name=item["name"].strip(),
                entity_type=item.get("entity_type", "CONCEPT").strip().upper(),
                description=item.get("description", "").strip(),
                source_chunk_id=chunk_id,
            )
            for item in data.get("entities", [])
            if item.get("name")
        ]
        relationships = [
            Relationship(
                source=item["source"].strip(),
                target=item["target"].strip(),
                description=item.get("description", "").strip(),
                strength=int(item.get("strength", 5)),
                source_chunk_id=chunk_id,
            )
            for item in data.get("relationships", [])
            if item.get("source") and item.get("target")
        ]
        claims = [
            Claim(
                subject=item["subject"].strip(),
                text=item["text"].strip(),
                source_chunk_id=chunk_id,
            )
            for item in data.get("claims", [])
            if item.get("subject") and item.get("text")
        ]
        return ExtractionResult(entities=entities, relationships=relationships, claims=claims)

    def _merge(self, left: ExtractionResult, right: ExtractionResult) -> ExtractionResult:
        entity_map = {entity.name: entity for entity in left.entities}
        for entity in right.entities:
            entity_map.setdefault(entity.name, entity)

        relationship_keys = {(rel.source, rel.target, rel.description) for rel in left.relationships}
        relationships = list(left.relationships)
        for relationship in right.relationships:
            key = (relationship.source, relationship.target, relationship.description)
            if key not in relationship_keys:
                relationships.append(relationship)
                relationship_keys.add(key)

        claim_texts = {claim.text for claim in left.claims}
        claims = list(left.claims)
        for claim in right.claims:
            if claim.text not in claim_texts:
                claims.append(claim)
                claim_texts.add(claim.text)

        return ExtractionResult(entities=list(entity_map.values()), relationships=relationships, claims=claims)

    def _warn_and_fallback(self, error: Exception, chunk_id: str) -> None:
        category = classify_llm_error(error)
        print(
            f"[graphrag] Falling back to heuristic extraction for {chunk_id} due to {category} LLM failure: {error}",
            file=sys.stderr,
        )


def build_extractor(llm_client, strict: bool = False) -> KnowledgeExtractor:
    if llm_client is None:
        return HeuristicKnowledgeExtractor()
    return LLMKnowledgeExtractor(llm_client, fallback_extractor=HeuristicKnowledgeExtractor(), strict=strict)
