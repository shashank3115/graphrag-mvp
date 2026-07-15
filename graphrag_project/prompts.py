ENTITY_EXTRACTION_PROMPT = """Extract important entities, relationships, and claims from the text.
Return compact JSON with keys: entities, relationships, claims.
Each entity must include name, entity_type, description.
Each relationship must include source, target, description, strength.
Each claim must include subject, text.
"""

GLEAN_PROMPT = """Review the prior extraction and determine whether important entities were missed.
Return JSON with:
- missed_entities: boolean
- additional_entities
- additional_relationships
- additional_claims
"""

COMMUNITY_SUMMARY_PROMPT = """Summarize a graph community into JSON with:
- title
- summary
- rating
- rating_explanation
- findings
Ground all points in the provided entities, relationships, and claims.
"""

MAP_ANSWER_PROMPT = """Answer the user question using only the provided community summaries.
Return JSON with:
- answer
- helpfulness
"""

REDUCE_ANSWER_PROMPT = """Combine the partial answers into a final global answer.
Preserve the strongest themes and avoid repetition.
"""

