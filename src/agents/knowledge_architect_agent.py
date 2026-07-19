from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_model
from core.state import Entity, GraphState, Relationship
from graph.neo4j_client import Neo4jClient


_model = get_model("worker")

_ALLOWED_LABELS = {"PERSON", "ORG", "LOC", "DATE", "PRODUCT", "EVENT", "MISC"}

_KNOWLEDGE_ARCHITECT_SYSTEM = SystemMessage(
    content=(
        "You are a knowledge graph extraction specialist. "
        "Extract entities and relationships from the provided English text. "
        "Return ONLY a single valid JSON object with exactly these keys:\n"
        '  "entities": array of objects with keys "name" (string), "label" (one of '
        '["PERSON", "ORG", "LOC", "DATE", "PRODUCT", "EVENT", "MISC"]), "mentions" (integer >= 1)\n'
        '  "relationships": array of objects with keys "source" (string), "target" (string), '
        '"type" (UPPER_SNAKE_CASE relation, e.g. WORKS_FOR, LOCATED_IN, REPORTED_ISSUE, '
        'PART_OF, MENTIONS, SIGNED, ACQUIRED), "evidence" (short quote from the text)\n'
        "No extra text, no markdown, no commentary. If no entities or relationships are found, "
        'return {"entities": [], "relationships": []}.'
    )
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_knowledge_json(text: str) -> dict[str, Any] | None:
    """Parse JSON from model output, with regex fallback for surrounding text."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _clamp_label(label: str) -> str:
    """Clamp entity label to allowed set; unknown -> MISC."""
    upper = label.upper()
    return upper if upper in _ALLOWED_LABELS else "MISC"


def _count_mentions(text: str, name: str) -> int:
    """Count case-insensitive occurrences of name in text (word-boundary aware)."""
    if not name:
        return 1
    pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
    count = len(pattern.findall(text))
    return max(1, count)


def _validate_and_normalize(
    data: dict[str, Any], text: str
) -> tuple[list[Entity], list[Relationship]]:
    """Validate and normalize extracted entities and relationships."""
    entities: list[Entity] = []
    relationships: list[Relationship] = []

    raw_entities = data.get("entities", [])
    if isinstance(raw_entities, list):
        for ent in raw_entities:
            if not isinstance(ent, dict):
                continue
            name = ent.get("name", "").strip()
            if not name:
                continue
            label = _clamp_label(ent.get("label", "MISC"))
            mentions = ent.get("mentions", 1)
            try:
                mentions = max(1, int(mentions))
            except (TypeError, ValueError):
                mentions = _count_mentions(text, name)
            entities.append(Entity(name=name, label=label, mentions=mentions))

    raw_relationships = data.get("relationships", [])
    if isinstance(raw_relationships, list):
        for rel in raw_relationships:
            if not isinstance(rel, dict):
                continue
            source = rel.get("source", "").strip()
            target = rel.get("target", "").strip()
            rel_type = rel.get("type", "").strip().upper().replace(" ", "_")
            evidence = rel.get("evidence", "").strip()
            if not source or not target or not rel_type:
                continue
            if not evidence:
                evidence = f"{source} {rel_type} {target}"
            relationships.append(
                Relationship(
                    source=source,
                    target=target,
                    type=rel_type,
                    evidence=evidence,
                )
            )

    return entities, relationships


def knowledge_architect_node(state: GraphState) -> dict[str, Any]:
    """LangGraph node: extract entities and relationships, persist to Neo4j."""
    normalized_text = state.get("normalized_text", "").strip()
    doc_id = state.get("doc_id", "doc")
    doc_category = state.get("doc_category", "")
    sentiment_label = state.get("sentiment_label", "neutral")
    sentiment_score = state.get("sentiment_score", 0.0)
    source_lang = state.get("source_lang")
    raw_text = state.get("raw_text", "")

    error_msg = ""
    entities: list[Entity] = []
    relationships: list[Relationship] = []

    if not normalized_text:
        error_msg = "normalized_text is empty; no extraction performed."
    else:
        response = _model.invoke([_KNOWLEDGE_ARCHITECT_SYSTEM, HumanMessage(content=normalized_text)])
        parsed = _parse_knowledge_json(response.content)

        if parsed is None:
            error_msg = "Failed to parse model JSON output; returning empty extraction."
        else:
            entities, relationships = _validate_and_normalize(parsed, normalized_text)

    # Persist to Neo4j (best-effort; don't lose extraction on DB failure)
    db_error = ""
    try:
        client = Neo4jClient()
        client.ensure_schema()
        client.write_document(
            doc_id=doc_id,
            category=doc_category,
            sentiment_label=sentiment_label,
            sentiment_score=sentiment_score,
            source_lang=source_lang or "",
            raw_text=raw_text,
        )
        if entities:
            client.write_entities(doc_id, entities)
        if relationships:
            client.write_relationships(doc_id, relationships)
        client.close()
    except Exception as e:  # noqa: BLE001 - best-effort persistence
        db_error = f"Neo4j write failed: {e}"

    combined_error = "; ".join(filter(None, [error_msg, db_error]))

    return {
        "entities": entities,
        "relationships": relationships,
        "steps": state.get("steps", []) + ["architect"],
        "messages": [HumanMessage(content=f"Extracted {len(entities)} entities, {len(relationships)} relationships")],
        "error": combined_error,
    }