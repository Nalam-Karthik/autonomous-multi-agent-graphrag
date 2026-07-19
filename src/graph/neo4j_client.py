from __future__ import annotations

from typing import Any

import neo4j
from neo4j import GraphDatabase

from core.config import settings
from core.state import Entity, Relationship


class Neo4jClient:
    """Neo4j client for GraphRAG operations."""

    def __init__(self) -> None:
        try:
            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
        except neo4j.exceptions.AuthError as e:
            raise ValueError(f"Neo4j authentication failed for {settings.neo4j_uri}: {e}") from e
        except neo4j.exceptions.ServiceUnavailable as e:
            raise ValueError(f"Neo4j connection failed for {settings.neo4j_uri}: {e}") from e
        except neo4j.exceptions.Neo4jError as e:
            raise ValueError(f"Neo4j error connecting to {settings.neo4j_uri}: {e}") from e

    def ping(self) -> bool:
        """Check if the Neo4j connection is alive."""
        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
            return True
        except neo4j.exceptions.Neo4jError:
            return False

    def ensure_schema(self) -> None:
        """Create uniqueness constraints if they don't exist."""
        constraints = [
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "CREATE CONSTRAINT document_doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
            "CREATE CONSTRAINT summary_doc_id_unique IF NOT EXISTS FOR (s:Summary) REQUIRE s.doc_id IS UNIQUE",
        ]
        with self.driver.session() as session:
            for constraint in constraints:
                session.execute_write(lambda tx: tx.run(constraint))

    def write_document(
        self,
        doc_id: str,
        category: str,
        sentiment_label: str,
        sentiment_score: float,
        source_lang: str,
        raw_text: str,
    ) -> None:
        """Merge a Document node with properties."""
        query = """
        MERGE (d:Document {doc_id: $doc_id})
        SET d.category = $category,
            d.sentiment_label = $sentiment_label,
            d.sentiment_score = $sentiment_score,
            d.source_lang = $source_lang,
            d.raw_text = $raw_text
        """
        params = {
            "doc_id": doc_id,
            "category": category,
            "sentiment_label": sentiment_label,
            "sentiment_score": sentiment_score,
            "source_lang": source_lang,
            "raw_text": raw_text,
        }
        with self.driver.session() as session:
            session.execute_write(lambda tx: tx.run(query, params))

    def write_entities(self, doc_id: str, entities: list[Entity]) -> None:
        """Merge Entity nodes and link them to the document via MENTIONS."""
        query = """
        MERGE (e:Entity {name: $name, label: $label})
        ON CREATE SET e.mentions = 1
        ON MATCH SET e.mentions = e.mentions + 1
        WITH e
        MATCH (d:Document {doc_id: $doc_id})
        MERGE (d)-[:MENTIONS]->(e)
        """
        with self.driver.session() as session:
            for entity in entities:
                params = {
                    "name": entity["name"],
                    "label": entity["label"],
                    "doc_id": doc_id,
                }
                session.execute_write(lambda tx: tx.run(query, params))

    def write_relationships(self, doc_id: str, relationships: list[Relationship]) -> None:
        """Merge typed relationships between Entity nodes and link to document."""
        query = """
        MERGE (source:Entity {name: $source})
        MERGE (target:Entity {name: $target})
        MERGE (source)-[r:%s {evidence: $evidence}]->(target)
        WITH source, target
        MATCH (d:Document {doc_id: $doc_id})
        MERGE (d)-[:MENTIONS]->(source)
        MERGE (d)-[:MENTIONS]->(target)
        """
        with self.driver.session() as session:
            for rel in relationships:
                rel_type = rel["type"].replace(" ", "_").upper()
                params = {
                    "source": rel["source"],
                    "target": rel["target"],
                    "evidence": rel["evidence"],
                    "doc_id": doc_id,
                }
                session.execute_write(lambda tx: tx.run(query % rel_type, params))

    def write_summary(
        self,
        doc_id: str,
        abstractive_summary: str,
        extractive_bullets: list[str],
    ) -> None:
        """Merge a Summary node and link it to the document."""
        query = """
        MERGE (s:Summary {doc_id: $doc_id})
        SET s.abstractive_summary = $abstractive_summary,
            s.extractive_bullets = $extractive_bullets
        WITH s
        MATCH (d:Document {doc_id: $doc_id})
        MERGE (d)-[:HAS_SUMMARY]->(s)
        """
        params = {
            "doc_id": doc_id,
            "abstractive_summary": abstractive_summary,
            "extractive_bullets": extractive_bullets,
        }
        with self.driver.session() as session:
            session.execute_write(lambda tx: tx.run(query, params))

    def query_graph(self, question_cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Execute a read-only Cypher query and return results as list of dicts."""
        with self.driver.session() as session:
            result = session.execute_read(lambda tx: tx.run(question_cypher, params))
            return [record.data() for record in result]

    def get_document_graph(self, doc_id: str) -> dict[str, Any]:
        """Return the entities and relationships attached to a document.

        Used by the Master QA agent to assemble graph context for hybrid RAG.
        Returns {"entities": [...], "relationships": [...]} (may be empty).
        """
        with self.driver.session() as session:
            entities = session.execute_read(
                lambda tx: [
                    {"name": r["name"], "label": r["label"]}
                    for r in tx.run(
                        """
                        MATCH (d:Document {doc_id: $doc_id})-[:MENTIONS]->(e:Entity)
                        RETURN e.name AS name, e.label AS label
                        """,
                        {"doc_id": doc_id},
                    )
                ]
            )

            relationships = session.execute_read(
                lambda tx: [
                    {
                        "source": r["source"],
                        "type": r["type"],
                        "target": r["target"],
                        "evidence": r.get("evidence", ""),
                    }
                    for r in tx.run(
                        """
                        MATCH (d:Document {doc_id: $doc_id})-[:MENTIONS]->(s:Entity)
                        MATCH (s)-[r]->(t:Entity)
                        RETURN s.name AS source, type(r) AS type, t.name AS target,
                               r.evidence AS evidence
                        """,
                        {"doc_id": doc_id},
                    )
                ]
            )
        return {"entities": entities, "relationships": relationships}

    def close(self) -> None:
        """Close the Neo4j driver connection."""
        self.driver.close()