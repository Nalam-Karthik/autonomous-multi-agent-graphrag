from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_model
from core.state import GraphState
from graph.neo4j_client import Neo4jClient
from vector.chroma_client import ChromaClient


_model = get_model("orchestrator")

_QA_SYSTEM = SystemMessage(
    content=(
        "You are a Master QA agent for a GraphRAG system. "
        "You are given a user question plus retrieved context assembled from two sources:\n"
        "  (A) Semantic passages from a vector store (ChromaDB).\n"
        "  (B) Relevant knowledge-graph facts from Neo4j (entities and their relationships).\n"
        "Answer the question using ONLY the provided context. "
        "When a multi-hop relationship is needed, trace the graph facts explicitly. "
        "If the context is insufficient, say so clearly. "
        "Be concise and cite which source (vector/graph) supported each key claim."
    )
)


def _graph_context(doc_id: str) -> str:
    """Pull entity/relationship facts from Neo4j for the source document."""
    try:
        client = Neo4jClient()
        facts = client.get_document_graph(doc_id)
        client.close()
    except Exception as e:  # noqa: BLE001 - degrade gracefully if graph unavailable
        return f"[graph unavailable: {e}]"

    if not facts:
        return "[no graph facts found]"

    lines = []
    for ent in facts.get("entities", []):
        lines.append(f"- Entity: {ent.get('name')} ({ent.get('label')})")
    for rel in facts.get("relationships", []):
        lines.append(
            f"- Relation: {rel.get('source')} --{rel.get('type')}--> {rel.get('target')}"
        )
    return "Knowledge Graph facts:\n" + "\n".join(lines)


def master_qa_node(state: GraphState) -> dict[str, Any]:
    """LangGraph node: hybrid RAG answer over vector + graph context."""
    question = state.get("question", "").strip()
    doc_id = state.get("doc_id", "doc")

    if not question:
        return {
            "answer": "",
            "retrieval_context": [],
            "steps": state.get("steps", []) + ["master_qa"],
            "messages": [HumanMessage(content="")],
            "error": "question is empty",
        }

    # (A) Vector retrieval
    vector_ctx: list[Document] = []
    try:
        chroma = ChromaClient()
        hits = chroma.query(question, n_results=5)
        chroma.close()
        for text, meta, _dist in hits:
            vector_ctx.append(
                Document(page_content=text, metadata=meta)
            )
    except Exception as e:  # noqa: BLE001 - degrade gracefully if vector store down
        vector_ctx = []

    # (B) Graph retrieval
    graph_ctx = _graph_context(doc_id)

    # Assemble prompt
    vector_block = "\n\n".join(
        f"[vector] {d.page_content}" for d in vector_ctx
    ) or "[no vector passages retrieved]"

    assembled = (
        f"QUESTION: {question}\n\n"
        f"{graph_ctx}\n\n"
        f"VECTOR PASSAGES:\n{vector_block}"
    )

    response = _model.invoke([_QA_SYSTEM, HumanMessage(content=assembled)])
    answer = response.content.strip()

    return {
        "answer": answer,
        "retrieval_context": vector_ctx,
        "steps": state.get("steps", []) + ["master_qa"],
        "messages": [HumanMessage(content=answer)],
        "error": state.get("error", ""),  # preserve upstream errors
    }
