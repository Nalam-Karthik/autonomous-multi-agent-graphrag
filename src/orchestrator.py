"""LangGraph orchestrator wiring the ingestion pipeline (Agents 1->2->3->4)
and the QA entry point (Agent 5).

Run mode: execute from the `src/` directory so `core`, `agents`, `graph`,
`vector` resolve as top-level packages (matches the module imports).
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents.ingestion_agent import ingestion_node
from agents.knowledge_architect_agent import knowledge_architect_node
from agents.master_qa_agent import master_qa_node
from agents.synthesis_agent import synthesis_node
from agents.triage_agent import triage_node
from core.state import GraphState, new_state


def build_ingest_graph() -> StateGraph:
    """Pipeline: Ingestion -> Triage -> Knowledge Architect -> Synthesis."""
    g = StateGraph(GraphState)
    g.add_node("ingestion", ingestion_node)
    g.add_node("triage", triage_node)
    g.add_node("architect", knowledge_architect_node)
    g.add_node("synthesis", synthesis_node)
    g.add_edge(START, "ingestion")
    g.add_edge("ingestion", "triage")
    g.add_edge("triage", "architect")
    g.add_edge("architect", "synthesis")
    g.add_edge("synthesis", END)
    return g


def build_qa_graph() -> StateGraph:
    """Single-node QA graph (Master QA pulls vector + graph context itself)."""
    g = StateGraph(GraphState)
    g.add_node("master_qa", master_qa_node)
    g.add_edge(START, "master_qa")
    g.add_edge("master_qa", END)
    return g


_INGEST_APP = build_ingest_graph().compile()
_QA_APP = build_qa_graph().compile()


def ingest_document(raw_text: str, doc_id: str = "doc") -> GraphState:
    """Run the full ingestion pipeline and return the final GraphState."""
    initial = new_state(raw_text, doc_id)
    result = _INGEST_APP.invoke(initial)
    return result


def answer_question(question: str, doc_id: str, prior_state: GraphState | None = None) -> GraphState:
    """Answer a question against a previously ingested document."""
    if prior_state is not None:
        state = dict(prior_state)
    else:
        state = new_state("", doc_id)
    state["question"] = question
    state["doc_id"] = doc_id
    result = _QA_APP.invoke(state)
    return result
