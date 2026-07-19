"""LangGraph shared state + typed payloads passed between agents.

Every agent node receives the full GraphState dict and returns a partial
dict of the keys it updates. This is the single contract all agents build
against — do NOT add agent-specific fields here that aren't shared.
"""
from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph.message import add_messages


class Entity(TypedDict):
    name: str
    label: str  # PERSON | ORG | LOC | DATE | PRODUCT | EVENT | MISC
    mentions: int


class Relationship(TypedDict):
    source: str
    target: str
    type: str  # e.g. WORKS_FOR, LOCATED_IN, REPORTED_ISSUE
    evidence: str


class GraphState(TypedDict, total=False):
    # --- input ---
    raw_text: str
    source_lang: Optional[str]  # ISO code detected by Agent 1
    doc_id: str

    # --- Agent 1 -> 2 ---
    normalized_text: str  # English translation / normalization

    # --- Agent 2 -> 3 ---
    doc_category: str       # Financial Report | Legal Contract | Customer Feedback | ...
    sentiment_label: str    # positive | negative | neutral
    sentiment_score: float  # -1.0 .. 1.0
    triage_rationale: str

    # --- Agent 3 -> 4 ---
    entities: list[Entity]
    relationships: list[Relationship]

    # --- Agent 4 -> 5 ---
    abstractive_summary: str
    extractive_bullets: list[str]

    # --- Agent 5 (QA) ---
    question: str
    answer: str
    retrieval_context: list[Document]

    # --- control / observability ---
    error: str
    steps: list[str]
    messages: Annotated[list, add_messages]


def new_state(raw_text: str, doc_id: str = "doc") -> GraphState:
    return {
        "raw_text": raw_text,
        "doc_id": doc_id,
        "source_lang": None,
        "normalized_text": "",
        "doc_category": "",
        "sentiment_label": "",
        "sentiment_score": 0.0,
        "triage_rationale": "",
        "entities": [],
        "relationships": [],
        "abstractive_summary": "",
        "extractive_bullets": [],
        "question": "",
        "answer": "",
        "retrieval_context": [],
        "error": "",
        "steps": [],
        "messages": [],
    }
