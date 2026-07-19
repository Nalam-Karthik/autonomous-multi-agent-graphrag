from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_model
from core.state import GraphState
from graph.neo4j_client import Neo4jClient
from vector.chroma_client import ChromaClient


_model = get_model("worker")

_SYNTHESIS_SYSTEM = SystemMessage(
    content=(
        "You are a document synthesis specialist. "
        "Given an English document (and optionally an extracted entity/relationship context), "
        "produce two artifacts:\n"
        '  1) "abstractive_summary": a coherent 3-5 sentence paragraph that captures the main point.\n'
        '  2) "extractive_bullets": a list of 3-6 short verbatim-style key claims (strings) drawn '
        "from the text.\n"
        "Return ONLY a single valid JSON object with exactly these keys:\n"
        '  "abstractive_summary": string\n'
        '  "extractive_bullets": array of strings\n'
        "No extra text, no markdown, no commentary. If the text is empty, return "
        '{"abstractive_summary": "", "extractive_bullets": []}.'
    )
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_synthesis_json(text: str) -> dict[str, Any] | None:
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


def _validate_and_clamp(data: dict[str, Any]) -> tuple[str, list[str]]:
    """Validate synthesis output, providing safe defaults on failure."""
    summary = data.get("abstractive_summary", "")
    if not isinstance(summary, str):
        summary = str(summary)

    bullets = data.get("extractive_bullets", [])
    if not isinstance(bullets, list):
        bullets = []
    bullets = [str(b).strip() for b in bullets if str(b).strip()]

    return summary.strip(), bullets


def synthesis_node(state: GraphState) -> dict[str, Any]:
    """LangGraph node: generate abstractive summary + extractive bullets, store in Chroma."""
    normalized_text = state.get("normalized_text", "").strip()
    doc_id = state.get("doc_id", "doc")
    entities = state.get("entities", [])
    relationships = state.get("relationships", [])

    if not normalized_text:
        return {
            "abstractive_summary": "",
            "extractive_bullets": [],
            "steps": state.get("steps", []) + ["synthesis"],
            "messages": [HumanMessage(content="")],
            "error": "normalized_text is empty",
        }

    # Build a compact context hint from the graph extraction to ground the summary.
    context_hint = ""
    if entities or relationships:
        ent_names = ", ".join(e.get("name", "") for e in entities[:8])
        rel_desc = "; ".join(
            f'{r.get("source")} {r.get("type")} {r.get("target")}' for r in relationships[:5]
        )
        context_hint = f"[Graph context] Entities: {ent_names}. Relations: {rel_desc}\n\n"

    prompt = f"{context_hint}{normalized_text}"
    response = _model.invoke([_SYNTHESIS_SYSTEM, HumanMessage(content=prompt)])
    parsed = _parse_synthesis_json(response.content)

    if parsed is None:
        abstractive_summary = ""
        extractive_bullets: list[str] = []
        error_msg = "Failed to parse synthesis JSON output; empty summary."
    else:
        abstractive_summary, extractive_bullets = _validate_and_clamp(parsed)
        error_msg = ""

    # Persist to Chroma (best-effort; don't lose synthesis on DB failure)
    db_error = ""
    try:
        chroma = ChromaClient()
        chroma.add_document(
            doc_id,
            normalized_text,
            {
                "doc_id": doc_id,
                "doc_category": state.get("doc_category", ""),
                "sentiment_label": state.get("sentiment_label", ""),
            },
        )
        chroma.add_summary(
            doc_id,
            abstractive_summary,
            {
                "doc_id": doc_id,
                "doc_category": state.get("doc_category", ""),
                "sentiment_label": state.get("sentiment_label", ""),
            },
        )
        chroma.close()
    except Exception as e:  # noqa: BLE001 - best-effort persistence
        db_error = f"Chroma write failed: {e}"

    try:
        if abstractive_summary:
            neo = Neo4jClient()
            neo.write_summary(doc_id, abstractive_summary, extractive_bullets)
            neo.close()
    except Exception as e:  # noqa: BLE001 - best-effort persistence
        db_error = (db_error + "; " if db_error else "") + f"Neo4j summary write failed: {e}"

    combined_error = "; ".join(filter(None, [error_msg, db_error]))

    return {
        "abstractive_summary": abstractive_summary,
        "extractive_bullets": extractive_bullets,
        "steps": state.get("steps", []) + ["synthesis"],
        "messages": [HumanMessage(content=abstractive_summary)],
        "error": combined_error,
    }
