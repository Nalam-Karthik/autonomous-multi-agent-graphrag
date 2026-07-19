from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_model
from core.state import GraphState


_model = get_model("worker")

_TRIAGE_SYSTEM = SystemMessage(
    content=(
        "You are a document triage classifier. "
        "Analyze the English text and return ONLY a single valid JSON object with exactly these keys:\n"
        '  "doc_category": one of ["Financial Report", "Legal Contract", "Customer Feedback", '
        '"Technical Documentation", "News Article", "Other"]\n'
        '  "sentiment_label": one of ["positive", "negative", "neutral"]\n'
        '  "sentiment_score": a float between -1.0 and 1.0\n'
        '  "triage_rationale": a single sentence explaining the classification\n'
        "No extra text, no markdown, no commentary."
    )
)

_CATEGORIES = {
    "Financial Report",
    "Legal Contract",
    "Customer Feedback",
    "Technical Documentation",
    "News Article",
    "Other",
}

_SENTIMENT_LABELS = {"positive", "negative", "neutral"}

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_triage_json(text: str) -> dict[str, Any] | None:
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


def _validate_and_clamp(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and clamp triage fields, providing safe defaults on failure."""
    category = data.get("doc_category", "Other")
    if category not in _CATEGORIES:
        category = "Other"

    sentiment_label = data.get("sentiment_label", "neutral")
    if sentiment_label not in _SENTIMENT_LABELS:
        sentiment_label = "neutral"

    try:
        score = float(data.get("sentiment_score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(-1.0, min(1.0, score))

    rationale = data.get("triage_rationale", "")
    if not isinstance(rationale, str) or not rationale.strip():
        rationale = "Classification completed with default fallback values."

    return {
        "doc_category": category,
        "sentiment_label": sentiment_label,
        "sentiment_score": score,
        "triage_rationale": rationale.strip(),
    }


def triage_node(state: GraphState) -> dict[str, Any]:
    """LangGraph node: classify document category, sentiment, and provide rationale."""
    normalized_text = state.get("normalized_text", "").strip()

    if not normalized_text:
        return {
            "doc_category": "Other",
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
            "triage_rationale": "Empty normalized text; default classification applied.",
            "steps": state.get("steps", []) + ["triage"],
            "messages": [HumanMessage(content="")],
            "error": "normalized_text is empty",
        }

    response = _model.invoke([_TRIAGE_SYSTEM, HumanMessage(content=normalized_text)])
    parsed = _parse_triage_json(response.content)

    if parsed is None:
        validated = _validate_and_clamp({})
        validated["triage_rationale"] = "Failed to parse model JSON output; defaults applied."
    else:
        validated = _validate_and_clamp(parsed)

    return {
        "doc_category": validated["doc_category"],
        "sentiment_label": validated["sentiment_label"],
        "sentiment_score": validated["sentiment_score"],
        "triage_rationale": validated["triage_rationale"],
        "steps": state.get("steps", []) + ["triage"],
        "messages": [HumanMessage(content=validated["triage_rationale"])],
    }