from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_model
from core.state import GraphState


_model = get_model("worker")

_LANG_DETECT_SYSTEM = SystemMessage(
    content=(
        "You are a language detection engine. "
        "Reply with ONLY the ISO-639-1 two-letter language code of the input text. "
        "No explanation, no punctuation, no extra text."
    )
)

_TRANSLATE_SYSTEM = SystemMessage(
    content=(
        "You are a professional neural machine translation engine. "
        "Translate the user text to fluent English. "
        "Output ONLY the translation, no commentary, no formatting."
    )
)


def _detect_language(text: str) -> str:
    """Ask the model to detect the ISO-639-1 code of the given text."""
    response = _model.invoke([_LANG_DETECT_SYSTEM, HumanMessage(content=text)])
    code = response.content.strip().lower()
    # Basic validation: ISO-639-1 codes are 2 lowercase letters
    if re.fullmatch(r"[a-z]{2}", code):
        return code
    # Fallback: assume English if model returns something unexpected
    return "en"


def _translate_to_english(text: str) -> str:
    """Translate the given text to English using the model."""
    response = _model.invoke([_TRANSLATE_SYSTEM, HumanMessage(content=text)])
    return response.content.strip()


def ingestion_node(state: GraphState) -> dict[str, Any]:
    """LangGraph node: detect language, translate to English if needed."""
    raw_text = state.get("raw_text", "").strip()

    if not raw_text:
        return {
            "error": "raw_text is empty",
            "source_lang": "en",
            "normalized_text": "",
            "steps": state.get("steps", []) + ["ingestion"],
            "messages": [HumanMessage(content="")],
        }

    source_lang = _detect_language(raw_text)

    if source_lang != "en":
        normalized_text = _translate_to_english(raw_text)
    else:
        normalized_text = raw_text

    return {
        "normalized_text": normalized_text,
        "source_lang": source_lang,
        "steps": state.get("steps", []) + ["ingestion"],
        "messages": [HumanMessage(content=normalized_text)],
    }