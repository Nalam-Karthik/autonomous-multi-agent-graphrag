"""ChromaDB client for semantic (vector) retrieval in the GraphRAG pipeline.

Used by:
  - Agent 4 (Synthesis): stores normalized document text + abstractive summary.
  - Agent 5 (Master QA): semantic similarity search over stored passages.

Embeddings use Sentence-Transformers (all-MiniLM-L6-v2 by default). If that
package is unavailable we fall back to Chroma's built-in ONNX embedding
function so the pipeline still runs.
"""
from __future__ import annotations

from typing import Any

import chromadb

from core.config import settings


def _make_embedding_function():
    """Return a Chroma embedding function, preferring Sentence-Transformers."""
    try:
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )

        return SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
    except Exception:  # pragma: no cover - optional dependency
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        return DefaultEmbeddingFunction()


class ChromaClient:
    def __init__(self) -> None:
        if settings.chroma_in_memory:
            self._client = chromadb.PersistentClient(path="./chroma_store")
        else:
            self._client = chromadb.HttpClient(
                host=settings.chroma_host, port=settings.chroma_port
            )
        self._ef = _make_embedding_function()
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def add_document(self, doc_id: str, text: str, metadata: dict[str, Any]) -> None:
        """Store the normalized document text as one retrievable chunk."""
        if not text or not text.strip():
            return
        self._collection.add(
            ids=[doc_id],
            documents=[text],
            metadatas=[{**metadata, "kind": "document"}],
        )

    def add_summary(self, doc_id: str, summary_text: str, metadata: dict[str, Any]) -> None:
        """Store the abstractive summary as a separate retrievable chunk."""
        if not summary_text or not summary_text.strip():
            return
        self._collection.add(
            ids=[f"{doc_id}_summary"],
            documents=[summary_text],
            metadatas=[{**metadata, "kind": "summary"}],
        )

    def query(self, text: str, n_results: int = 5) -> list[tuple[str, dict[str, Any], float]]:
        """Return up to n_results of (document_text, metadata, distance)."""
        if not text or not text.strip():
            return []
        res = self._collection.query(query_texts=[text], n_results=n_results)
        out: list[tuple[str, dict[str, Any], float]] = []
        docs = res.get("documents") or [[]]
        metas = res.get("metadatas") or [[]]
        dists = res.get("distances") or [[]]
        for d, m, dist in zip(docs[0], metas[0], dists[0]):
            out.append((d, m or {}, float(dist)))
        return out

    def close(self) -> None:
        """Chroma clients are lightweight; nothing persistent to tear down for HTTP."""
        return
