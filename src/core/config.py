"""Shared configuration loaded from environment / .env."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (OpenRouter)
    openrouter_api_key: str = "your-openrouter-api-key-here"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    worker_model: str = "google/gemini-flash-1.5:free"
    orchestrator_model: str = "meta-llama/llama-3.3-70b-instruct:free"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphragpassword"

    # Chroma
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_in_memory: bool = False
    chroma_collection: str = "graphrag_docs"

    # App
    embedding_model: str = "all-MiniLM-L6-v2"
    log_level: str = "INFO"


settings = Settings()
