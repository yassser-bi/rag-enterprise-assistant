"""Configuration centralisée (variables d'environnement / fichier .env)."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Fournisseurs ---
    llm_provider: Literal["openai", "azure_openai", "anthropic", "mistral", "ollama", "fake"] = "fake"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    embedding_provider: Literal["openai", "azure_openai", "huggingface", "fake"] = "fake"
    embedding_model: str = "text-embedding-3-small"

    # Azure OpenAI (si utilisé)
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_llm_deployment: str | None = None
    azure_embedding_deployment: str | None = None

    # Ollama (LLM local : llama3, mistral...)
    ollama_base_url: str = "http://localhost:11434"

    # --- Base vectorielle ---
    vector_store: Literal["chroma", "faiss"] = "chroma"
    persist_dir: str = "./storage"
    collection_name: str = "documents"

    # --- Découpage & recherche ---
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    search_type: Literal["similarity", "mmr"] = "mmr"
    min_relevance_score: float = 0.0

    # --- Sécurité API ---
    api_key: str | None = None  # si défini, l'API exige l'en-tête X-API-Key
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
