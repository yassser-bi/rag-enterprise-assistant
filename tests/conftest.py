from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.providers import get_embeddings
from app.rag import RAGPipeline
from app.vectorstore import VectorIndex

DATA_DIR = Path(__file__).parent.parent / "data" / "sample"


@pytest.fixture(params=["chroma", "faiss"])
def settings(request, tmp_path) -> Settings:
    return Settings(
        llm_provider="fake",
        embedding_provider="fake",
        vector_store=request.param,
        persist_dir=str(tmp_path / "storage"),
        collection_name=f"test_{tmp_path.name}"[:60],
        chunk_size=300,
        chunk_overlap=30,
        search_type="similarity",
    )


@pytest.fixture
def pipeline(settings) -> RAGPipeline:
    llm = FakeListChatModel(responses=["Le télétravail est limité à deux jours par semaine [1]."])
    return RAGPipeline(settings, llm=llm, index=VectorIndex(settings, get_embeddings(settings)))
