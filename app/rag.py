"""Pipeline RAG : retrieval -> construction du contexte -> génération avec citations."""
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings
from app.ingestion import load_directory, load_file, split_documents
from app.prompts import NO_ANSWER, RAG_PROMPT
from app.providers import get_chat_model, get_embeddings
from app.vectorstore import VectorIndex


@dataclass
class Source:
    index: int
    source: str
    page: int | None
    score: float
    excerpt: str


@dataclass
class RAGAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)
    latency_ms: float = 0.0


def format_context(results: list[tuple[Document, float]]) -> str:
    blocks = []
    for i, (doc, _) in enumerate(results, start=1):
        src = doc.metadata.get("source", "inconnu")
        page = doc.metadata.get("page")
        blocks.append(f"[{i}] (source: {src}, page {page})\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


class RAGPipeline:
    def __init__(self, settings: Settings, llm: BaseChatModel | None = None, index: VectorIndex | None = None):
        self.settings = settings
        self.llm = llm or get_chat_model(settings)
        self.index = index or VectorIndex(settings, get_embeddings(settings))
        self.chain = RAG_PROMPT | self.llm | StrOutputParser()

    # ---------- Ingestion ----------
    def ingest_path(self, path: Path) -> int:
        docs = load_directory(path) if path.is_dir() else load_file(path)
        chunks = split_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        return self.index.add(chunks)

    # ---------- Question / réponse ----------
    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Document, float]]:
        return self.index.search(question, k or self.settings.top_k)

    def ask(self, question: str, k: int | None = None) -> RAGAnswer:
        start = time.perf_counter()
        results = self.retrieve(question, k)
        if not results:
            return RAGAnswer(answer=NO_ANSWER, latency_ms=(time.perf_counter() - start) * 1000)

        answer = self.chain.invoke({"context": format_context(results), "question": question})
        sources = [
            Source(
                index=i,
                source=doc.metadata.get("source", "inconnu"),
                page=doc.metadata.get("page"),
                score=round(score, 4),
                excerpt=doc.page_content[:300],
            )
            for i, (doc, score) in enumerate(results, start=1)
        ]
        return RAGAnswer(answer=answer, sources=sources, latency_ms=(time.perf_counter() - start) * 1000)

    def stream(self, question: str, k: int | None = None):
        """Génère la réponse token par token (pour l'endpoint SSE)."""
        results = self.retrieve(question, k)
        if not results:
            yield NO_ANSWER
            return
        yield from self.chain.stream({"context": format_context(results), "question": question})
