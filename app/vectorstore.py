"""Abstraction de la base vectorielle (ChromaDB persistant ou FAISS)."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from app.config import Settings


class VectorIndex:
    """Enveloppe fine qui masque les différences entre Chroma et FAISS."""

    def __init__(self, settings: Settings, embeddings: Embeddings):
        self.settings = settings
        self.embeddings = embeddings
        self._store: VectorStore | None = None
        self._faiss_path = Path(settings.persist_dir) / "faiss_index"
        if settings.vector_store == "chroma":
            from langchain_chroma import Chroma

            self._store = Chroma(
                collection_name=settings.collection_name,
                embedding_function=embeddings,
                persist_directory=settings.persist_dir,
            )
        elif self._faiss_path.exists():
            from langchain_community.vectorstores import FAISS

            self._store = FAISS.load_local(
                str(self._faiss_path), embeddings, allow_dangerous_deserialization=True
            )

    @property
    def is_empty(self) -> bool:
        return self.count() == 0

    def count(self) -> int:
        if self._store is None:
            return 0
        if self.settings.vector_store == "chroma":
            return self._store._collection.count()  # type: ignore[attr-defined]
        return self._store.index.ntotal  # type: ignore[attr-defined]

    def add(self, chunks: list[Document]) -> int:
        if not chunks:
            return 0
        ids = [c.metadata["chunk_id"] for c in chunks]
        # Dédoublonnage au sein du lot
        unique = {i: c for i, c in zip(ids, chunks, strict=True)}
        ids, chunks = list(unique.keys()), list(unique.values())
        if self.settings.vector_store == "chroma":
            self._store.add_documents(chunks, ids=ids)  # upsert par id
        else:
            from langchain_community.vectorstores import FAISS

            if self._store is None:
                self._store = FAISS.from_documents(chunks, self.embeddings, ids=ids)
            else:
                existing = set(self._store.index_to_docstore_id.values())  # type: ignore[attr-defined]
                new = [(i, c) for i, c in zip(ids, chunks, strict=True) if i not in existing]
                if new:
                    self._store.add_documents([c for _, c in new], ids=[i for i, _ in new])
            self._faiss_path.parent.mkdir(parents=True, exist_ok=True)
            self._store.save_local(str(self._faiss_path))
        return len(chunks)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Retourne (document, score de pertinence entre 0 et 1)."""
        if self._store is None:
            return []
        fetch_k = max(k * 4, 20)
        # Chroma et FAISS renvoient une distance L2 (plus petite = plus proche) :
        # on la convertit en score de pertinence borné dans ]0, 1].
        scored = {
            d.metadata.get("chunk_id"): (d, 1.0 / (1.0 + float(dist)))
            for d, dist in self._store.similarity_search_with_score(query, k=fetch_k)
        }
        if self.settings.search_type == "mmr":
            # MMR : pertinence + diversité, évite k extraits quasi identiques
            docs = self._store.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
            results = [(d, scored.get(d.metadata.get("chunk_id"), (d, 0.0))[1]) for d in docs]
        else:
            results = sorted(scored.values(), key=lambda x: x[1], reverse=True)[:k]
        return [(d, s) for d, s in results if s >= self.settings.min_relevance_score]
