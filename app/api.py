"""API REST FastAPI : ingestion de documents et questions/réponses RAG."""
import logging
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingestion import SUPPORTED_EXTENSIONS
from app.rag import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("rag-api")

app = FastAPI(
    title="RAG Enterprise Assistant",
    description="Assistant documentaire basé sur la Retrieval Augmented Generation (multi-LLM).",
    version="1.0.0",
)

_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(get_settings())
    return _pipeline


def check_api_key(x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)):
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Clé API invalide ou manquante")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    index: int
    source: str
    page: int | None
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    latency_ms: float


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)):
    s = pipeline.settings
    return {
        "status": "ok",
        "llm_provider": s.llm_provider,
        "embedding_provider": s.embedding_provider,
        "vector_store": s.vector_store,
        "indexed_chunks": pipeline.index.count(),
    }


@app.post("/ingest", dependencies=[Depends(check_api_key)])
async def ingest(file: UploadFile = File(...), pipeline: RAGPipeline = Depends(get_pipeline)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Formats acceptés : {sorted(SUPPORTED_EXTENSIONS)}")
    content = await file.read()
    if len(content) > pipeline.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(content)
        n = pipeline.ingest_path(path)
    logger.info("Ingestion %s : %d chunks", file.filename, n)
    return {"filename": file.filename, "chunks_indexed": n}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(check_api_key)])
def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    result = pipeline.ask(req.question, req.top_k)
    logger.info("Question traitée en %.0f ms (%d sources)", result.latency_ms, len(result.sources))
    return AskResponse(answer=result.answer, sources=[asdict(s) for s in result.sources], latency_ms=result.latency_ms)


@app.post("/ask/stream", dependencies=[Depends(check_api_key)])
def ask_stream(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
    def event_stream():
        for token in pipeline.stream(req.question, req.top_k):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
