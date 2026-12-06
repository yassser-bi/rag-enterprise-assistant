from app.prompts import NO_ANSWER
from app.rag import format_context
from tests.conftest import DATA_DIR


def test_empty_index_returns_no_answer(pipeline):
    out = pipeline.ask("Combien de jours de télétravail ?")
    assert out.answer == NO_ANSWER
    assert out.sources == []


def test_ingest_is_idempotent(pipeline):
    n1 = pipeline.ingest_path(DATA_DIR)
    count1 = pipeline.index.count()
    pipeline.ingest_path(DATA_DIR)
    assert n1 > 0
    assert pipeline.index.count() == count1  # pas de doublons


def test_ask_returns_answer_and_sources(pipeline):
    pipeline.ingest_path(DATA_DIR)
    out = pipeline.ask("Combien de jours de télétravail par semaine ?", k=3)
    assert "deux jours" in out.answer
    assert 1 <= len(out.sources) <= 3
    assert [s.index for s in out.sources] == list(range(1, len(out.sources) + 1))
    assert out.latency_ms >= 0


def test_context_is_numbered(pipeline):
    pipeline.ingest_path(DATA_DIR)
    ctx = format_context(pipeline.retrieve("congés", k=2))
    assert ctx.startswith("[1]") and "[2]" in ctx


def test_stream_yields_tokens(pipeline):
    pipeline.ingest_path(DATA_DIR)
    text = "".join(pipeline.stream("télétravail ?"))
    assert "deux jours" in text
