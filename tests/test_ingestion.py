import pytest

from app.ingestion import load_directory, load_file, split_documents
from tests.conftest import DATA_DIR


def test_load_directory_reads_markdown():
    docs = load_directory(DATA_DIR)
    assert {d.metadata["source"] for d in docs} == {"conges.md", "politique_teletravail.md"}


def test_unsupported_extension(tmp_path):
    f = tmp_path / "x.exe"
    f.write_text("x")
    with pytest.raises(ValueError):
        load_file(f)


def test_split_produces_stable_ids():
    docs = load_directory(DATA_DIR)
    a = split_documents(docs, 300, 30)
    b = split_documents(docs, 300, 30)
    assert len(a) > 2
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]
    assert all(len(c.page_content) <= 300 for c in a)
