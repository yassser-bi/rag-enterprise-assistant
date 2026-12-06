from pathlib import Path

from eval.evaluate import evaluate, load_dataset
from tests.conftest import DATA_DIR


def test_evaluation_report_shape(pipeline):
    pipeline.ingest_path(DATA_DIR)
    dataset = load_dataset(Path(__file__).parent.parent / "eval" / "dataset.jsonl")
    report = evaluate(pipeline, dataset[:3], k=3)
    assert report["n_questions"] == 3
    assert 0.0 <= report["hit_rate@3"] <= 1.0
    assert 0.0 <= report["mrr"] <= report["hit_rate@3"]
