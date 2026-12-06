"""Évaluation du pipeline RAG sur un jeu de questions annotées.

Métriques :
- Hit Rate@k : la bonne source apparaît-elle dans les k extraits récupérés ?
- MRR (Mean Reciprocal Rank) : à quel rang apparaît la bonne source ?
- Keyword recall : les mots-clés attendus sont-ils présents dans la réponse générée ?
- Faithfulness (optionnel, --judge) : un LLM juge si la réponse est fidèle au contexte.
- Latence moyenne et p95.

Usage :
    python -m eval.evaluate --data data/sample --dataset eval/dataset.jsonl --k 4 [--judge]
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from app.config import get_settings
from app.rag import RAGPipeline, format_context

JUDGE_PROMPT = """Tu évalues un système RAG. Contexte :
{context}

Réponse :
{answer}

La réponse est-elle entièrement justifiée par le contexte ? Réponds uniquement par OUI ou NON."""


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(pipeline: RAGPipeline, dataset: list[dict], k: int, judge: bool = False) -> dict:
    hits, rr, kw, faithful, latencies = [], [], [], [], []
    for item in dataset:
        results = pipeline.retrieve(item["question"], k)
        sources = [d.metadata.get("source") for d, _ in results]
        rank = next((i + 1 for i, s in enumerate(sources) if s == item["expected_source"]), None)
        hits.append(1.0 if rank else 0.0)
        rr.append(1.0 / rank if rank else 0.0)

        out = pipeline.ask(item["question"], k)
        latencies.append(out.latency_ms)
        expected = item.get("expected_keywords", [])
        if expected:
            kw.append(sum(w.lower() in out.answer.lower() for w in expected) / len(expected))

        if judge and results:
            verdict = pipeline.llm.invoke(
                JUDGE_PROMPT.format(context=format_context(results), answer=out.answer)
            ).content
            faithful.append(1.0 if "OUI" in str(verdict).upper() else 0.0)

    report = {
        "n_questions": len(dataset),
        "k": k,
        f"hit_rate@{k}": round(statistics.mean(hits), 3),
        "mrr": round(statistics.mean(rr), 3),
        "keyword_recall": round(statistics.mean(kw), 3) if kw else None,
        "latency_ms_mean": round(statistics.mean(latencies), 1),
        "latency_ms_p95": round(sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)], 1),
    }
    if judge:
        report["faithfulness"] = round(statistics.mean(faithful), 3) if faithful else None
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--dataset", default="eval/dataset.jsonl")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--out", default="eval/report.json")
    args = parser.parse_args()

    pipeline = RAGPipeline(get_settings())
    pipeline.ingest_path(Path(args.data))
    report = evaluate(pipeline, load_dataset(Path(args.dataset)), args.k, args.judge)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
