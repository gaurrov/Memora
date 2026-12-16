"""
Retrieval-only evaluation harness (no LLM, no GROQ key, no Postgres).

Ingests evals/corpus through the real pipeline components
(loader -> TextSplitterService -> EmbeddingService -> VectorRepository) into
an in-process Qdrant, then for each dataset question runs the same retrieval
steps as RAGService.answer (embed_query -> search with threshold -> optional
reranker -> ContextCompressor) and scores the surviving chunks.

Usage:
    python -m evals.run_retrieval_eval --k 5
    python -m evals.run_retrieval_eval --k 5 --rerank --json-out out.json
    python -m evals.run_retrieval_eval --k 5 --fail-under 0.8
    python -m evals.run_retrieval_eval --k 5 --no-hybrid   # legacy dense-only collection
"""
import argparse
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient

from evals.metrics import (
    Target,
    abstention_accuracy,
    match_ranking,
    mean,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.core.config import settings
from src.core.constants import FileType
from src.rag.context.compressor import ContextChunk, ContextCompressor
from src.rag.loaders.loader_factory import get_loader
from src.rag.rerankers import build_reranker
from src.rag.rerankers.base import IdentityReranker, Reranker
from src.rag.rerankers.cross_encoder_reranker import CrossEncoderReranker
from src.rag.splitters.text_splitter import TextChunk, TextSplitterService
from src.repositories.vector_repository import VectorRepository
from src.services.embedding_service import EmbeddingService
from src.vectorstore.collection_manager import ensure_collection

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS = EVALS_DIR / "corpus"
DEFAULT_DATASET = EVALS_DIR / "datasets" / "retrieval_v1.jsonl"
EVAL_USER_ID = uuid.UUID("00000000-0000-4000-8000-0000000e7a1a")
QUESTION_TYPES = ("factual", "keyword", "followup", "unanswerable", "smalltalk")
SUFFIX_TO_FILE_TYPE = {".md": FileType.MARKDOWN, ".txt": FileType.TXT}
METRIC_KEYS = ("recall", "precision", "mrr", "ndcg")

logger = logging.getLogger("evals.retrieval")


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    targets: tuple[Target, ...]


def load_dataset(path: Path) -> list[Question]:
    questions: list[Question] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["type"] not in QUESTION_TYPES:
            raise ValueError(f"{row['id']}: unknown type {row['type']!r}")
        targets = tuple((rel["doc"], rel["contains"]) for rel in row["relevant"])
        questions.append(Question(row["id"], row["type"], row["question"], targets))
    return questions


def ingest_corpus(
    corpus_dir: Path,
    client: QdrantClient,
    embedder: EmbeddingService,
    splitter: TextSplitterService,
) -> list[tuple[str, str]]:
    """Index every corpus file; returns (filename, chunk content) pairs for sanity checks."""
    repo = VectorRepository(client)
    indexed: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.iterdir()):
        file_type = SUFFIX_TO_FILE_TYPE.get(path.suffix)
        if file_type is None:
            continue
        pages = get_loader(file_type).load(path)
        chunks: list[TextChunk] = splitter.split_pages(pages)
        if not chunks:
            raise RuntimeError(f"{path.name} produced no chunks")
        vectors = embedder.embed_documents([chunk.content for chunk in chunks])
        repo.upsert_chunks(
            EVAL_USER_ID, uuid.uuid4(), path.name, chunks, vectors
        )
        indexed.extend((path.name, chunk.content) for chunk in chunks)
    return indexed


def missing_snippets(questions: Sequence[Question], indexed: Sequence[tuple[str, str]]) -> list[str]:
    """Dataset self-check: every expected snippet must exist in some indexed chunk."""
    problems = []
    for q in questions:
        for doc, snippet in q.targets:
            if not any(name == doc and snippet in content for name, content in indexed):
                problems.append(f"{q.id}: snippet {snippet!r} not found in indexed {doc}")
    return problems


def retrieve(
    question: str,
    *,
    embedder: EmbeddingService,
    repo: VectorRepository,
    reranker: Reranker,
    rerank_enabled: bool,
    hybrid: bool,
    k: int,
    threshold: float,
) -> list[ContextChunk]:
    """Mirrors RAGService.answer steps 5-7 (no LLM call)."""
    query_vector = embedder.embed_query(question)
    candidate_limit = k * 2 if rerank_enabled else k
    results = repo.search(
        query_vector, EVAL_USER_ID, query_text=question if hybrid else None,
        limit=candidate_limit, score_threshold=threshold,
    )
    results = reranker.rerank(question, results, top_k=k)
    return list(ContextCompressor().compress(results).chunks)


def score_question(q: Question, chunks: Sequence[ContextChunk], k: int) -> dict[str, Any]:
    ranking = match_ranking([(c.filename, c.content) for c in chunks], q.targets)
    n = len(q.targets)
    answerable = n > 0
    return {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "n_targets": n,
        "n_retrieved": len(chunks),
        "recall": recall_at_k(ranking, n, k),
        "precision": precision_at_k(ranking, k) if answerable else None,
        "mrr": mrr(ranking) if answerable else None,
        "ndcg": ndcg_at_k(ranking, n, k),
        "retrieved": [
            {
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "score": round(c.score, 4),
                "relevant": bool(hits),
            }
            for c, hits in zip(chunks, ranking)
        ],
    }


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, float | int | None]:
    answerable = [r for r in rows if r["n_targets"]]
    unanswerable = [r for r in rows if not r["n_targets"]]
    summary: dict[str, float | int | None] = {
        key: mean(r[key] for r in answerable) for key in METRIC_KEYS
    }
    summary["abstention"] = abstention_accuracy([r["n_retrieved"] for r in unanswerable])
    summary["n"] = len(rows)
    return summary


def _fmt(value: float | int | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_report(rows: Sequence[dict[str, Any]], k: int) -> str:
    headers = ["type", "n", f"recall@{k}", f"prec@{k}", "MRR", f"nDCG@{k}", "abstain"]
    lines = [" | ".join(f"{h:>10}" for h in headers), "-" * 84]
    groups = {t: [r for r in rows if r["type"] == t] for t in QUESTION_TYPES}
    for name, group in [(t, g) for t, g in groups.items() if g] + [("OVERALL", list(rows))]:
        s = summarize(group)
        cells = [name, str(s["n"]), _fmt(s["recall"]), _fmt(s["precision"]),
                 _fmt(s["mrr"]), _fmt(s["ndcg"]), _fmt(s["abstention"])]
        lines.append(" | ".join(f"{c:>10}" for c in cells))
    return "\n".join(lines)


def format_misses(rows: Sequence[dict[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        if r["n_targets"] and r["recall"] < 1.0:
            top = ", ".join(
                f"{c['filename']}#{c['chunk_index']}({c['score']:.2f})" for c in r["retrieved"][:3]
            ) or "none"
            out.append(f"  miss {r['id']:<4} recall={r['recall']:.2f} top=[{top}] {r['question']}")
        if not r["n_targets"] and r["n_retrieved"]:
            out.append(f"  false-positive {r['id']:<4} retrieved={r['n_retrieved']} {r['question']}")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5, help="final result count per question (default 5)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="cosine score threshold (default settings.RETRIEVAL_SCORE_THRESHOLD)")
    rerank = parser.add_mutually_exclusive_group()
    rerank.add_argument("--rerank", dest="rerank", action="store_true", default=None,
                        help="force cross-encoder reranking on")
    rerank.add_argument("--no-rerank", dest="rerank", action="store_false",
                        help="force reranking off (default: settings.RERANK_ENABLED)")
    hybrid = parser.add_mutually_exclusive_group()
    hybrid.add_argument("--hybrid", dest="hybrid", action="store_true", default=None,
                        help="build a hybrid (dense+sparse RRF) collection and pass query text "
                             "(default settings.HYBRID_SEARCH_ENABLED)")
    hybrid.add_argument("--no-hybrid", dest="hybrid", action="store_false",
                        help="build a legacy dense-only collection")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--json-out", type=Path, default=None, help="write full per-question results as JSON")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="exit 1 if overall recall@k (answerable questions) is below this value")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.k < 1:
        raise SystemExit("--k must be >= 1")

    if args.rerank is None:
        reranker = build_reranker()
        rerank_enabled = settings.RERANK_ENABLED
    else:
        rerank_enabled = args.rerank
        reranker = CrossEncoderReranker() if rerank_enabled else IdentityReranker()
    threshold = settings.RETRIEVAL_SCORE_THRESHOLD if args.threshold is None else args.threshold
    hybrid = settings.HYBRID_SEARCH_ENABLED if args.hybrid is None else args.hybrid

    questions = load_dataset(args.dataset)
    client = QdrantClient(":memory:")
    ensure_collection(client, hybrid=hybrid)
    embedder = EmbeddingService()
    indexed = ingest_corpus(args.corpus, client, embedder, TextSplitterService())
    problems = missing_snippets(questions, indexed)
    if problems:
        print("Dataset/corpus mismatch:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    repo = VectorRepository(client)
    rows = []
    for q in questions:
        chunks = retrieve(
            q.question, embedder=embedder, repo=repo, reranker=reranker,
            rerank_enabled=rerank_enabled, hybrid=hybrid, k=args.k, threshold=threshold,
        )
        rows.append(score_question(q, chunks, args.k))

    overall = summarize(rows)
    print(f"Corpus: {len(indexed)} chunks | questions: {len(rows)} | k={args.k} | "
          f"threshold={threshold} | rerank={'on' if rerank_enabled else 'off'} | "
          f"hybrid={'on' if hybrid else 'off'} | "
          f"model={settings.EMBEDDING_MODEL_NAME}")
    print(format_report(rows, args.k))
    misses = format_misses(rows)
    if misses:
        print("\nMisses / false positives:")
        print("\n".join(misses))

    if args.json_out:
        payload = {
            "config": {
                "k": args.k, "threshold": threshold, "rerank": rerank_enabled, "hybrid": hybrid,
                "embedding_model": settings.EMBEDDING_MODEL_NAME,
                "rerank_model": settings.RERANK_MODEL_NAME if rerank_enabled else None,
                "dataset": str(args.dataset),
            },
            "overall": overall,
            "per_type": {t: summarize([r for r in rows if r["type"] == t]) for t in QUESTION_TYPES},
            "questions": rows,
        }
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.fail_under is not None and (overall["recall"] or 0.0) < args.fail_under:
        print(f"\nFAIL: overall recall@{args.k} {_fmt(overall['recall'])} < {args.fail_under}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
