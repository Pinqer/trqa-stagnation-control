"""Phase 1 Step 1.1: Standalone BM25 vs. BM25+MiniLM-L6 entity retrieval ceiling."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.metrics.retrieval_eval_metrics import (  # noqa: E402
    evaluate_entity_retrieval,
    load_qrels,
)
from src.phase2.agent_runner import RetrieverAdapter, _load_queries_jsonl  # noqa: E402


def _aggregate(per_query: List[Dict[str, Any]], k_values: List[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n": len(per_query),
        "avg_gold_entities": float(np.mean([r["num_gold_entities"] for r in per_query])) if per_query else 0.0,
    }
    for k in k_values:
        out[f"entity_recall@{k}"] = float(np.mean([r[f"entity_recall@{k}"] for r in per_query])) if per_query else 0.0
        out[f"entity_hit@{k}"] = float(np.mean([r[f"entity_hit@{k}"] for r in per_query])) if per_query else 0.0
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate standalone BM25 and BM25+MiniLM-L6 retrieval recall.")
    parser.add_argument("--dataset_file", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--reranker_device", default="cuda")
    parser.add_argument("--query_max_length", type=int, default=64)
    parser.add_argument("--first_stage_num", type=int, default=1000)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--k_values", type=int, nargs="+", default=[3, 10, 50, 100, 1000])
    parser.add_argument("--per_query_out", default=None, help="Optional JSONL path to save per-query recall rows.")
    args = parser.parse_args()

    queries = _load_queries_jsonl(Path(args.dataset_file), offset=args.offset, limit=args.limit)
    qrels = load_qrels(args.qrels)

    retriever = RetrieverAdapter(
        retriever_name="rerank_l6",
        index_dir=args.index_dir,
        corpus_path=args.corpus_path,
        retrieval_topk=max(args.k_values),
        query_max_length=args.query_max_length,
        reranker_device=args.reranker_device,
        first_stage_num=args.first_stage_num,
    )

    bm25_rows: List[Dict[str, Any]] = []
    rerank_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for idx, item in enumerate(queries, start=1):
        qid = str(item["id"])
        qtext = str(item["question"])
        gold_ids = qrels.get(qid, [])

        hits = retriever.searcher.search(qtext, args.first_stage_num)
        docs = [
            retriever._normalize_raw_doc(json.loads(retriever.searcher.doc(h.docid).raw()))
            for h in hits[: args.first_stage_num]
        ]
        bm25_ids = [d["id"] for d in docs]
        bm25_metrics = evaluate_entity_retrieval(bm25_ids, gold_ids, k_values=args.k_values)
        bm25_rows.append(bm25_metrics)

        if docs and retriever.cross_encoder is not None:
            pairs = [(qtext, d["contents"]) for d in docs]
            scores = retriever.cross_encoder.predict(pairs, batch_size=64, show_progress_bar=False)
            ranked = sorted(zip(scores, bm25_ids), key=lambda x: float(x[0]), reverse=True)
            rerank_ids = [doc_id for _, doc_id in ranked]
        else:
            rerank_ids = bm25_ids
        rerank_metrics = evaluate_entity_retrieval(rerank_ids, gold_ids, k_values=args.k_values)
        rerank_rows.append(rerank_metrics)
        if args.per_query_out:
            paired_rows.append({
                "qid": qid,
                "num_gold_entities": bm25_metrics["num_gold_entities"],
                "bm25": bm25_metrics,
                "bm25_rerank_l6": rerank_metrics,
            })

        if idx == 1 or idx % 10 == 0 or idx == len(queries):
            elapsed = time.monotonic() - t0
            print(f"[retrieval-eval] {idx}/{len(queries)} queries ({elapsed:.1f}s, avg={elapsed / idx:.1f}s/q)", flush=True)

    summary = {
        "offset": args.offset,
        "limit": args.limit,
        "k_values": args.k_values,
        "bm25": _aggregate(bm25_rows, args.k_values),
        "bm25_rerank_l6": _aggregate(rerank_rows, args.k_values),
    }
    print(json.dumps(summary, indent=2))
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.per_query_out:
        pq_path = Path(args.per_query_out)
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        with pq_path.open("w", encoding="utf-8") as f:
            for row in paired_rows:
                f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
