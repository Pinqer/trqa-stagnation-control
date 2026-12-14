"""Full diagnostic metrics suite for TRQA-Wiki2 trajectories."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.metrics.generation_eval_metrics import soft_exact_match  # noqa: E402
from c5_task_evaluation.metrics.retrieval_eval_metrics import extract_entity_id, load_qrels  # noqa: E402
from src.eval.trajectory_logger import load_trajectories  # noqa: E402


TOLERANCE_PCTS = [1.0, 5.0, 10.0, 20.0, 50.0, 90.0]


def normalize_query(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation for duplicate detection."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def token_jaccard(a: str, b: str) -> float:
    """Deterministic lexical overlap fallback when --no_embeddings is explicitly requested."""
    ta = set(normalize_query(a).split())
    tb = set(normalize_query(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class SimilarityScorer:
    """Computes cosine similarity using CPU all-MiniLM-L6-v2 (or token Jaccard with use_embeddings=False)."""

    def __init__(self, use_embeddings: bool = True, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.use_embeddings = use_embeddings
        self._model = None
        if use_embeddings:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")

    def similarity(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if self._model is None:
            return token_jaccard(a, b)
        vecs = self._model.encode([a, b], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return float(np.dot(vecs[0], vecs[1]))

    def batch_similarities(self, anchor: str, candidates: Sequence[str]) -> List[float]:
        if not candidates:
            return []
        if self._model is None:
            return [token_jaccard(anchor, c) for c in candidates]
        vecs = self._model.encode([anchor] + list(candidates), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        anchor_vec = vecs[0]
        return [float(np.dot(anchor_vec, v)) for v in vecs[1:]]


def compute_query_metrics(
    record: Dict[str, Any],
    qrels: Dict[str, List[str]],
    scorer: SimilarityScorer,
) -> Dict[str, Any]:
    """Compute per-query EM, SM, entity recall, search calls, redundancy, and drift."""
    qid = str(record["qid"])
    question = record.get("query", "")
    gt_answer = str(record.get("gt_answer", ""))
    prediction = str(record.get("prediction", ""))
    turns = record.get("turns", [])

    em = bool(soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=None)["exact_match"])
    soft_matches = {
        pct: bool(soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=pct)["soft_match"])
        for pct in TOLERANCE_PCTS
    }

    gold_passages = qrels.get(qid, [])
    gold_entities = {extract_entity_id(pid) for pid in gold_passages}

    seen_docs = set()
    seen_entities = set()
    seen_norm_queries = set()
    executed_queries: List[str] = []
    proposed_searches = 0
    redundant_turns = 0

    for turn in turns:
        if turn.get("action_type") != "search":
            continue
        proposed_searches += 1
        ctrl_action = turn.get("controller_action", "continue")
        q_exec = turn.get("executed_query")
        if ctrl_action == "block_duplicate" or not q_exec:
            redundant_turns += 1
            continue

        norm_q = normalize_query(q_exec)
        doc_ids = [str(d) for d in turn.get("retrieved_doc_ids", [])]
        new_docs = [d for d in doc_ids if d not in seen_docs]
        is_dup_query = norm_q in seen_norm_queries
        is_zero_new = len(doc_ids) > 0 and len(new_docs) == 0

        if is_dup_query or is_zero_new:
            redundant_turns += 1

        seen_norm_queries.add(norm_q)
        seen_docs.update(doc_ids)
        for d in doc_ids:
            seen_entities.add(extract_entity_id(d))
        executed_queries.append(q_exec)

    num_search_calls = len(executed_queries)
    redundant_rate = (redundant_turns / proposed_searches) if proposed_searches > 0 else 0.0

    if gold_entities:
        acc_entity_recall = len(gold_entities & seen_entities) / len(gold_entities)
    else:
        acc_entity_recall = 0.0

    sims = scorer.batch_similarities(question, executed_queries)
    mean_sim = float(np.mean(sims)) if sims else 0.0
    final_sim = float(sims[-1]) if sims else 0.0
    mean_drift = (1.0 - mean_sim) if sims else 0.0
    final_drift = (1.0 - final_sim) if sims else 0.0

    if em:
        failure_bucket = "correct"
    elif acc_entity_recall >= 1.0 - 1e-9 and gold_entities:
        failure_bucket = "pure_reasoning_failure"
    elif acc_entity_recall > 0.0:
        failure_bucket = "partial_retrieval_failure"
    else:
        failure_bucket = "total_retrieval_failure"

    return {
        "qid": qid,
        "exact_match": float(em),
        "soft_matches": {str(int(k)): float(v) for k, v in soft_matches.items()},
        "accumulated_entity_recall": acc_entity_recall,
        "num_gold_entities": len(gold_entities),
        "num_retrieved_entities": len(seen_entities),
        "num_search_calls": num_search_calls,
        "num_proposed_searches": proposed_searches,
        "redundant_turns": redundant_turns,
        "redundant_query_rate": redundant_rate,
        "mean_question_similarity": mean_sim,
        "final_question_similarity": final_sim,
        "mean_drift_score": mean_drift,
        "final_drift_score": final_drift,
        "failure_bucket": failure_bucket,
    }


def evaluate_trajectories(
    records: Iterable[Dict[str, Any]],
    qrels: Dict[str, List[str]],
    use_embeddings: bool = True,
) -> Dict[str, Any]:
    """Aggregate all evaluation metrics and retrieval-vs-reasoning failure split."""
    scorer = SimilarityScorer(use_embeddings=use_embeddings)
    per_query = [compute_query_metrics(rec, qrels, scorer) for rec in records]
    n = len(per_query)
    if n == 0:
        return {"n": 0, "per_query": []}

    em = float(np.mean([q["exact_match"] for q in per_query]))
    sm = {
        f"SM_{int(pct)}": float(np.mean([q["soft_matches"][str(int(pct))] for q in per_query]))
        for pct in TOLERANCE_PCTS
    }
    total_executed = sum(q["num_search_calls"] for q in per_query)
    total_proposed = sum(q["num_proposed_searches"] for q in per_query)
    total_redundant = sum(q["redundant_turns"] for q in per_query)

    wrong = [q for q in per_query if q["exact_match"] == 0.0]
    n_wrong = len(wrong)
    failure_counts = {
        "pure_reasoning_failure": sum(1 for q in wrong if q["failure_bucket"] == "pure_reasoning_failure"),
        "partial_retrieval_failure": sum(1 for q in wrong if q["failure_bucket"] == "partial_retrieval_failure"),
        "total_retrieval_failure": sum(1 for q in wrong if q["failure_bucket"] == "total_retrieval_failure"),
    }
    failure_split_pct = {
        k: (v / n_wrong if n_wrong > 0 else 0.0) for k, v in failure_counts.items()
    }

    return {
        "n": n,
        "exact_match": em,
        **sm,
        "accumulated_entity_recall": float(np.mean([q["accumulated_entity_recall"] for q in per_query])),
        "avg_search_calls": total_executed / n,
        "avg_proposed_searches": total_proposed / n,
        "redundant_query_rate_micro": (total_redundant / total_proposed) if total_proposed > 0 else 0.0,
        "redundant_query_rate_macro": float(np.mean([q["redundant_query_rate"] for q in per_query])),
        "mean_question_similarity": float(np.mean([q["mean_question_similarity"] for q in per_query])),
        "final_question_similarity": float(np.mean([q["final_question_similarity"] for q in per_query])),
        "mean_drift_score": float(np.mean([q["mean_drift_score"] for q in per_query])),
        "final_drift_score": float(np.mean([q["final_drift_score"] for q in per_query])),
        "num_incorrect": n_wrong,
        "failure_counts": failure_counts,
        "failure_split_pct": failure_split_pct,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute full TRQA-Wiki2 diagnostic metrics from JSONL trajectories.")
    parser.add_argument("--trajectories", required=True, help="Path to trajectory JSONL file.")
    parser.add_argument("--qrels", required=True, help="Path to TREC qrels file.")
    parser.add_argument("--out", default=None, help="Optional JSON path to save summary metrics.")
    parser.add_argument("--no_embeddings", action="store_true", help="Use deterministic token Jaccard instead of all-MiniLM-L6-v2.")
    args = parser.parse_args()

    records = load_trajectories(args.trajectories)
    qrels = load_qrels(args.qrels)
    summary = evaluate_trajectories(records, qrels, use_embeddings=not args.no_embeddings)

    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
