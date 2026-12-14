"""Train the tiny CPU controller strictly on Phase 1 TRQA-Wiki2 validation trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.metrics.retrieval_eval_metrics import extract_entity_id, load_qrels  # noqa: E402
from src.eval.trajectory_logger import load_trajectories  # noqa: E402
from src.phase2.controller import ACTION_TO_ID, LearnedController  # noqa: E402
from src.phase2.features import (  # noqa: E402
    FEATURE_NAMES,
    TextEmbedder,
    TrajectoryState,
    TurnFeatureExtractor,
    features_to_vector,
)


def build_turn_dataset(
    trajectories: List[Dict[str, Any]],
    qrels: Dict[str, List[str]],
    extractor: TurnFeatureExtractor,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Convert logged ReAct validation trajectories into turn-level (X, y) training data.

    Labeling rule (avoids Trap 2 negative-class collapse and Turn-1 leakage):
    - Skip first search turn (len(state.past_queries) == 0), since controller.decide() always continues on Turn 1.
    - 'stop'     (2): all gold entities already covered OR >= 2 consecutive stagnant turns.
    - 'continue' (0): turn discovered >= 1 new gold entity OR turn is novel & on-topic
                      (new_page_ratio >= 0.66 [>=2/3 unseen], query_repetition < 0.85, drift_score < 0.65).
    - 'redirect' (1): search is stagnant, repetitive, or drifting off-topic.
    """
    rows: List[List[float]] = []
    labels: List[int] = []
    qids: List[str] = []

    for rec in trajectories:
        qid = str(rec["qid"])
        gold_entities: Set[str] = {extract_entity_id(pid) for pid in qrels.get(qid, [])}
        state = TrajectoryState(original_question=rec.get("query", ""), max_turns=20)
        covered_gold: Set[str] = set()

        for turn in rec.get("turns", []):
            if turn.get("action_type") != "search":
                continue
            query = turn.get("executed_query") or turn.get("search_query") or ""
            if not query:
                continue
            had_history = len(state.past_queries) > 0
            state.turn_idx = int(turn.get("turn_idx", state.turn_idx + 1))
            doc_ids = [str(d) for d in turn.get("retrieved_doc_ids", [])]
            scores = [float(s) for s in turn.get("reranker_scores", [])]
            docs = [{"id": d, "title": ""} for d in doc_ids]

            feats = extractor.extract(state, query, docs, scores, update_state=True)
            turn_entities = {extract_entity_id(d) for d in doc_ids}
            new_gold = (turn_entities & gold_entities) - covered_gold
            covered_gold.update(turn_entities & gold_entities)

            if not had_history:
                continue

            all_gold_covered = bool(gold_entities) and len(covered_gold) >= len(gold_entities)
            productive_explore = (
                feats["new_page_ratio"] >= 0.66
                and feats["query_repetition"] < 0.85
                and feats["drift_score"] < 0.65
            )

            if all_gold_covered or state.consecutive_stagnant_turns >= 2:
                label = ACTION_TO_ID["stop"]
            elif new_gold or productive_explore:
                label = ACTION_TO_ID["continue"]
            else:
                label = ACTION_TO_ID["redirect"]

            rows.append(features_to_vector(feats))
            labels.append(label)
            qids.append(qid)

    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int64), qids


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CPU controller on validation trajectories.")
    parser.add_argument("--trajectories", required=True, help="Phase 1 baseline validation trajectory JSONL.")
    parser.add_argument("--qrels", required=True, help="Validation TREC qrels path.")
    parser.add_argument("--out_dir", required=True, help="Output directory for trained controller.")
    parser.add_argument("--model_type", default="logreg", choices=["logreg", "gbdt"])
    parser.add_argument("--val_fraction", type=float, default=0.25, help="Query-level holdout fraction inside val set.")
    parser.add_argument("--redirect_threshold", type=float, default=0.55)
    parser.add_argument("--stop_threshold", type=float, default=0.65)
    parser.add_argument("--min_failed_redirects_before_stop", type=int, default=1)
    parser.add_argument("--no_embeddings", action="store_true")
    args = parser.parse_args()

    from sklearn.metrics import classification_report
    from sklearn.model_selection import GroupShuffleSplit

    trajectories = load_trajectories(args.trajectories)
    qrels = load_qrels(args.qrels)
    embedder = TextEmbedder(use_neural=not args.no_embeddings)
    extractor = TurnFeatureExtractor(embedder=embedder)

    X, y, qids = build_turn_dataset(trajectories, qrels, extractor)
    if len(X) == 0:
        raise RuntimeError("No search turns found in trajectories.")

    unique_counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    n_unique_qids = len(set(qids))
    print(f"Dataset: {len(X)} turns across {n_unique_qids} validation queries. Class counts: {unique_counts}")

    if len(unique_counts) < 2:
        raise RuntimeError(f"Training data only has 1 class ({unique_counts}); run on a larger validation slice (>=50 queries).")

    ctrl = LearnedController(
        model_type=args.model_type,
        redirect_threshold=args.redirect_threshold,
        stop_threshold=args.stop_threshold,
        min_failed_redirects_before_stop=args.min_failed_redirects_before_stop,
    )

    if n_unique_qids >= 4:
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=42)
        train_idx, val_idx = next(splitter.split(X, y, groups=qids))
        if len(np.unique(y[train_idx])) >= 2:
            ctrl.fit(X[train_idx], y[train_idx])
            probs = ctrl.model.predict_proba(X[val_idx])
            cls_idx = {int(c): i for i, c in enumerate(ctrl.model.classes_)}
            val_preds = []
            for p in probs:
                pc = float(p[cls_idx[0]]) if 0 in cls_idx else 0.0
                pr = float(p[cls_idx[1]]) if 1 in cls_idx else 0.0
                ps = float(p[cls_idx[2]]) if 2 in cls_idx else 0.0
                if ps >= args.stop_threshold:
                    val_preds.append(2)
                elif pr >= args.redirect_threshold and pr > pc:
                    val_preds.append(1)
                else:
                    val_preds.append(0)
            pred_dist = {int(k): int(v) for k, v in zip(*np.unique(val_preds, return_counts=True))}
            print(f"\nHeld-out validation slice report (thresholded pred dist: {pred_dist}):")
            print(classification_report(y[val_idx], val_preds, zero_division=0))

    ctrl.fit(X, y)
    ctrl.save(args.out_dir)
    (Path(args.out_dir) / "train_stats.json").write_text(
        json.dumps(
            {
                "num_turns": int(len(X)),
                "num_queries": n_unique_qids,
                "class_counts": unique_counts,
                "features": FEATURE_NAMES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved controller to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
