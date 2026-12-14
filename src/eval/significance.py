"""Paired statistical significance tests and offline diagnostics for TRQA-Wiki2 test runs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, ttest_rel

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.metrics.generation_eval_metrics import extract_number_from_string  # noqa: E402
from c5_task_evaluation.metrics.retrieval_eval_metrics import load_qrels  # noqa: E402
from src.eval.metrics import SimilarityScorer, TOLERANCE_PCTS, compute_query_metrics  # noqa: E402
from src.eval.trajectory_logger import load_trajectories  # noqa: E402


EXPECTED_TEST_N = 1258
BINARY_METRICS = ("exact_match", "SM_10", "SM_20", "SM_50", "SM_90")
CONTINUOUS_METRICS = (
    "accumulated_entity_recall",
    "redundant_query_rate",
    "mean_drift_score",
    "final_drift_score",
    "num_search_calls",
    "num_proposed_searches",
)
COMPARISON_PAIRS = (
    ("baseline", "rule_blocker"),
    ("baseline", "adaptive"),
    ("rule_blocker", "adaptive"),
    ("single_k50", "baseline"),
    ("single_k50", "adaptive"),
)


def _index_by_qid(records: Sequence[Dict[str, Any]], label: str) -> Dict[str, Dict[str, Any]]:
    by_qid: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        qid = str(rec["qid"])
        if qid in by_qid:
            raise ValueError(f"[{label}] Duplicate qid found: {qid}")
        by_qid[qid] = rec
    if len(by_qid) != EXPECTED_TEST_N:
        raise ValueError(f"[{label}] Expected {EXPECTED_TEST_N} unique qids, found {len(by_qid)}")
    return by_qid


def _aggregate_system_summary(per_query: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(per_query)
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
    failure_split_pct = {k: (v / n_wrong if n_wrong > 0 else 0.0) for k, v in failure_counts.items()}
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


def _extract_metric_array(per_query: Sequence[Dict[str, Any]], metric: str) -> np.ndarray:
    if metric.startswith("SM_"):
        pct_key = metric.split("_", 1)[1]
        return np.array([float(q["soft_matches"][pct_key]) for q in per_query], dtype=np.float64)
    return np.array([float(q[metric]) for q in per_query], dtype=np.float64)


def _mcnemar_test(arr_a: np.ndarray, arr_b: np.ndarray) -> Dict[str, Any]:
    a_bool = arr_a > 0.5
    b_bool = arr_b > 0.5
    a_only = int(np.sum(a_bool & ~b_bool))
    b_only = int(np.sum(~a_bool & b_bool))
    both = int(np.sum(a_bool & b_bool))
    neither = int(np.sum(~a_bool & ~b_bool))
    n_disc = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": mean_b - mean_a,
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "p_mcnemar": p_val,
        "sig_05": bool(p_val < 0.05),
    }


def _bootstrap_ci_diff(arr_a: np.ndarray, arr_b: np.ndarray, n_bootstrap: int = 10000) -> Tuple[float, float]:
    diffs = arr_b - arr_a
    n = len(diffs)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[idx].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return float(low), float(high)


def _continuous_test(arr_a: np.ndarray, arr_b: np.ndarray) -> Dict[str, Any]:
    diffs = arr_b - arr_a
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    diff_mean = float(np.mean(diffs))

    if np.allclose(diffs, 0.0):
        t_stat, p_ttest = 0.0, 1.0
    else:
        t_res = ttest_rel(arr_b, arr_a)
        t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
        p_ttest = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    ci_low, ci_high = _bootstrap_ci_diff(arr_a, arr_b)
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": diff_mean,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "sig_ttest_05": bool(p_ttest < 0.05),
    }


def _controller_action_counts(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in records:
        for turn in rec.get("turns", []):
            if turn.get("action_type") == "search":
                counts[str(turn.get("controller_action", "continue"))] += 1
    return dict(sorted(counts.items()))


def _numeric_formatting_stats(
    records: Sequence[Dict[str, Any]],
    per_query: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    total = len(records)
    valid_indices = [
        i for i, rec in enumerate(records)
        if extract_number_from_string(str(rec.get("prediction", ""))) is not None
    ]
    n_valid = len(valid_indices)
    valid_em = float(np.mean([per_query[i]["exact_match"] for i in valid_indices])) if n_valid else 0.0
    valid_sm90 = float(np.mean([per_query[i]["soft_matches"]["90"] for i in valid_indices])) if n_valid else 0.0
    return {
        "n_valid_numeric": n_valid,
        "n_non_numeric": total - n_valid,
        "valid_numeric_rate": (n_valid / total) if total else 0.0,
        "em_on_valid_numeric": valid_em,
        "sm90_on_valid_numeric": valid_sm90,
    }


def _mmr_diagnostic(adaptive_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare adaptive's MMR pick (cands[0]) against pure-relevance and pure-novelty picks."""
    redirect_turns = 0
    turns_with_cands = 0
    cand_counts: List[int] = []
    diff_from_pure_rel = 0
    diff_from_pure_nov = 0

    mmr_rels, mmr_hists, mmr_scores = [], [], []
    rel_rels, rel_hists, rel_scores = [], [], []
    nov_rels, nov_hists, nov_scores = [], [], []

    for rec in adaptive_records:
        for turn in rec.get("turns", []):
            if turn.get("action_type") != "search" or turn.get("controller_action") != "redirect":
                continue
            redirect_turns += 1
            cands = turn.get("redirect_candidates") or []
            if not cands:
                continue
            turns_with_cands += 1
            cand_counts.append(len(cands))

            # redirector.py stores redirect_candidates sorted descending by mmr_score.
            mmr_pick = cands[0]
            pure_rel_pick = max(cands, key=lambda c: float(c.get("relevance", 0.0)))
            pure_nov_pick = min(cands, key=lambda c: float(c.get("max_history_sim", 1.0)))

            mmr_q = str(mmr_pick.get("query", "")).strip().lower()
            rel_q = str(pure_rel_pick.get("query", "")).strip().lower()
            nov_q = str(pure_nov_pick.get("query", "")).strip().lower()
            if mmr_q != rel_q:
                diff_from_pure_rel += 1
            if mmr_q != nov_q:
                diff_from_pure_nov += 1

            mmr_rels.append(float(mmr_pick.get("relevance", 0.0)))
            mmr_hists.append(float(mmr_pick.get("max_history_sim", 0.0)))
            mmr_scores.append(float(mmr_pick.get("mmr_score", 0.0)))

            rel_rels.append(float(pure_rel_pick.get("relevance", 0.0)))
            rel_hists.append(float(pure_rel_pick.get("max_history_sim", 0.0)))
            rel_scores.append(float(pure_rel_pick.get("mmr_score", 0.0)))

            nov_rels.append(float(pure_nov_pick.get("relevance", 0.0)))
            nov_hists.append(float(pure_nov_pick.get("max_history_sim", 0.0)))
            nov_scores.append(float(pure_nov_pick.get("mmr_score", 0.0)))

    return {
        "total_redirect_turns": redirect_turns,
        "redirect_turns_with_candidates": turns_with_cands,
        "avg_candidate_count": float(np.mean(cand_counts)) if cand_counts else 0.0,
        "mmr_differs_from_pure_relevance_count": diff_from_pure_rel,
        "mmr_differs_from_pure_relevance_rate": (diff_from_pure_rel / turns_with_cands) if turns_with_cands else 0.0,
        "mmr_differs_from_pure_novelty_count": diff_from_pure_nov,
        "mmr_differs_from_pure_novelty_rate": (diff_from_pure_nov / turns_with_cands) if turns_with_cands else 0.0,
        "mmr_mean": {
            "relevance": float(np.mean(mmr_rels)) if mmr_rels else 0.0,
            "max_history_sim": float(np.mean(mmr_hists)) if mmr_hists else 0.0,
            "mmr_score": float(np.mean(mmr_scores)) if mmr_scores else 0.0,
        },
        "pure_relevance_mean": {
            "relevance": float(np.mean(rel_rels)) if rel_rels else 0.0,
            "max_history_sim": float(np.mean(rel_hists)) if rel_hists else 0.0,
            "mmr_score": float(np.mean(rel_scores)) if rel_scores else 0.0,
        },
        "pure_novelty_mean": {
            "relevance": float(np.mean(nov_rels)) if nov_rels else 0.0,
            "max_history_sim": float(np.mean(nov_hists)) if nov_hists else 0.0,
            "mmr_score": float(np.mean(nov_scores)) if nov_scores else 0.0,
        },
    }


def _per_step_drift(records: Sequence[Dict[str, Any]], scorer: SimilarityScorer) -> Dict[str, Dict[str, float]]:
    """Compute mean query drift (1 - cosine(q, Q0)) by executed search step (1, 2, 3, 4+)."""
    buckets: Dict[str, List[float]] = {"step_1": [], "step_2": [], "step_3": [], "step_4_plus": []}
    for rec in records:
        question = str(rec.get("query", ""))
        exec_queries = [
            str(t.get("executed_query"))
            for t in rec.get("turns", [])
            if t.get("action_type") == "search"
            and t.get("controller_action") != "block_duplicate"
            and t.get("executed_query")
        ]
        if not exec_queries:
            continue
        sims = scorer.batch_similarities(question, exec_queries)
        for idx, sim in enumerate(sims, start=1):
            drift = 1.0 - float(sim)
            key = f"step_{idx}" if idx <= 3 else "step_4_plus"
            buckets[key].append(drift)
    return {
        key: {"n": len(vals), "mean_drift": float(np.mean(vals)) if vals else 0.0}
        for key, vals in buckets.items()
    }


def _compact_trace(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prediction": rec.get("prediction", ""),
        "summary": rec.get("summary", {}),
        "turns": [
            {
                "turn_idx": t.get("turn_idx"),
                "action_type": t.get("action_type"),
                "thought": t.get("thought"),
                "search_query": t.get("search_query"),
                "executed_query": t.get("executed_query"),
                "controller_action": t.get("controller_action"),
                "new_doc_count": t.get("new_doc_count"),
                "new_entity_count": t.get("new_entity_count"),
                "retrieved_entity_ids": t.get("retrieved_entity_ids"),
                "redirect_candidates": t.get("redirect_candidates"),
                "observation_preview": t.get("observation_preview"),
            }
            for t in rec.get("turns", [])
        ],
    }


def _extract_case_studies(
    qids: Sequence[str],
    records_map: Dict[str, Dict[str, Dict[str, Any]]],
    pq_map: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, List[Dict[str, Any]]]:
    wins: List[Tuple[float, str]] = []
    losses_vs_base: List[Tuple[int, float, str]] = []
    shared_stagnation: List[Tuple[int, str]] = []

    for qid in qids:
        b_pq = pq_map["baseline"][qid]
        r_pq = pq_map["rule_blocker"][qid]
        a_pq = pq_map["adaptive"][qid]
        a_rec = records_map["adaptive"][qid]

        a_redirects = sum(
            1 for t in a_rec.get("turns", [])
            if t.get("action_type") == "search" and t.get("controller_action") == "redirect"
        )
        a_stops = sum(
            1 for t in a_rec.get("turns", [])
            if t.get("action_type") == "search" and t.get("controller_action") == "stop"
        )

        if a_pq["exact_match"] == 1.0 and b_pq["exact_match"] == 0.0 and r_pq["exact_match"] == 0.0 and a_redirects >= 1:
            recall_gain = a_pq["accumulated_entity_recall"] - b_pq["accumulated_entity_recall"]
            wins.append((recall_gain, qid))

        if b_pq["exact_match"] == 1.0 and a_pq["exact_match"] == 0.0:
            intervened = 1 if (a_redirects + a_stops) > 0 else 0
            recall_drop = b_pq["accumulated_entity_recall"] - a_pq["accumulated_entity_recall"]
            losses_vs_base.append((intervened, recall_drop, qid))

        if a_pq["exact_match"] == 0.0 and a_redirects >= 1:
            shared_stagnation.append((a_redirects, qid))

    wins.sort(key=lambda x: x[0], reverse=True)
    losses_vs_base.sort(key=lambda x: (x[0], x[1]), reverse=True)
    shared_stagnation.sort(key=lambda x: x[0], reverse=True)

    def _pack(qid: str) -> Dict[str, Any]:
        return {
            "qid": qid,
            "query": records_map["adaptive"][qid].get("query", ""),
            "gt_answer": records_map["adaptive"][qid].get("gt_answer", ""),
            "num_gold_entities": pq_map["adaptive"][qid]["num_gold_entities"],
            "metrics": {
                sys_name: {
                    "exact_match": pq_map[sys_name][qid]["exact_match"],
                    "accumulated_entity_recall": pq_map[sys_name][qid]["accumulated_entity_recall"],
                    "num_search_calls": pq_map[sys_name][qid]["num_search_calls"],
                    "redundant_query_rate": pq_map[sys_name][qid]["redundant_query_rate"],
                    "mean_drift_score": pq_map[sys_name][qid]["mean_drift_score"],
                    "failure_bucket": pq_map[sys_name][qid]["failure_bucket"],
                }
                for sys_name in ("baseline", "rule_blocker", "adaptive")
            },
            "trajectories": {
                sys_name: _compact_trace(records_map[sys_name][qid])
                for sys_name in ("baseline", "rule_blocker", "adaptive")
            },
        }

    return {
        "win_candidates": [_pack(qid) for _, qid in wins[:5]],
        "loss_candidates_vs_baseline": [_pack(qid) for _, _, qid in losses_vs_base[:5]],
        "adaptive_stagnation_failure_candidates": [_pack(qid) for _, qid in shared_stagnation[:5]],
    }


def _write_per_query_jsonl(
    out_dir: Path,
    sys_name: str,
    qids: Sequence[str],
    pq_by_qid: Dict[str, Dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sys_name}_per_query.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for qid in qids:
            row = dict(pq_by_qid[qid])
            # significance_test.py parses soft_match_10.0 via str(float(pct)) lookup.
            compat_sm = {}
            for k, v in row["soft_matches"].items():
                compat_sm[str(k)] = v
                compat_sm[str(float(k))] = v
            row["soft_matches"] = compat_sm
            f.write(json.dumps(row) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired significance tests & diagnostics for 4 TRQA-Wiki2 test runs.")
    parser.add_argument("--single", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--rule", required=True)
    parser.add_argument("--adaptive", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--per_query_dir", default=None)
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    paths = {
        "single_k50": args.single,
        "baseline": args.baseline,
        "rule_blocker": args.rule,
        "adaptive": args.adaptive,
    }
    records_by_sys: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sys_name, path in paths.items():
        records = load_trajectories(path)
        records_by_sys[sys_name] = _index_by_qid(records, sys_name)

    base_qids = list(records_by_sys["baseline"].keys())
    base_qid_set = set(base_qids)
    for sys_name, rec_map in records_by_sys.items():
        if set(rec_map.keys()) != base_qid_set:
            raise ValueError(f"[{sys_name}] QID set differs from baseline!")

    scorer = SimilarityScorer(use_embeddings=True)
    pq_by_sys_list: Dict[str, List[Dict[str, Any]]] = {}
    pq_by_sys_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    summaries: Dict[str, Any] = {}
    numeric_stats: Dict[str, Any] = {}

    for sys_name in ("single_k50", "baseline", "rule_blocker", "adaptive"):
        ordered_recs = [records_by_sys[sys_name][qid] for qid in base_qids]
        pq_list = [compute_query_metrics(rec, qrels, scorer) for rec in ordered_recs]
        pq_by_sys_list[sys_name] = pq_list
        pq_by_sys_map[sys_name] = {row["qid"]: row for row in pq_list}
        summaries[sys_name] = _aggregate_system_summary(pq_list)
        numeric_stats[sys_name] = _numeric_formatting_stats(ordered_recs, pq_list)

    if args.per_query_dir:
        pq_dir = Path(args.per_query_dir)
        for sys_name in ("single_k50", "baseline", "rule_blocker", "adaptive"):
            _write_per_query_jsonl(pq_dir, sys_name, base_qids, pq_by_sys_map[sys_name])

    paired_tests: Dict[str, Dict[str, Any]] = {}
    for sys_a, sys_b in COMPARISON_PAIRS:
        pair_key = f"{sys_a}_vs_{sys_b}"
        pair_res: Dict[str, Any] = {"binary": {}, "continuous": {}}
        for metric in BINARY_METRICS:
            arr_a = _extract_metric_array(pq_by_sys_list[sys_a], metric)
            arr_b = _extract_metric_array(pq_by_sys_list[sys_b], metric)
            pair_res["binary"][metric] = _mcnemar_test(arr_a, arr_b)
        for metric in CONTINUOUS_METRICS:
            arr_a = _extract_metric_array(pq_by_sys_list[sys_a], metric)
            arr_b = _extract_metric_array(pq_by_sys_list[sys_b], metric)
            pair_res["continuous"][metric] = _continuous_test(arr_a, arr_b)
        paired_tests[pair_key] = pair_res

    diagnostics = {
        "controller_actions": {
            "rule_blocker": _controller_action_counts([records_by_sys["rule_blocker"][q] for q in base_qids]),
            "adaptive": _controller_action_counts([records_by_sys["adaptive"][q] for q in base_qids]),
        },
        "numeric_formatting": numeric_stats,
        "mmr_offline": _mmr_diagnostic([records_by_sys["adaptive"][q] for q in base_qids]),
        "per_step_drift": {
            sys_name: _per_step_drift([records_by_sys[sys_name][q] for q in base_qids], scorer)
            for sys_name in ("baseline", "rule_blocker", "adaptive")
        },
    }

    case_studies = _extract_case_studies(base_qids, records_by_sys, pq_by_sys_map)

    payload = {
        "n_paired": len(base_qids),
        "summaries": summaries,
        "paired_significance": paired_tests,
        "diagnostics": diagnostics,
        "case_studies": case_studies,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Summary (n=1,258) ===")
    for sys_name, s in summaries.items():
        print(
            f"{sys_name:13s} | EM={s['exact_match']*100:5.2f}% SM10={s['SM_10']*100:5.2f}% "
            f"SM20={s['SM_20']*100:5.2f}% SM50={s['SM_50']*100:5.2f}% SM90={s['SM_90']*100:5.2f}% "
            f"| Rec={s['accumulated_entity_recall']*100:5.2f}% Calls={s['avg_search_calls']:4.2f} "
            f"Red={s['redundant_query_rate_micro']*100:5.2f}% Drift={s['mean_drift_score']:.3f}"
        )

    print("\n=== Key Paired Significance Tests (p < 0.05) ===")
    for pair_key in ("baseline_vs_rule_blocker", "baseline_vs_adaptive", "rule_blocker_vs_adaptive"):
        print(f"-- {pair_key} --")
        for m, r in paired_tests[pair_key]["binary"].items():
            sig = "*" if r["sig_05"] else "ns"
            print(f"  {m:26s}: {r['mean_a']*100:5.2f}% -> {r['mean_b']*100:5.2f}% (diff={r['diff']*100:+.2f}pp, p_mc={r['p_mcnemar']:.4g} {sig}, a/b={r['a_only']}/{r['b_only']})")
        for m, r in paired_tests[pair_key]["continuous"].items():
            sig_t = "*" if r["sig_ttest_05"] else "ns"
            print(f"  {m:26s}: {r['mean_a']:.4f} -> {r['mean_b']:.4f} (diff={r['diff']:+.4f}, p_t={r['p_ttest']:.4g} {sig_t})")

    print(f"\nSaved full output to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
