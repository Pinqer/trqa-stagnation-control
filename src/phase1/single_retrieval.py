"""Phase 1 Step 1.2: Crash-safe single-step RAG baseline (K=50) via vLLM."""

from __future__ import annotations

import argparse
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.metrics.retrieval_eval_metrics import extract_entity_id  # noqa: E402
from c5_task_evaluation.prompts.prompt_templetes import SYSTEM_PROMPT_SINGLE_RETRIEVAL  # noqa: E402
from src.eval.trajectory_logger import TrajectoryLogger, TrajectoryRecord, TurnRecord  # noqa: E402
from src.phase2.agent_runner import (  # noqa: E402
    RetrieverAdapter,
    VLLMClient,
    _load_queries_jsonl,
    extract_doc_id,
    passages2string,
)


def _parse_think_and_answer(text: str) -> Tuple[str, str]:
    """Extract <think> reasoning and final <answer> (last match if multiple) from model output."""
    raw = text or ""
    think_matches = re.findall(r"<think>(.*?)</think>", raw, flags=re.DOTALL | re.IGNORECASE)
    think = think_matches[0].strip() if think_matches else ""

    ans_matches = re.findall(r"<answer>(.*?)</answer>", raw, flags=re.DOTALL | re.IGNORECASE)
    if ans_matches:
        return think, ans_matches[-1].strip()

    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return think, (lines[-1] if lines else "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 Single-Step Retrieval (K=50) via vLLM.")
    parser.add_argument("--dataset_file", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--retriever", default="rerank_l6", choices=["bm25", "rerank_l6", "rerank_l12"])
    parser.add_argument("--reranker_device", default="cuda")
    parser.add_argument("--query_max_length", type=int, default=512)
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--corpus_path", required=True)
    parser.add_argument("--retrieval_topk", type=int, default=50)
    parser.add_argument("--vllm_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--max_doc_chars", type=int, default=20000)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logger = TrajectoryLogger(args.output_jsonl)
    completed = logger.load_completed_qids()
    queries = _load_queries_jsonl(Path(args.dataset_file), offset=args.offset, limit=args.limit)
    remaining = [q for q in queries if str(q["id"]) not in completed]
    system_name = f"single_k{args.retrieval_topk}"
    print(
        f"[{system_name}] Total selected: {len(queries)} | Already logged: {len(completed)} | Remaining: {len(remaining)}",
        flush=True,
    )
    if not remaining:
        return 0

    vllm = VLLMClient(model_name=args.model_name, base_url=args.vllm_url)
    retriever = RetrieverAdapter(
        retriever_name=args.retriever,
        index_dir=args.index_dir,
        corpus_path=args.corpus_path,
        retrieval_topk=args.retrieval_topk,
        query_max_length=args.query_max_length,
        reranker_device=args.reranker_device,
    )

    failures = 0
    t_start = time.monotonic()
    print(f"[{system_name}] Retriever ready. Running {len(remaining)} queries...", flush=True)

    for idx, item in enumerate(remaining, start=1):
        qid = str(item["id"])
        if qid in completed:
            continue
        question = str(item["question"])
        gt_answer = str(item["answer"])
        try:
            docs, scores = retriever.search(question, topk=args.retrieval_topk)
            doc_ids = [extract_doc_id(d) for d in docs]
            ent_ids = [extract_entity_id(pid) for pid in doc_ids]
            doc_text = passages2string(docs)
            if args.max_doc_chars > 0 and len(doc_text) > args.max_doc_chars:
                doc_text = doc_text[: args.max_doc_chars]

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_SINGLE_RETRIEVAL},
                {"role": "user", "content": f"<information>{doc_text}</information>\n\nQuestion: {question}"},
            ]
            raw_out = vllm.generate(
                messages,
                stop=None,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            think, pred = _parse_think_and_answer(raw_out)

            unique_docs = len(set(doc_ids))
            unique_ents = len(set(ent_ids))
            turn = TurnRecord(
                turn_idx=1,
                thought=think,
                action_type="search",
                action_text=f"Search[{question}]",
                search_query=question,
                executed_query=question,
                controller_action="continue",
                retrieved_doc_ids=doc_ids,
                retrieved_entity_ids=ent_ids,
                reranker_scores=list(scores),
                top1_score=float(scores[0]) if scores else None,
                new_doc_count=unique_docs,
                new_entity_count=unique_ents,
                new_page_ratio=1.0 if doc_ids else 0.0,
                observation_preview=doc_text[:240],
            ).to_dict()

            rec = TrajectoryRecord(
                qid=qid,
                query=question,
                gt_answer=gt_answer,
                prediction=pred,
                system=system_name,
                split=args.split,
                turns=[turn],
                summary={
                    "num_turns": 1,
                    "num_search_calls": 1,
                    "num_proposed_searches": 1,
                    "unique_entities_retrieved": unique_ents,
                    "unique_docs_retrieved": unique_docs,
                    "last_action_type": "finish",
                },
            )
            logger.log(rec)
            completed.add(qid)
        except Exception as exc:
            failures += 1
            print(f"[{system_name}] ERROR on qid={qid}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            if failures >= 5 and idx <= 5:
                raise RuntimeError("Aborting early: first 5 consecutive queries failed.") from exc

        if idx == 1 or idx % 25 == 0 or idx == len(remaining):
            elapsed = time.monotonic() - t_start
            print(
                f"[{system_name}] Progress: {idx}/{len(remaining)} queries processed "
                f"(failures={failures}, elapsed={elapsed:.1f}s, avg={elapsed / idx:.1f}s/q).",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
