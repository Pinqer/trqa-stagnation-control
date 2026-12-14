"""Part 2B: Drift-aware, total-recall-aware query redirector using Qwen2.5-7B."""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.phase2.features import TextEmbedder, TrajectoryState


REDIRECT_PROMPT_TEMPLATE = """You are assisting a multi-step Wikipedia search agent answering a total-recall question that requires finding ALL relevant entities.
The agent's recent searches are stuck or redundant. Propose {num_candidates} NEW, diverse Wikipedia search queries to discover MISSING relevant entities.

Rules:
- Write short, concrete Wikipedia search phrases (3-8 keywords). Do NOT use negative words like "not", "excluding", or "without".
- Stay strictly on-topic for the Original Question (do NOT drift to unrelated topics).
- Do NOT repeat or slightly rephrase Already Tried Queries.
- Target entities or sub-categories NOT yet covered in Entities Already Found.
- Output ONLY a numbered list (1. ..., 2. ..., etc.), one short search query per line, no explanations.

Original Question: {question}

Entities Already Found ({num_found} unique titles, sample):
{discovered_list}

Already Tried Queries (recent):
{past_queries_list}

New Search Queries:"""


class DriftAwareRedirector:
    """Generates 3-5 candidate follow-up queries and picks the best novelty vs. relevance tradeoff."""

    def __init__(
        self,
        llm_generate_fn: Callable[[str], str],
        embedder: TextEmbedder,
        num_candidates: int = 4,
        alpha: float = 0.6,
        max_discovered_titles: int = 15,
        max_past_queries: int = 6,
    ) -> None:
        self.llm_generate_fn = llm_generate_fn
        self.embedder = embedder
        self.num_candidates = num_candidates
        self.alpha = alpha
        self.max_discovered_titles = max_discovered_titles
        self.max_past_queries = max_past_queries

    def build_prompt(self, state: TrajectoryState, rejected_query: Optional[str] = None) -> str:
        titles = state.discovered_titles[: self.max_discovered_titles]
        discovered_str = ", ".join(titles) if titles else "(none yet)"
        recent_queries = list(state.past_queries[-self.max_past_queries :])
        if rejected_query and rejected_query not in recent_queries:
            recent_queries.append(rejected_query)
        queries_str = "\n".join(f"- {q}" for q in recent_queries) if recent_queries else "- (none)"
        return REDIRECT_PROMPT_TEMPLATE.format(
            num_candidates=self.num_candidates,
            question=state.original_question,
            num_found=len(state.discovered_titles),
            discovered_list=discovered_str,
            past_queries_list=queries_str,
        )

    @staticmethod
    def parse_candidates(raw_output: str) -> List[str]:
        """Parse numbered/bulleted candidate queries from LLM output without mangling Search[...]."""
        candidates: List[str] = []
        seen_lower = set()
        for line in (raw_output or "").splitlines():
            line = line.strip()
            if not line:
                continue
            # Strip leading list markers (e.g., "1. ", "2) ", "- ", "* ").
            cleaned = re.sub(r"^(?:\d+[\.\)]\s*|[-*•]\s*)", "", line).strip()
            # Unwrap optional echoed ReAct prefixes BEFORE stripping quotes/brackets!
            cleaned = re.sub(r"^action\s*\d*\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
            m = re.match(r"^search\[(.+?)\]?$", cleaned, flags=re.IGNORECASE)
            if m:
                cleaned = m.group(1).strip()
            cleaned = cleaned.strip('"\'`[] ')
            if cleaned and len(cleaned) >= 2 and cleaned.lower() not in seen_lower:
                seen_lower.add(cleaned.lower())
                candidates.append(cleaned)
        return candidates

    def score_candidates(
        self,
        state: TrajectoryState,
        candidates: Sequence[str],
        rejected_query: Optional[str] = None,
    ) -> List[Dict[str, float | str]]:
        """Score candidates via MMR-style balance: alpha * sim(q, Q0) - (1-alpha) * max_sim(q, history)."""
        if state.question_vec is None:
            state.question_vec = self.embedder.encode_one(state.original_question)

        past_lower = {q.lower().strip() for q in state.past_queries}
        past_vecs = list(state.past_query_vecs)
        if rejected_query and rejected_query.strip():
            past_lower.add(rejected_query.lower().strip())
            past_vecs.append(self.embedder.encode_one(rejected_query))

        scored: List[Dict[str, float | str]] = []
        for cand in candidates:
            if cand.lower().strip() in past_lower:
                continue
            c_vec = self.embedder.encode_one(cand)
            rel_to_q = self.embedder.cosine(c_vec, state.question_vec)
            max_hist_sim = (
                max(self.embedder.cosine(c_vec, pv) for pv in past_vecs)
                if past_vecs
                else 0.0
            )
            mmr_score = self.alpha * rel_to_q - (1.0 - self.alpha) * max_hist_sim
            scored.append({
                "query": cand,
                "relevance": float(rel_to_q),
                "max_history_sim": float(max_hist_sim),
                "mmr_score": float(mmr_score),
            })

        scored.sort(key=lambda item: float(item["mmr_score"]), reverse=True)
        return scored

    def redirect(
        self,
        state: TrajectoryState,
        rejected_query: Optional[str] = None,
    ) -> Tuple[Optional[str], List[Dict[str, float | str]]]:
        """Generate candidate follow-up queries and return (best_query, scored_candidates)."""
        prompt = self.build_prompt(state, rejected_query=rejected_query)
        raw = self.llm_generate_fn(prompt)
        candidates = self.parse_candidates(raw)[: self.num_candidates + 1]
        scored = self.score_candidates(state, candidates, rejected_query=rejected_query)
        best_query = str(scored[0]["query"]) if scored else None
        return best_query, scored
