"""Part 1 Diagnostic: Rule-based query history blocker (Proposal baseline)."""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

from src.phase2.features import TrajectoryState, TurnFeatureExtractor


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


class RuleBasedBlocker:
    """Blocks duplicate queries or searches that yield zero unseen documents."""

    def __init__(self, dup_sim_threshold: float = 0.90) -> None:
        self.dup_sim_threshold = dup_sim_threshold

    def check_pre_search(
        self,
        state: TrajectoryState,
        query: str,
        extractor: TurnFeatureExtractor,
    ) -> Tuple[bool, Optional[str], float]:
        """Return (is_blocked, message, query_repetition_sim) before executing search."""
        norm_q = _norm(query)
        rep_sim = extractor.max_similarity_to_history(state, query)
        exact_dup = any(_norm(prev) == norm_q for prev in state.past_queries)
        if exact_dup or rep_sim >= self.dup_sim_threshold:
            msg = (
                f"Blocked duplicate search '{query}' (already searched or similarity {rep_sim:.2f} >= "
                f"{self.dup_sim_threshold:.2f}). Try a different search query to find missing entities."
            )
            return True, msg, rep_sim
        return False, None, rep_sim

    @staticmethod
    def check_post_search(features: Dict[str, float], query: str) -> Tuple[bool, Optional[str]]:
        """Return (is_blocked, message) when a search yields zero unseen documents."""
        if features.get("new_page_ratio", 0.0) <= 0.0:
            msg = (
                f"Search '{query}' returned no new unseen documents. "
                "Ignore repeated results and issue a different search query or Finish if all entities are found."
            )
            return True, msg
        return False, None
