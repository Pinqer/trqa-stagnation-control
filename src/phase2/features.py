"""Fast CPU trajectory state and 5-signal feature extraction."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

FEATURE_NAMES: List[str] = [
    "new_page_ratio",
    "query_repetition",
    "drift_score",
    "top1_reranker_score",
    "mean_topk_score",
    "turn_ratio",
    "num_unique_entities",
    "num_unique_docs",
    "consecutive_stagnant_turns",
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def extract_doc_id(doc: Dict[str, Any]) -> str:
    """Consistent passage ID extraction across all retriever dict formats."""
    for key in ("id", "doc_id", "passage_id", "docid"):
        val = doc.get(key)
        if val is not None and str(val) != "":
            return str(val)
    title = doc.get("title")
    return str(title).strip() if title is not None else ""


def _extract_entity_id(passage_id: str) -> str:
    parts = str(passage_id).rsplit("-", 1)
    return parts[0] if len(parts) > 1 else str(passage_id)


def _extract_title(doc: Dict[str, Any]) -> str:
    title = doc.get("title")
    if title:
        return str(title).strip().strip('"')
    contents = str(doc.get("contents", ""))
    if "\n" in contents:
        return contents.split("\n", 1)[0].strip().strip('"')
    return ""


class TextEmbedder:
    """CPU sentence embedder (all-MiniLM-L6-v2) with explicit opt-in lexical mode for offline tests."""

    def __init__(self, use_neural: bool = True, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.use_neural = use_neural
        self._model = None
        if use_neural:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")

    def encode_one(self, text: str) -> Any:
        if self._model is not None:
            vec = self._model.encode([text or ""], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
            return vec.astype(np.float32)
        return self._bow_encode(text)

    def encode_many(self, texts: Sequence[str]) -> List[Any]:
        if not texts:
            return []
        if self._model is not None:
            vecs = self._model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            return [v.astype(np.float32) for v in vecs]
        return [self._bow_encode(t) for t in texts]

    def cosine(self, a: Any, b: Any) -> float:
        if isinstance(a, str) and isinstance(b, str) and self._model is None:
            return self._bow_cosine(a, b)
        va = self.encode_one(a) if isinstance(a, str) else a
        vb = self.encode_one(b) if isinstance(b, str) else b
        if self._model is None and isinstance(va, Counter) and isinstance(vb, Counter):
            return self._counter_cosine(va, vb)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom > 0 else 0.0

    @staticmethod
    def _bow_encode(text: str) -> Counter:
        return Counter(_tokenize(text))

    @staticmethod
    def _counter_cosine(ca: Counter, cb: Counter) -> float:
        if not ca or not cb:
            return 0.0
        common = set(ca.keys()) & set(cb.keys())
        dot = sum(ca[k] * cb[k] for k in common)
        na = math.sqrt(sum(v * v for v in ca.values()))
        nb = math.sqrt(sum(v * v for v in cb.values()))
        return dot / (na * nb) if na > 0 and nb > 0 else 0.0

    def _bow_cosine(self, a: str, b: str) -> float:
        return self._counter_cosine(Counter(_tokenize(a)), Counter(_tokenize(b)))


@dataclass
class TrajectoryState:
    """Mutable per-question state tracked across ReAct turns."""

    original_question: str
    max_turns: int = 20
    seen_doc_ids: Set[str] = field(default_factory=set)
    seen_entity_ids: Set[str] = field(default_factory=set)
    discovered_titles: List[str] = field(default_factory=list)
    _seen_titles_lower: Set[str] = field(default_factory=set)
    past_queries: List[str] = field(default_factory=list)
    past_query_vecs: List[Any] = field(default_factory=list)
    question_vec: Optional[Any] = None
    turn_idx: int = 0
    consecutive_stagnant_turns: int = 0
    consecutive_failed_redirects: int = 0

    def preview_novelty(self, docs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        """Compute unseen doc/entity counts WITHOUT mutating state."""
        unseen_docs = set()
        unseen_entities = set()
        for doc in docs:
            pid = extract_doc_id(doc)
            if pid and pid not in self.seen_doc_ids:
                unseen_docs.add(pid)
            eid = _extract_entity_id(pid) if pid else ""
            if eid and eid not in self.seen_entity_ids:
                unseen_entities.add(eid)
        total = len(docs)
        return {
            "new_doc_count": float(len(unseen_docs)),
            "new_entity_count": float(len(unseen_entities)),
            "new_page_ratio": (len(unseen_docs) / total) if total > 0 else 0.0,
        }

    def add_discovered_docs(self, docs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        """Commit seen docs/entities/titles to state and return novelty statistics."""
        new_docs = 0
        new_entities = 0
        for doc in docs:
            pid = extract_doc_id(doc)
            if pid and pid not in self.seen_doc_ids:
                self.seen_doc_ids.add(pid)
                new_docs += 1
            eid = _extract_entity_id(pid) if pid else ""
            if eid and eid not in self.seen_entity_ids:
                self.seen_entity_ids.add(eid)
                new_entities += 1
            title = _extract_title(doc)
            if title and title.lower() not in self._seen_titles_lower:
                self._seen_titles_lower.add(title.lower())
                self.discovered_titles.append(title)

        total = len(docs)
        ratio = (new_docs / total) if total > 0 else 0.0
        if new_docs == 0:
            self.consecutive_stagnant_turns += 1
        else:
            self.consecutive_stagnant_turns = 0

        return {
            "new_doc_count": float(new_docs),
            "new_entity_count": float(new_entities),
            "new_page_ratio": float(ratio),
        }


class TurnFeatureExtractor:
    """Computes the 5 CPU signals every search turn (with optional non-mutating preview)."""

    def __init__(self, embedder: Optional[TextEmbedder] = None) -> None:
        self.embedder = embedder or TextEmbedder(use_neural=True)

    def similarity_to_question(self, state: TrajectoryState, query: str) -> float:
        if state.question_vec is None:
            state.question_vec = self.embedder.encode_one(state.original_question)
        q_vec = self.embedder.encode_one(query)
        return self.embedder.cosine(state.question_vec, q_vec)

    def max_similarity_to_history(self, state: TrajectoryState, query: str) -> float:
        if not state.past_queries:
            return 0.0
        q_vec = self.embedder.encode_one(query)
        return max(self.embedder.cosine(q_vec, prev_vec) for prev_vec in state.past_query_vecs)

    def record_query(self, state: TrajectoryState, query: str) -> None:
        state.past_queries.append(query)
        state.past_query_vecs.append(self.embedder.encode_one(query))

    def extract(
        self,
        state: TrajectoryState,
        query: str,
        docs: Sequence[Dict[str, Any]],
        scores: Sequence[float],
        update_state: bool = True,
    ) -> Dict[str, float]:
        """Compute all 5 CPU signals for the current search turn."""
        query_repetition = self.max_similarity_to_history(state, query)
        question_sim = self.similarity_to_question(state, query)
        drift_score = 1.0 - question_sim

        if update_state:
            novelty_stats = state.add_discovered_docs(docs)
            self.record_query(state, query)
            stagnant_turns = state.consecutive_stagnant_turns
            unique_entities = len(state.seen_entity_ids)
            unique_docs = len(state.seen_doc_ids)
        else:
            novelty_stats = state.preview_novelty(docs)
            stagnant_turns = (state.consecutive_stagnant_turns + 1) if novelty_stats["new_doc_count"] == 0 else 0
            unique_entities = len(state.seen_entity_ids) + int(novelty_stats["new_entity_count"])
            unique_docs = len(state.seen_doc_ids) + int(novelty_stats["new_doc_count"])

        top1_score = float(scores[0]) if scores else 0.0
        mean_topk = float(np.mean(scores)) if scores else 0.0

        return {
            "new_page_ratio": float(novelty_stats["new_page_ratio"]),
            "query_repetition": float(query_repetition),
            "drift_score": float(drift_score),
            "top1_reranker_score": top1_score,
            "mean_topk_score": mean_topk,
            "turn_ratio": float(state.turn_idx) / max(1, state.max_turns),
            "num_unique_entities": float(unique_entities),
            "num_unique_docs": float(unique_docs),
            "consecutive_stagnant_turns": float(stagnant_turns),
            "new_doc_count": float(novelty_stats["new_doc_count"]),
            "new_entity_count": float(novelty_stats["new_entity_count"]),
            "question_similarity": float(question_sim),
        }


def features_to_vector(feat_dict: Dict[str, float]) -> List[float]:
    """Convert feature dict to fixed-order numeric vector matching FEATURE_NAMES."""
    return [float(feat_dict.get(name, 0.0)) for name in FEATURE_NAMES]
