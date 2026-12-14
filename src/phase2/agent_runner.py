"""Unified ReAct runner for Baseline, Part 1 Rule-Based Diagnostic, and Part 2 Adaptive Method."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRQA_ROOT = _REPO_ROOT / "src" / "total-recall-qa"
if str(_TRQA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRQA_ROOT))

from c5_task_evaluation.prompts.prompt_templetes import REACT_INSTRUCTION  # noqa: E402

try:
    from utils.general_utils import passages2string  # noqa: E402
except ImportError:
    def passages2string(retrieval_result):  # type: ignore[misc]
        out = ""
        for idx, doc_item in enumerate(retrieval_result):
            if "title" in doc_item:
                text = doc_item["contents"]
                title = doc_item["title"]
            else:
                content = doc_item["contents"]
                title = content.split("\n")[0]
                text = "\n".join(content.split("\n")[1:])
            out += f"Doc {idx+1} (Title: {title}) {text}\n"
        return out

from src.eval.trajectory_logger import TrajectoryLogger, TrajectoryRecord, TurnRecord  # noqa: E402
from src.phase2.controller import LearnedController  # noqa: E402
from src.phase2.features import (  # noqa: E402
    TextEmbedder,
    TrajectoryState,
    TurnFeatureExtractor,
    _extract_entity_id,
    extract_doc_id,
)
from src.phase2.redirector import DriftAwareRedirector  # noqa: E402
from src.phase2.rule_blocker import RuleBasedBlocker  # noqa: E402


# Exact 6-shot HotpotQA ReAct demonstrations used by total-recall-qa's ReAct_Model.
WEBTHINK_SIMPLE6_TEXT = """Question: What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?
Thought 1: I need to search Colorado orogeny, find the area that the eastern sector of the Colorado orogeny extends into, then find the elevation range of the area.
Action 1: Search[Colorado orogeny]
Observation 1: The Colorado orogeny was an episode of mountain building (an orogeny) in Colorado and surrounding areas.
Thought 2: It does not mention the eastern sector. So I need to look up eastern sector.
Action 2: Lookup[eastern sector]
Observation 2: (Result 1 / 1) The eastern sector extends into the High Plains and is called the Central Plains orogeny.
Thought 3: The eastern sector of Colorado orogeny extends into the High Plains. So I need to search High Plains and find its elevation range.
Action 3: Search[High Plains]
Observation 3: High Plains refers to one of two distinct land regions:
Thought 4: I need to instead search High Plains (United States).
Action 4: Search[High Plains (United States)]
Observation 4: The High Plains are a subregion of the Great Plains. From east to west, the High Plains rise in elevation from around 1,800 to 7,000 ft (550 to 2,130 m).
Thought 5: High Plains rise in elevation from around 1,800 to 7,000 ft, so the answer is 1,800 to 7,000 ft.
Action 5: Finish[1,800 to 7,000 ft]

Question: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who Matt Groening named after who?
Thought 1: The question simplifies to "The Simpsons" character Milhouse is named after who. I only need to search Milhouse and find who it is named after.
Action 1: Search[Milhouse]
Observation 1: Milhouse Mussolini Van Houten is a recurring character in the Fox animated television series The Simpsons voiced by Pamela Hayden and created by Matt Groening.
Thought 2: The paragraph does not tell who Milhouse is named after, maybe I can look up "named after".
Action 2: Lookup[named after]
Observation 2: (Result 1 / 1) Milhouse was named after U.S. president Richard Nixon, whose middle name was Milhous.
Thought 3: Milhouse was named after U.S. president Richard Nixon, so the answer is Richard Nixon.
Action 3: Finish[Richard Nixon]

Question: Which documentary is about Finnish rock groups, Adam Clayton Powell or The Saimaa Gesture?
Thought 1: I need to search Adam Clayton Powell and The Saimaa Gesture, and find which documentary is about Finnish rock groups.
Action 1: Search[Adam Clayton Powell]
Observation 1: Could not find [Adam Clayton Powell]. Similar: ['Adam Clayton Powell III', 'Seventh Avenue (Manhattan)', 'Adam Clayton Powell Jr. State Office Building', 'Isabel Washington Powell', 'Adam Powell', 'Adam Clayton Powell (film)', 'Giancarlo Esposito'].
Thought 2: To find the documentary, I can search Adam Clayton Powell (film).
Action 2: Search[Adam Clayton Powell (film)]
Observation 2: Adam Clayton Powell is a 1989 American documentary film directed by Richard Kilberg.
The film is about the rise and fall of influential African-American politician Adam Clayton Powell Jr.[3][4] It was later aired as part of the PBS series The American Experience.
Thought 3: Adam Clayton Powell (film) is a documentary about an African-American politician, not Finnish rock groups. So the documentary about Finnish rock groups must instead be The Saimaa Gesture.
Action 3: Finish[The Saimaa Gesture]

Question: What profession does Nicholas Ray and Elia Kazan have in common?
Thought 1: I need to search Nicholas Ray and Elia Kazan, find their professions, then find the profession they have in common.
Action 1: Search[Nicholas Ray]
Observation 1: Nicholas Ray (born Raymond Nicholas Kienzle Jr., August 7, 1911 – June 16, 1979) was an American film director, screenwriter, and actor best known for the 1955 film Rebel Without a Cause.
Thought 2: Professions of Nicholas Ray are director, screenwriter, and actor. I need to search Elia Kazan next and find his professions.
Action 2: Search[Elia Kazan]
Observation 2: Elia Kazan was an American film and theatre director, producer, screenwriter and actor.
Thought 3: Professions of Elia Kazan are director, producer, screenwriter, and actor. So profession Nicholas Ray and Elia Kazan have in common is director, screenwriter, and actor.
Action 3: Finish[director, screenwriter, actor]

Question: Which magazine was started first Arthur's Magazine or First for Women?
Thought 1: I need to search Arthur's Magazine and First for Women, and find which was started first.
Action 1: Search[Arthur's Magazine]
Observation 1: Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia in the 19th century.
Thought 2: Arthur's Magazine was started in 1844. I need to search First for Women next.
Action 2: Search[First for Women]
Observation 2: First for Women is a woman's magazine published by Bauer Media Group in the USA.[1] The magazine was started in 1989.
Thought 3: First for Women was started in 1989. 1844 (Arthur's Magazine) < 1989 (First for Women), so Arthur's Magazine was started first.
Action 3: Finish[Arthur's Magazine]

Question: Were Pavel Urysohn and Leonid Levin known for the same type of work?
Thought 1: I need to search Pavel Urysohn and Leonid Levin, find their types of work, then find if they are the same.
Action 1: Search[Pavel Urysohn]
Observation 1: Pavel Samuilovich Urysohn (February 3, 1898 – August 17, 1924) was a Soviet mathematician who is best known for his contributions in dimension theory.
Thought 2: Pavel Urysohn is a mathematician. I need to search Leonid Levin next and find its type of work.
Action 2: Search[Leonid Levin]
Observation 2: Leonid Anatolievich Levin is a Soviet-American mathematician and computer scientist.
Thought 3: Leonid Levin is a mathematician and computer scientist. So Pavel Urysohn and Leonid Levin have the same type of work.
Action 3: Finish[yes]

"""


class VLLMClient:
    """OpenAI-compatible client talking to a local vLLM server with timeout, retries, and 400 fallback."""

    def __init__(self, model_name: str, base_url: str = "http://127.0.0.1:8000/v1", api_key: str = "EMPTY") -> None:
        from openai import OpenAI

        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=120.0, max_retries=3)

    def generate(
        self,
        messages: List[Dict[str, str]],
        stop: Optional[List[str]] = None,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> str:
        from openai import BadRequestError

        try:
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                stop=stop,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except BadRequestError:
            # Emergency context trim if dense numeric/multilingual text exceeded max-model-len.
            trimmed = []
            for msg in messages:
                content = msg.get("content", "")
                if len(content) > 7500:
                    head = content[:800]
                    tail = content[-6500:]
                    content = head + "\n[...context trimmed...]\n" + tail
                trimmed.append({**msg, "content": content})
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=trimmed,
                stop=stop,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""


class RetrieverAdapter:
    """Clean BM25 + MiniLM reranker adapter matching total-recall-qa parameters without upstream bugs."""

    def __init__(
        self,
        retriever_name: str,
        index_dir: str,
        corpus_path: str,
        retrieval_topk: int = 3,
        bm25_k1: float = 0.9,
        bm25_b: float = 0.4,
        query_max_length: int = 64,
        reranker_device: str = "cuda",
        first_stage_num: int = 1000,
    ) -> None:
        from pyserini.search.lucene import LuceneSearcher

        self.retriever_name = retriever_name
        self.topk = retrieval_topk
        self.first_stage_num = first_stage_num
        index_path = str(Path(index_dir) / "bm25_index")
        self.searcher = LuceneSearcher(index_path)
        self.searcher.set_bm25(bm25_k1, bm25_b)
        if self.searcher.num_docs == 0 or self.searcher.doc(0).raw() is None:
            raise RuntimeError(f"BM25 index at {index_path} is empty or missing --storeRaw documents.")

        self.cross_encoder = None
        if retriever_name in ("rerank_l6", "rerank_l12"):
            from sentence_transformers import CrossEncoder

            ce_model = (
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
                if retriever_name == "rerank_l6"
                else "cross-encoder/ms-marco-MiniLM-L-12-v2"
            )
            self.cross_encoder = CrossEncoder(ce_model, max_length=query_max_length, device=reranker_device)
        elif retriever_name != "bm25":
            raise ValueError(f"Unsupported retriever_name: {retriever_name}")

    @staticmethod
    def _normalize_raw_doc(raw_doc: Dict[str, Any]) -> Dict[str, Any]:
        content = str(raw_doc.get("contents", ""))
        title = raw_doc.get("title")
        if title is None or str(title).strip() == "":
            title = content.split("\n", 1)[0].strip('"') if "\n" in content else ""
        doc_id = extract_doc_id(raw_doc)
        return {
            "id": doc_id,
            "title": str(title).strip(),
            "contents": content,
        }

    def search(self, query: str, topk: Optional[int] = None) -> Tuple[List[Dict[str, Any]], List[float]]:
        if not query or not query.strip():
            return [], []
        k = topk if topk is not None else self.topk
        stage1_k = self.first_stage_num if self.cross_encoder is not None else k
        hits = self.searcher.search(query, stage1_k)
        if not hits:
            return [], []

        docs = [self._normalize_raw_doc(json.loads(self.searcher.doc(hit.docid).raw())) for hit in hits[:stage1_k]]
        if self.cross_encoder is None:
            bm25_scores = [float(hit.score) for hit in hits[:k]]
            return docs[:k], bm25_scores

        pairs = [(query, d["contents"]) for d in docs]
        raw_scores = self.cross_encoder.predict(pairs, batch_size=64, show_progress_bar=False)
        scores_list = [float(s) for s in raw_scores]
        ranked = sorted(zip(scores_list, docs), key=lambda x: x[0], reverse=True)[:k]
        if not ranked:
            return [], []
        top_scores, top_docs = zip(*ranked)
        return list(top_docs), list(top_scores)


def _parse_thought_and_action(raw_text: str, iter_num: int) -> Tuple[str, Optional[str], str, str]:
    """Parse ReAct Thought and Action[arg] safely (handles echoed prefixes & unnumbered labels)."""
    cleaned = (raw_text or "").strip()
    obs_split = re.search(r"\bObservation\s*\d*\s*:", cleaned, flags=re.IGNORECASE)
    if obs_split:
        cleaned = cleaned[: obs_split.start()].strip()

    action_split = re.split(r"\bAction\s*\d*\s*:", cleaned, maxsplit=1, flags=re.IGNORECASE)
    if len(action_split) == 2:
        thought_part, action_part = action_split[0], action_split[1]
    else:
        lines = cleaned.splitlines()
        thought_part = lines[0] if lines else ""
        action_part = "\n".join(lines[1:]) if len(lines) > 1 else cleaned

    thought = re.sub(r"^Thought\s*\d*\s*:\s*", "", thought_part.strip(), flags=re.IGNORECASE)
    thought = thought.replace("\n", " ").strip()

    m = re.search(r"(\w+)\[([^\]]*?)\]", action_part.replace("\n", " "))
    if not m:
        return thought, None, "", ""

    action_type = m.group(1).lower()
    action_entity = m.group(2).strip()
    if action_type in ("search", "lookup") and not action_entity:
        return thought, None, "", ""
    return thought, f"{m.group(1)}[{action_entity}]", action_type, action_entity


def _parse_forced_finish_answer(raw_text: str) -> str:
    """Extract answer from forced-finish completion without leaking echoed 'Action 21: Finish['."""
    text = (raw_text or "").strip()
    m = re.search(r"\bfinish\[([^\]]*)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Strip any echoed Thought/Action prefix so turn numbers are never mistaken for the answer!
    text = re.sub(r"^(?:Thought\s*\d*\s*:.*?\n)?\s*(?:Action\s*\d*\s*:\s*)?", "", text, flags=re.IGNORECASE | re.DOTALL)
    return text.split("]", 1)[0].splitlines()[0].strip() if text else ""


def _fit_prompt_to_budget(header: str, question_and_history: str, max_chars: int = 12000) -> str:
    """Keep prompt safely within vLLM's --max-model-len 6144 even with dense numeric/Latin tokens."""
    full = header + question_and_history
    if len(full) <= max_chars:
        return full
    first_nl = question_and_history.find("\n")
    q_line = question_and_history[: first_nl + 1] if first_nl != -1 else question_and_history
    hist_tail = question_and_history[len(q_line) :]
    compact_prefix = REACT_INSTRUCTION + q_line
    marker = "[...earlier turns omitted...]\n"
    budget = max(512, max_chars - len(compact_prefix) - len(marker))
    if len(hist_tail) <= budget:
        return compact_prefix + hist_tail
    return compact_prefix + marker + hist_tail[-budget:]


class ControlledReActAgent:
    """Unified ReAct loop supporting baseline, Part 1 rule_blocker, and Part 2 adaptive modes."""

    def __init__(
        self,
        llm_fn: Callable[[List[Dict[str, str]], Optional[List[str]], float, int], str],
        retriever: Any,
        mode: str = "baseline",
        max_iter: int = 20,
        temperature: float = 0.7,
        embedder: Optional[TextEmbedder] = None,
        rule_blocker: Optional[RuleBasedBlocker] = None,
        controller: Optional[LearnedController] = None,
        redirector: Optional[DriftAwareRedirector] = None,
    ) -> None:
        if mode not in ("baseline", "rule_blocker", "adaptive"):
            raise ValueError(f"Invalid mode: {mode}")
        self.llm_fn = llm_fn
        self.retriever = retriever
        self.mode = mode
        self.max_iter = max_iter
        self.temperature = temperature
        self.embedder = embedder or TextEmbedder(use_neural=False)
        self.extractor = TurnFeatureExtractor(embedder=self.embedder)
        self.rule_blocker = rule_blocker or RuleBasedBlocker()
        self.controller = controller or LearnedController()
        self.redirector = redirector or DriftAwareRedirector(
            llm_generate_fn=lambda prompt: self.llm_fn([{"role": "user", "content": prompt}], None, 0.3, 160),
            embedder=self.embedder,
        )

    @staticmethod
    def _construct_lookup_list(page: Optional[str], keyword: str) -> List[str]:
        if not page:
            return []
        sentences = []
        for p in page.split("\n"):
            p = p.strip()
            if p:
                sentences.extend(s.strip() + "." for s in p.split(". ") if s.strip())
        kw = keyword.lower()
        return [s for s in sentences if kw in s.lower()]

    def run_question(self, qid: str, question: str, gt_answer: str, split: str = "val") -> TrajectoryRecord:
        header = REACT_INSTRUCTION + WEBTHINK_SIMPLE6_TEXT
        question_and_history = f"Question: {question}\n"
        state = TrajectoryState(original_question=question, max_turns=self.max_iter)

        current_page: Optional[str] = None
        lookup_kw: Optional[str] = None
        lookup_list: List[str] = []
        lookup_cnt = 0

        turns: List[Dict[str, Any]] = []
        pred_answer: Optional[str] = None
        last_action_type = ""

        for iter_num in range(1, self.max_iter + 1):
            state.turn_idx = iter_num
            stop_seqs = [
                f"\nObservation {iter_num}:",
                f"Observation {iter_num}:",
                "\nObservation:",
                "Observation:",
            ]
            prompt = _fit_prompt_to_budget(header, question_and_history + f"Thought {iter_num}:")
            raw = self.llm_fn(
                [{"role": "user", "content": prompt}],
                stop_seqs,
                self.temperature,
                256,
            )
            thought, action_text, action_type, action_entity = _parse_thought_and_action(raw, iter_num)

            if not action_text:
                obs = "Invalid action format. Output Thought followed by Action: Search[query], Lookup[keyword], or Finish[answer]."
                turns.append(
                    TurnRecord(
                        turn_idx=iter_num,
                        thought=thought,
                        action_type="invalid",
                        action_text="",
                        observation_preview=obs,
                    ).to_dict()
                )
                question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: Invalid[]\nObservation {iter_num}: {obs}\n"
                continue

            last_action_type = action_type
            if action_type == "finish":
                pred_answer = action_entity
                turns.append(
                    TurnRecord(
                        turn_idx=iter_num,
                        thought=thought,
                        action_type="finish",
                        action_text=action_text,
                        observation_preview=f"Finish[{action_entity}]",
                    ).to_dict()
                )
                break

            if action_type == "lookup":
                if lookup_kw != action_entity:
                    lookup_kw = action_entity
                    lookup_list = self._construct_lookup_list(current_page, action_entity)
                    lookup_cnt = 0
                if lookup_cnt >= len(lookup_list):
                    obs = "No more results."
                else:
                    obs = f"(Result {lookup_cnt + 1} / {len(lookup_list)}) {lookup_list[lookup_cnt]}"
                    lookup_cnt += 1
                turns.append(
                    TurnRecord(
                        turn_idx=iter_num,
                        thought=thought,
                        action_type="lookup",
                        action_text=action_text,
                        search_query=action_entity,
                        observation_preview=obs[:240],
                    ).to_dict()
                )
                question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: {action_text}\nObservation {iter_num}: {obs}\n"
                continue

            if action_type == "search":
                proposed_query = action_entity
                executed_query: Optional[str] = proposed_query
                ctrl_action = "continue"
                probs: Optional[Dict[str, float]] = None
                redirect_candidates = None

                # Part 1 Diagnostic: Pre-search duplicate blocking (does NOT call retriever).
                if self.mode == "rule_blocker":
                    blocked, block_msg, rep_sim = self.rule_blocker.check_pre_search(state, proposed_query, self.extractor)
                    if blocked:
                        ctrl_action = "block_duplicate"
                        obs = block_msg or "Blocked duplicate query."
                        turns.append(
                            TurnRecord(
                                turn_idx=iter_num,
                                thought=thought,
                                action_type="search",
                                action_text=action_text,
                                search_query=proposed_query,
                                executed_query=None,
                                controller_action=ctrl_action,
                                controller_features={"query_repetition": rep_sim, "new_page_ratio": 0.0},
                                observation_preview=obs[:240],
                            ).to_dict()
                        )
                        question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: {action_text}\nObservation {iter_num}: {obs}\n"
                        continue

                docs, scores = self.retriever.search(proposed_query)

                if self.mode == "rule_blocker":
                    feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=True)
                    post_blocked, post_msg = self.rule_blocker.check_post_search(feats, proposed_query)
                    if post_blocked:
                        ctrl_action = "block_no_new_docs"
                        obs = post_msg or "No new documents."
                    else:
                        obs = passages2string(docs).replace("\n", " ").strip()
                        current_page = "\n".join(str(d.get("contents", "")) for d in docs)
                        lookup_kw = None

                elif self.mode == "adaptive":
                    # Preview features WITHOUT mutating state so discarded searches never pollute seen_doc_ids/titles!
                    preview_feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=False)
                    ctrl_action, probs = self.controller.decide(preview_feats, state)

                    if ctrl_action == "redirect":
                        best_q, scored_cands = self.redirector.redirect(state, rejected_query=proposed_query)
                        redirect_candidates = scored_cands
                        if best_q:
                            executed_query = best_q
                            docs_r, scores_r = self.retriever.search(best_q)
                            feats = self.extractor.extract(state, best_q, docs_r, scores_r, update_state=True)
                            if feats["new_doc_count"] == 0:
                                state.consecutive_failed_redirects += 1
                            else:
                                state.consecutive_failed_redirects = 0
                            docs, scores = docs_r, scores_r
                            action_text = f"Search[{best_q}]"
                        else:
                            state.consecutive_failed_redirects += 1
                            feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=True)
                        obs = passages2string(docs).replace("\n", " ").strip()
                        current_page = "\n".join(str(d.get("contents", "")) for d in docs)
                        lookup_kw = None

                    elif ctrl_action == "stop":
                        feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=True)
                        obs = passages2string(docs).replace("\n", " ").strip()
                        current_page = "\n".join(str(d.get("contents", "")) for d in docs)
                        doc_ids = [extract_doc_id(d) for d in docs]
                        turns.append(
                            TurnRecord(
                                turn_idx=iter_num,
                                thought=thought,
                                action_type="search",
                                action_text=action_text,
                                search_query=proposed_query,
                                executed_query=executed_query,
                                controller_action="stop",
                                controller_features={**feats, **{f"prob_{k}": v for k, v in probs.items()}},
                                retrieved_doc_ids=doc_ids,
                                retrieved_entity_ids=[_extract_entity_id(pid) for pid in doc_ids],
                                reranker_scores=list(scores),
                                top1_score=float(scores[0]) if scores else None,
                                new_doc_count=int(feats["new_doc_count"]),
                                new_entity_count=int(feats["new_entity_count"]),
                                new_page_ratio=float(feats["new_page_ratio"]),
                                observation_preview=obs[:240],
                            ).to_dict()
                        )
                        question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: {action_text}\nObservation {iter_num}: {obs}\n"
                        break

                    else:
                        feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=True)
                        if feats["new_doc_count"] > 0:
                            state.consecutive_failed_redirects = 0
                        obs = passages2string(docs).replace("\n", " ").strip()
                        current_page = "\n".join(str(d.get("contents", "")) for d in docs)
                        lookup_kw = None

                else:
                    feats = self.extractor.extract(state, proposed_query, docs, scores, update_state=True)
                    obs = passages2string(docs).replace("\n", " ").strip()
                    current_page = "\n".join(str(d.get("contents", "")) for d in docs)
                    lookup_kw = None

                doc_ids = [extract_doc_id(d) for d in docs]
                logged_feats = {**feats, **{f"prob_{k}": v for k, v in probs.items()}} if probs else feats
                turns.append(
                    TurnRecord(
                        turn_idx=iter_num,
                        thought=thought,
                        action_type="search",
                        action_text=action_text,
                        search_query=proposed_query,
                        executed_query=executed_query,
                        controller_action=ctrl_action,
                        controller_features=logged_feats,
                        redirect_candidates=redirect_candidates,
                        retrieved_doc_ids=doc_ids,
                        retrieved_entity_ids=[_extract_entity_id(pid) for pid in doc_ids],
                        reranker_scores=list(scores),
                        top1_score=float(scores[0]) if scores else None,
                        new_doc_count=int(feats["new_doc_count"]),
                        new_entity_count=int(feats["new_entity_count"]),
                        new_page_ratio=float(feats["new_page_ratio"]),
                        observation_preview=obs[:240],
                    ).to_dict()
                )
                question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: {action_text}\nObservation {iter_num}: {obs}\n"
                continue

            obs = "Nice thought." if action_type == "think" else f"Invalid action: {action_text}"
            turns.append(
                TurnRecord(
                    turn_idx=iter_num,
                    thought=thought,
                    action_type=action_type,
                    action_text=action_text,
                    observation_preview=obs,
                ).to_dict()
            )
            question_and_history += f"Thought {iter_num}: {thought}\nAction {iter_num}: {action_text}\nObservation {iter_num}: {obs}\n"

        if pred_answer is None:
            finish_turn = len(turns) + 1
            forced_suffix = (
                f"Thought {finish_turn}: Based on the observations above, I must output the final short numerical answer inside Finish[...].\n"
                f"Action {finish_turn}: Finish["
            )
            forced_prompt = _fit_prompt_to_budget(header, question_and_history + forced_suffix)
            forced = self.llm_fn(
                [{"role": "user", "content": forced_prompt}],
                ["]", "]\n"],
                0.0,
                32,
            )
            pred_answer = _parse_forced_finish_answer(forced)
            turns.append(
                TurnRecord(
                    turn_idx=finish_turn,
                    thought="Forced finish after max_iter or controller stop.",
                    action_type="finish",
                    action_text=f"Finish[{pred_answer}]",
                    observation_preview=f"Finish[{pred_answer}]",
                ).to_dict()
            )

        summary = {
            "num_turns": len(turns),
            "num_search_calls": sum(
                1 for t in turns if t.get("action_type") == "search" and t.get("executed_query")
            ),
            "num_proposed_searches": sum(1 for t in turns if t.get("action_type") == "search"),
            "unique_entities_retrieved": len(state.seen_entity_ids),
            "unique_docs_retrieved": len(state.seen_doc_ids),
            "last_action_type": last_action_type,
        }
        return TrajectoryRecord(
            qid=str(qid),
            query=question,
            gt_answer=str(gt_answer),
            prediction=str(pred_answer),
            system=self.mode,
            split=split,
            turns=turns,
            summary=summary,
        )


def _load_queries_jsonl(path: Path, offset: int = 0, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load queries deduplicated by ID (last-occurrence wins, matching official run_evalution.py)."""
    by_id: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                by_id[str(row["id"])] = row
    rows = list(by_id.values())[offset:]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ReAct Baseline / Rule-Blocker / Adaptive DRA via vLLM.")
    parser.add_argument("--mode", required=True, choices=["baseline", "rule_blocker", "adaptive"])
    parser.add_argument("--dataset_file", required=True, help="TRQA-Wiki2 queries JSONL path.")
    parser.add_argument("--output_jsonl", required=True, help="Output trajectory JSONL path.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--retriever", default="rerank_l6", choices=["bm25", "rerank_l6", "rerank_l12"])
    parser.add_argument("--reranker_device", default="cuda", help="Device for CrossEncoder (cuda or cpu).")
    parser.add_argument("--query_max_length", type=int, default=64, help="CrossEncoder max_length (default 64 matches TRQA repo).")
    parser.add_argument("--index_dir", required=True, help="Directory containing bm25_index.")
    parser.add_argument("--corpus_path", required=True, help="Corpus JSONL path.")
    parser.add_argument("--retrieval_topk", type=int, default=3)
    parser.add_argument("--vllm_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--controller_dir", default=None, help="Optional trained controller dir for --mode adaptive.")
    parser.add_argument("--max_iter", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rule_dup_threshold", type=float, default=0.90)
    parser.add_argument("--no_embeddings", action="store_true")
    args = parser.parse_args()

    logger = TrajectoryLogger(args.output_jsonl)
    completed = logger.load_completed_qids()
    queries = _load_queries_jsonl(Path(args.dataset_file), offset=args.offset, limit=args.limit)
    remaining = [q for q in queries if str(q["id"]) not in completed]
    print(f"[{args.mode}] Total selected: {len(queries)} | Already logged: {len(completed)} | Remaining: {len(remaining)}", flush=True)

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
    embedder = TextEmbedder(use_neural=not args.no_embeddings)
    controller = LearnedController.load(args.controller_dir) if args.controller_dir else LearnedController()

    agent = ControlledReActAgent(
        llm_fn=vllm.generate,
        retriever=retriever,
        mode=args.mode,
        max_iter=args.max_iter,
        temperature=args.temperature,
        embedder=embedder,
        rule_blocker=RuleBasedBlocker(dup_sim_threshold=args.rule_dup_threshold),
        controller=controller,
    )

    failures = 0
    t_start = time.monotonic()
    print(f"[{args.mode}] Retriever & embedder ready. Running {len(remaining)} queries...", flush=True)
    for idx, item in enumerate(remaining, start=1):
        qid = str(item["id"])
        if qid in completed:
            continue
        try:
            rec = agent.run_question(
                qid=qid,
                question=str(item["question"]),
                gt_answer=str(item["answer"]),
                split=args.split,
            )
            logger.log(rec)
            completed.add(qid)
        except Exception as exc:
            failures += 1
            print(f"[{args.mode}] ERROR on qid={qid}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            if failures >= 5 and idx <= 5:
                raise RuntimeError("Aborting early: first 5 consecutive queries failed.") from exc

        if idx == 1 or idx % 5 == 0 or idx == len(remaining):
            elapsed = time.monotonic() - t_start
            print(
                f"[{args.mode}] Progress: {idx}/{len(remaining)} queries processed "
                f"(failures={failures}, elapsed={elapsed:.1f}s, avg={elapsed / idx:.1f}s/q).",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
