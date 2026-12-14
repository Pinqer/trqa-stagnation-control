"""Turn-by-turn JSONL trajectory logger with crash-safe checkpoint/resume support."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


@dataclass
class TurnRecord:
    """Single step in a multi-turn ReAct trajectory."""

    turn_idx: int
    thought: str
    action_type: str
    action_text: str
    search_query: Optional[str] = None
    executed_query: Optional[str] = None
    controller_action: str = "continue"
    controller_features: Optional[Dict[str, float]] = None
    redirect_candidates: Optional[List[Dict[str, Any]]] = None
    retrieved_doc_ids: List[str] = field(default_factory=list)
    retrieved_entity_ids: List[str] = field(default_factory=list)
    reranker_scores: List[float] = field(default_factory=list)
    top1_score: Optional[float] = None
    new_doc_count: int = 0
    new_entity_count: int = 0
    new_page_ratio: float = 0.0
    observation_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryRecord:
    """Full per-query trajectory and summary metadata."""

    qid: str
    query: str
    gt_answer: str
    prediction: str
    system: str
    split: str
    turns: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrajectoryLogger:
    """Append-only JSONL logger that repairs partial trailing lines and flushes per query."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._sanitize_file()

    def _sanitize_file(self) -> None:
        """Remove any incomplete trailing line left by a Slurm walltime/SIGKILL interruption."""
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            return
        valid_lines: List[str] = []
        had_corrupt = False
        with self.output_path.open("r", encoding="utf-8", errors="replace") as f:
            raw_lines = f.readlines()
        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
                valid_lines.append(stripped + "\n")
            except json.JSONDecodeError:
                had_corrupt = True
        if had_corrupt or (raw_lines and not raw_lines[-1].endswith("\n")):
            tmp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as out:
                out.writelines(valid_lines)
            tmp_path.replace(self.output_path)

    def load_completed_qids(self) -> Set[str]:
        """Return query IDs already logged in output_path."""
        completed: Set[str] = set()
        if not self.output_path.exists():
            return completed
        with self.output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    qid = row.get("qid")
                    if qid is not None:
                        completed.add(str(qid))
                except json.JSONDecodeError:
                    continue
        return completed

    def log(self, record: TrajectoryRecord | Dict[str, Any]) -> None:
        """Append one trajectory record and flush immediately."""
        payload = record.to_dict() if isinstance(record, TrajectoryRecord) else record
        serialized = json.dumps(payload, ensure_ascii=False) + "\n"
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()


def load_trajectories(jsonl_path: str | Path) -> List[Dict[str, Any]]:
    """Read all valid JSONL trajectory records from disk (skipping any corrupt trailing line)."""
    records: List[Dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[trajectory_logger] Warning: skipping malformed JSON at {jsonl_path}:{line_no} ({exc})")
    return records
