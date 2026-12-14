"""Part 2A: Tiny learned CPU controller (continue / redirect / stop)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.phase2.features import FEATURE_NAMES, TrajectoryState, features_to_vector

ACTIONS = ("continue", "redirect", "stop")
ACTION_TO_ID = {name: idx for idx, name in enumerate(ACTIONS)}
ID_TO_ACTION = {idx: name for idx, name in enumerate(ACTIONS)}


class LearnedController:
    """CPU classifier predicting continue / redirect / stop with class-balanced thresholds."""

    def __init__(
        self,
        model_type: str = "logreg",
        redirect_threshold: float = 0.55,
        stop_threshold: float = 0.65,
        min_turns_before_stop: int = 4,
        min_failed_redirects_before_stop: int = 1,
        sklearn_model: Optional[object] = None,
    ) -> None:
        self.model_type = model_type
        self.redirect_threshold = redirect_threshold
        self.stop_threshold = stop_threshold
        self.min_turns_before_stop = min_turns_before_stop
        self.min_failed_redirects_before_stop = min_failed_redirects_before_stop
        self.model = sklearn_model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LearnedController":
        """Train a balanced CPU classifier (Logistic Regression or HistGradientBoosting)."""
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required to train LearnedController.") from exc

        if self.model_type == "logreg":
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ])
        elif self.model_type == "gbdt":
            self.model = HistGradientBoostingClassifier(
                class_weight="balanced",
                max_depth=4,
                max_iter=100,
                random_state=42,
            )
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        self.model.fit(X, y)
        return self

    def predict_probs(self, features: Dict[str, float]) -> Dict[str, float]:
        """Return class probabilities for continue, redirect, stop."""
        if self.model is None:
            return self._heuristic_probs(features)

        vec = np.array([features_to_vector(features)], dtype=np.float32)
        probs_arr = self.model.predict_proba(vec)[0]
        classes = list(self.model.classes_)
        out = {name: 0.0 for name in ACTIONS}
        for cls_id, prob in zip(classes, probs_arr):
            name = ID_TO_ACTION.get(int(cls_id))
            if name is not None:
                out[name] = float(prob)
        return out

    def decide(self, features: Dict[str, float], state: TrajectoryState) -> Tuple[str, Dict[str, float]]:
        """Choose controller action with conservative total-recall stop guardrails (Trap 4)."""
        probs = self.predict_probs(features)

        # Never override the agent's initial exploratory turn before history exists.
        if state.turn_idx <= 1 or not state.past_queries:
            return "continue", probs

        can_stop = (
            state.turn_idx >= self.min_turns_before_stop
            and (
                state.consecutive_failed_redirects >= self.min_failed_redirects_before_stop
                or state.consecutive_stagnant_turns >= 2
            )
        )
        if can_stop and probs["stop"] >= self.stop_threshold:
            return "stop", probs

        if probs["redirect"] >= self.redirect_threshold and probs["redirect"] > probs["continue"]:
            return "redirect", probs

        return "continue", probs

    @staticmethod
    def _heuristic_probs(features: Dict[str, float]) -> Dict[str, float]:
        """Deterministic fallback scoring before a validation-trained checkpoint exists."""
        stagnant = features.get("new_page_ratio", 1.0) <= 0.1 or features.get("query_repetition", 0.0) >= 0.85
        repeated_stagnation = features.get("consecutive_stagnant_turns", 0.0) >= 3.0
        drifted = features.get("drift_score", 0.0) >= 0.65

        if repeated_stagnation:
            return {"continue": 0.10, "redirect": 0.25, "stop": 0.65}
        if stagnant or drifted:
            return {"continue": 0.20, "redirect": 0.70, "stop": 0.10}
        return {"continue": 0.85, "redirect": 0.10, "stop": 0.05}

    def save(self, model_dir: str | Path) -> None:
        """Persist trained sklearn model + threshold config."""
        if self.model is None:
            raise ValueError("Cannot save controller without a trained sklearn model.")
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("joblib is required to save LearnedController.") from exc

        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, out_dir / "controller.joblib")
        meta = {
            "model_type": self.model_type,
            "feature_names": FEATURE_NAMES,
            "redirect_threshold": self.redirect_threshold,
            "stop_threshold": self.stop_threshold,
            "min_turns_before_stop": self.min_turns_before_stop,
            "min_failed_redirects_before_stop": self.min_failed_redirects_before_stop,
        }
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: str | Path) -> "LearnedController":
        """Load trained controller artifact from disk."""
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("joblib is required to load LearnedController.") from exc

        in_dir = Path(model_dir)
        meta = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        model = joblib.load(in_dir / "controller.joblib")
        return cls(
            model_type=meta.get("model_type", "logreg"),
            redirect_threshold=float(meta.get("redirect_threshold", 0.45)),
            stop_threshold=float(meta.get("stop_threshold", 0.65)),
            min_turns_before_stop=int(meta.get("min_turns_before_stop", 4)),
            min_failed_redirects_before_stop=int(meta.get("min_failed_redirects_before_stop", 2)),
            sklearn_model=model,
        )
