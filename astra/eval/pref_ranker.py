"""Embedding + logistic-regression pairwise preference ranker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "astra" / "assets" / "pref_ranker.joblib"


@dataclass
class RankDecision:
    winner: str
    score_a: float
    score_b: float
    method: str = "minilm_logreg"

    def to_dict(self) -> dict:
        return asdict(self)


class PrefRanker:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_PATH
        blob = joblib.load(self.path)
        self.pipe = blob["pipeline"]
        self.emb_model = blob["emb_model"]
        self.name = f"pref_ranker:{self.emb_model}"
        self._encoder = None

    def _enc(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.emb_model)
        return self._encoder

    def decide(self, question: str, answer_a: str, answer_b: str) -> RankDecision:
        enc = self._enc()
        ta = f"Question: {question}\nAnswer: {answer_a}"
        tb = f"Question: {question}\nAnswer: {answer_b}"
        ea, eb = enc.encode([ta, tb], normalize_embeddings=True, show_progress_bar=False)
        ea = np.asarray(ea, dtype=np.float32)
        eb = np.asarray(eb, dtype=np.float32)
        cos = np.array([np.dot(ea, eb)], dtype=np.float32)
        x = np.concatenate([ea, eb, ea - eb, ea * eb, cos]).reshape(1, -1)
        proba = self.pipe.predict_proba(x)[0]
        # classes: check order
        classes = list(self.pipe.named_steps["lr"].classes_)
        # We trained y=1 for winner=a, y=0 for winner=b
        if set(classes) == {0, 1}:
            p_a = float(proba[list(classes).index(1)])
            p_b = 1.0 - p_a
        else:
            p_a = float(proba[0])
            p_b = float(proba[1])
        winner = "a" if p_a >= p_b else "b"
        return RankDecision(winner=winner, score_a=p_a, score_b=p_b)

    def agreement(self, pairs: list[dict[str, Any]], *, limit: int | None = None) -> dict:
        rows = pairs if limit is None else pairs[:limit]
        correct = 0
        used = 0
        details = []
        for row in rows:
            w = str(row.get("winner", "")).lower()
            if w not in {"a", "b"}:
                continue
            d = self.decide(row["question"], row["answer_a"], row["answer_b"])
            ok = d.winner == w
            if ok:
                correct += 1
            used += 1
            details.append(
                {
                    "id": row.get("id"),
                    "gold": w,
                    "pred": d.winner,
                    "correct": ok,
                    "score_a": d.score_a,
                    "score_b": d.score_b,
                }
            )
        return {
            "n_scored": used,
            "agreement": (correct / used) if used else None,
            "correct": correct,
            "judge_model": self.name,
            "method": "minilm_logreg",
            "details": details,
        }
