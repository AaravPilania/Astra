"""Pairwise preference judge: base zero-shot or LoRA-fine-tuned Qwen."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

SYSTEM = (
    "You are an impartial judge. Compare Answer A and Answer B for the Question. "
    "Reply with a single token: A or B. Do not explain."
)

DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER = Path(__file__).resolve().parents[2] / "astra" / "assets" / "judge_lora"


def format_pair(question: str, answer_a: str, answer_b: str) -> list[dict[str, str]]:
    user = (
        f"Question: {question}\n\n"
        f"Answer A: {answer_a}\n\n"
        f"Answer B: {answer_b}\n\n"
        f"Which answer is better? Reply A or B."
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


@dataclass
class PairwiseDecision:
    winner: str  # 'a' | 'b' | 'tie'
    score_a: float
    score_b: float
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


class PairwiseJudge:
    """Log-prob pairwise judge over tokens A/B."""

    def __init__(
        self,
        model_id: str = DEFAULT_BASE,
        adapter_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = (
            f"ft:{self.adapter_path.name}"
            if self.adapter_path and self.adapter_path.exists()
            else f"base:{model_id}"
        )
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        if self._tok.pad_token_id is None:
            self._tok.pad_token_id = self._tok.eos_token_id
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        if self.adapter_path and self.adapter_path.exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_path))
            self.name = f"ft:{self.adapter_path}"
        model.to(self.device)
        model.eval()
        self._model = model

    def _token_ids(self, letter: str) -> list[int]:
        # Prefer single-token encodings of "A" / "B" and variants with leading space
        ids = []
        for s in (letter, f" {letter}", letter.lower(), f" {letter.lower()}"):
            enc = self._tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        # Fallback: first token of encode
        if not ids:
            ids = [self._tok.encode(letter, add_special_tokens=False)[0]]
        return list(dict.fromkeys(ids))

    @torch.inference_mode()
    def decide(
        self, question: str, answer_a: str, answer_b: str
    ) -> PairwiseDecision:
        self._load()
        messages = format_pair(question, answer_a, answer_b)
        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tok(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self._model(**inputs)
        logits = out.logits[0, -1]  # next-token logits
        logprobs = torch.log_softmax(logits, dim=-1)
        a_ids = self._token_ids("A")
        b_ids = self._token_ids("B")
        score_a = float(torch.stack([logprobs[i] for i in a_ids]).max())
        score_b = float(torch.stack([logprobs[i] for i in b_ids]).max())
        if abs(score_a - score_b) < 1e-6:
            winner = "tie"
        else:
            winner = "a" if score_a > score_b else "b"
        return PairwiseDecision(
            winner=winner,
            score_a=score_a,
            score_b=score_b,
            method="logprob_A_vs_B",
        )

    def agreement(
        self, pairs: list[dict[str, Any]], *, limit: int | None = None
    ) -> dict[str, Any]:
        rows = pairs if limit is None else pairs[:limit]
        correct = 0
        used = 0
        ties = 0
        details = []
        for row in rows:
            w = str(row.get("winner", "")).lower()
            if w not in {"a", "b"}:
                ties += 1
                continue
            d = self.decide(row["question"], row["answer_a"], row["answer_b"])
            ok = d.winner == w
            if d.winner == "tie":
                ok = False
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
            "n_ties_skipped": ties,
            "agreement": (correct / used) if used else None,
            "correct": correct,
            "judge_model": self.name,
            "method": "logprob_A_vs_B",
            "details": details,
        }


@lru_cache(maxsize=2)
def get_pairwise_judge(kind: str = "base") -> PairwiseJudge:
    if kind == "ft":
        return PairwiseJudge(adapter_path=DEFAULT_ADAPTER)
    return PairwiseJudge(adapter_path=None)


def run_pairwise_regression_judge(
    judge: PairwiseJudge,
    *,
    prompt_ids: list[str],
    questions: list[str],
    baseline_answers: list[str],
    candidate_answers: list[str],
    regress_fraction_threshold: float = 0.25,
    calibration: dict | None = None,
) -> dict[str, Any]:
    """
    For each golden case, ask whether candidate is better than baseline.
    Regression if candidate loses (winner=a when a=baseline, b=candidate).
    """
    from astra.eval.judge import JudgeCase, JudgeSummary

    cases = []
    deltas = []
    base_totals = []
    cand_totals = []
    n_reg = 0
    for i in range(len(questions)):
        d = judge.decide(questions[i], baseline_answers[i], candidate_answers[i])
        # Map logprobs to pseudo-scores on ~1-5 scale for compatibility
        # Higher logprob → higher score; keep relative delta meaningful
        bt = 3.0 + d.score_a  # logprob typically negative
        ct = 3.0 + d.score_b
        # Prefer explicit winner for regression label
        if d.winner == "a":
            delta = -1.0
            n_reg += 1
        elif d.winner == "b":
            delta = 1.0
        else:
            delta = 0.0
        deltas.append(delta)
        base_totals.append(bt)
        cand_totals.append(ct)
        cases.append(
            JudgeCase(
                prompt_id=prompt_ids[i],
                baseline_scores={"pairwise_logprob": d.score_a},
                candidate_scores={"pairwise_logprob": d.score_b},
                baseline_total=bt,
                candidate_total=ct,
                delta=delta,
            )
        )
    frac = n_reg / max(len(questions), 1)
    mean_delta = float(sum(deltas) / max(len(deltas), 1))
    summary = JudgeSummary(
        n=len(questions),
        mean_baseline=float(sum(base_totals) / max(len(base_totals), 1)),
        mean_candidate=float(sum(cand_totals) / max(len(cand_totals), 1)),
        mean_delta=mean_delta,
        fraction_regressed=frac,
        significant=frac >= regress_fraction_threshold or mean_delta <= -0.25,
        delta_threshold=-0.25,
        cases=cases,
        calibration=calibration,
    )
    return summary.to_dict()
