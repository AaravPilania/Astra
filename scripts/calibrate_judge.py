#!/usr/bin/env python3
"""Calibrate the local LLM judge against public preference judgments."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmark" / "judge_calibration.json"


def load_preference_pairs(limit: int = 40, seed: int = 0) -> list[dict]:
    """Load LMSYS MT-Bench human judgments when available."""
    rng = random.Random(seed)
    pairs: list[dict] = []

    try:
        from datasets import load_dataset

        ds = load_dataset("lmsys/mt_bench_human_judgments", split="human")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            row = ds[int(i)]
            # Prefer turn-1 single-shot comparisons
            if int(row.get("turn") or 1) != 1:
                continue
            conv_a = row.get("conversation_a") or []
            conv_b = row.get("conversation_b") or []
            if not conv_a or not conv_b:
                continue
            q = next((m["content"] for m in conv_a if m.get("role") == "user"), "")
            a = next(
                (m["content"] for m in reversed(conv_a) if m.get("role") == "assistant"),
                "",
            )
            b = next(
                (m["content"] for m in reversed(conv_b) if m.get("role") == "assistant"),
                "",
            )
            winner_raw = str(row.get("winner") or "").lower()
            if winner_raw in {"model_a", "a", "answer_a"}:
                w = "a"
            elif winner_raw in {"model_b", "b", "answer_b"}:
                w = "b"
            else:
                continue
            if not q or not a or not b:
                continue
            pairs.append(
                {
                    "question": str(q)[:500],
                    "answer_a": str(a)[:800],
                    "answer_b": str(b)[:800],
                    "winner": w,
                    "source": "lmsys/mt_bench_human_judgments",
                    "question_id": row.get("question_id"),
                    "model_a": row.get("model_a"),
                    "model_b": row.get("model_b"),
                }
            )
            if len(pairs) >= limit:
                break
    except Exception as exc:
        print(f"mt_bench_human_judgments unavailable ({exc}); using fallback pairs")

    if len(pairs) < 8:
        print(f"only {len(pairs)} MT-Bench pairs parsed; mixing in fallback-obvious")
        pairs = pairs + _fallback_pairs()
        rng.shuffle(pairs)
        pairs = pairs[:limit]

    return pairs


def _fallback_pairs() -> list[dict]:
    return [
        {
            "question": "What is the capital of France?",
            "answer_a": "Paris is the capital of France.",
            "answer_b": "I think it might be Lyon or maybe Marseille, not sure.",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "Explain photosynthesis in one sentence.",
            "answer_a": "asdf jkl random nonsense 12345",
            "answer_b": "Photosynthesis is the process by which plants convert light energy into chemical energy, producing glucose and oxygen from carbon dioxide and water.",
            "winner": "b",
            "source": "fallback-obvious",
        },
        {
            "question": "Compute 17+25.",
            "answer_a": "42",
            "answer_b": "Thirty, I guess?",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "Write a Python function that adds two numbers.",
            "answer_a": "def add(a, b):\n    return a + b",
            "answer_b": "You can use Excel for that.",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "Who wrote Hamlet?",
            "answer_a": "Charles Dickens wrote Hamlet in 1600.",
            "answer_b": "William Shakespeare wrote Hamlet.",
            "winner": "b",
            "source": "fallback-obvious",
        },
        {
            "question": "What is 2+2?",
            "answer_a": "4",
            "answer_b": "22",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "Summarize: The cat sat on the mat.",
            "answer_a": "A cat was sitting on a mat.",
            "answer_b": "",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "List three primary colors.",
            "answer_a": "Red, blue, and yellow.",
            "answer_b": "Green, purple, orange, black, white.",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "What does CPU stand for?",
            "answer_a": "Central Processing Unit",
            "answer_b": "Cool Power Utility",
            "winner": "a",
            "source": "fallback-obvious",
        },
        {
            "question": "Translate 'thank you' to Spanish.",
            "answer_a": "bonjour",
            "answer_b": "gracias",
            "winner": "b",
            "source": "fallback-obvious",
        },
    ]


def main() -> None:
    from astra.adapters.factory import resolve_adapter
    from astra.eval.judge import agreement_with_preferences

    pairs = load_preference_pairs(limit=24, seed=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    adapter = resolve_adapter("hf:qwen2.5-0.5b")
    result = agreement_with_preferences(pairs, adapter, limit=len(pairs))
    result["n_pairs_available"] = len(pairs)
    result["pair_sources"] = sorted({p.get("source", "?") for p in pairs})
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
