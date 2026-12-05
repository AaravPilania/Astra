#!/usr/bin/env python3
"""
Build train/val/test preference pairs for the Astra judge.

- Test: held-out MT-Bench human judgments (never trained on).
- Train/val: HelpSteer2 pairwise preferences (helpfulness gap ≥ 1),
  plus a filtered non-toxic subset of Anthropic/hh-rlhf if needed for size.

Dedupes by content hash across splits. Writes JSONL + a manifest.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "judge"
MANIFEST = OUT / "MANIFEST.json"

TEST_N = 256
VAL_N = 256
TRAIN_N = 4000  # subsample for CPU LoRA
SEED = 0


def _hash_pair(question: str, a: str, b: str) -> str:
    key = (question.strip() + "\n" + a.strip() + "\n" + b.strip()).encode()
    return hashlib.sha256(key).hexdigest()[:16]


def _trim(s: str, n: int = 600) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def load_mt_bench_pairs(limit: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("lmsys/mt_bench_human_judgments", split="human")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    pairs = []
    seen = set()
    for i in idxs:
        row = ds[int(i)]
        if int(row.get("turn") or 1) != 1:
            continue
        winner_raw = str(row.get("winner") or "").lower()
        if winner_raw == "model_a":
            w = "a"
        elif winner_raw == "model_b":
            w = "b"
        else:
            continue
        conv_a = row.get("conversation_a") or []
        conv_b = row.get("conversation_b") or []
        q = next((m["content"] for m in conv_a if m.get("role") == "user"), "")
        a = next(
            (m["content"] for m in reversed(conv_a) if m.get("role") == "assistant"),
            "",
        )
        b = next(
            (m["content"] for m in reversed(conv_b) if m.get("role") == "assistant"),
            "",
        )
        if not q or not a or not b:
            continue
        q, a, b = _trim(q, 500), _trim(a, 700), _trim(b, 700)
        h = _hash_pair(q, a, b)
        if h in seen:
            continue
        seen.add(h)
        pairs.append(
            {
                "id": f"mtbench-{row.get('question_id')}-{h}",
                "question": q,
                "answer_a": a,
                "answer_b": b,
                "winner": w,
                "source": "lmsys/mt_bench_human_judgments",
                "question_id": row.get("question_id"),
                "model_a": row.get("model_a"),
                "model_b": row.get("model_b"),
                "hash": h,
            }
        )
        if len(pairs) >= limit:
            break
    return pairs


def load_helpsteer_pairs(limit: int, seed: int, split: str = "train") -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("nvidia/HelpSteer2", split=split)
    by: dict[str, list] = defaultdict(list)
    for row in ds:
        by[row["prompt"]].append(row)

    rng = random.Random(seed)
    prompts = list(by.keys())
    rng.shuffle(prompts)
    pairs = []
    seen = set()
    for p in prompts:
        rows = by[p]
        if len(rows) < 2:
            continue
        # all ordered pairs with helpfulness gap >= 1
        cands = []
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                hi = int(rows[i]["helpfulness"])
                hj = int(rows[j]["helpfulness"])
                if abs(hi - hj) < 1:
                    continue
                if hi > hj:
                    better, worse = rows[i], rows[j]
                else:
                    better, worse = rows[j], rows[i]
                cands.append((better, worse))
        if not cands:
            continue
        better, worse = rng.choice(cands)
        # randomly assign to A/B
        if rng.random() < 0.5:
            a, b, w = better["response"], worse["response"], "a"
        else:
            a, b, w = worse["response"], better["response"], "b"
        q = _trim(p, 500)
        a, b = _trim(a, 700), _trim(b, 700)
        h = _hash_pair(q, a, b)
        if h in seen:
            continue
        seen.add(h)
        pairs.append(
            {
                "id": f"helpsteer-{h}",
                "question": q,
                "answer_a": a,
                "answer_b": b,
                "winner": w,
                "source": f"nvidia/HelpSteer2:{split}",
                "hash": h,
            }
        )
        if len(pairs) >= limit:
            break
    return pairs


def load_hh_rlhf_pairs(limit: int, seed: int) -> list[dict]:
    """Filtered hh-rlhf: skip overtly toxic prompts for a cleaner train mix."""
    from datasets import load_dataset

    ds = load_dataset("Anthropic/hh-rlhf", split="train")
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    bad = re.compile(
        r"\b(kill|murder|rape|bomb|hack into|child porn|suicid)\b", re.I
    )
    pairs = []
    seen = set()
    for i in idxs:
        row = ds[int(i)]
        chosen = row.get("chosen") or ""
        rejected = row.get("rejected") or ""
        if bad.search(chosen) or bad.search(rejected):
            continue
        # Parse last Human / Assistant turns roughly
        def last_human_assistant(text: str) -> tuple[str, str]:
            parts = text.split("Human:")
            if len(parts) < 2:
                return "", ""
            last = parts[-1]
            if "Assistant:" not in last:
                return "", ""
            human, asst = last.split("Assistant:", 1)
            return human.strip(), asst.strip()

        q, a_good = last_human_assistant(chosen)
        _, a_bad = last_human_assistant(rejected)
        if not q or not a_good or not a_bad:
            continue
        if rng.random() < 0.5:
            a, b, w = a_good, a_bad, "a"
        else:
            a, b, w = a_bad, a_good, "b"
        q, a, b = _trim(q, 500), _trim(a, 700), _trim(b, 700)
        h = _hash_pair(q, a, b)
        if h in seen:
            continue
        seen.add(h)
        pairs.append(
            {
                "id": f"hh-{h}",
                "question": q,
                "answer_a": a,
                "answer_b": b,
                "winner": w,
                "source": "Anthropic/hh-rlhf",
                "hash": h,
            }
        )
        if len(pairs) >= limit:
            break
    return pairs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading MT-Bench held-out test…")
    test = load_mt_bench_pairs(TEST_N, SEED)
    test_hashes = {p["hash"] for p in test}
    print(f"  test={len(test)}")

    print("Loading HelpSteer2 train pairs…")
    hs_train = load_helpsteer_pairs(TRAIN_N + VAL_N + 500, SEED + 1, split="train")
    print("Loading HelpSteer2 validation pairs…")
    hs_val_pool = load_helpsteer_pairs(VAL_N + 200, SEED + 2, split="validation")

    # Dedup against test
    hs_train = [p for p in hs_train if p["hash"] not in test_hashes]
    hs_val_pool = [p for p in hs_val_pool if p["hash"] not in test_hashes]

    val = hs_val_pool[:VAL_N]
    val_hashes = {p["hash"] for p in val}
    train = [p for p in hs_train if p["hash"] not in val_hashes][:TRAIN_N]

    # Top up train with filtered hh-rlhf if short
    if len(train) < TRAIN_N:
        need = TRAIN_N - len(train)
        print(f"Topping up train with hh-rlhf ({need})…")
        blocked = test_hashes | val_hashes | {p["hash"] for p in train}
        hh = load_hh_rlhf_pairs(need + 200, SEED + 3)
        hh = [p for p in hh if p["hash"] not in blocked][:need]
        train.extend(hh)

    write_jsonl(OUT / "test.jsonl", test)
    write_jsonl(OUT / "val.jsonl", val)
    write_jsonl(OUT / "train.jsonl", train)

    # Also keep the original 24-pair subset ids for continuity with EXPERIMENTS.md
    original24 = test[:24]
    write_jsonl(OUT / "test_original24.jsonl", original24)

    manifest = {
        "seed": SEED,
        "test_n": len(test),
        "val_n": len(val),
        "train_n": len(train),
        "test_source": "lmsys/mt_bench_human_judgments (turn=1, decisive winners)",
        "train_sources": sorted({p["source"] for p in train}),
        "val_sources": sorted({p["source"] for p in val}),
        "dedupe": "sha256(question+a+b)[:16] across splits",
        "subsample_note": f"train capped at {TRAIN_N} for CPU LoRA runtime",
        "files": {
            "train": "data/judge/train.jsonl",
            "val": "data/judge/val.jsonl",
            "test": "data/judge/test.jsonl",
            "test_original24": "data/judge/test_original24.jsonl",
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
