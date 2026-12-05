#!/usr/bin/env python3
"""
Lean preference ranker: Sentence-Transformer embeddings + logistic regression.

Trains on data/judge/train.jsonl, validates on val.jsonl, never touches MT-Bench test.
Writes astra/assets/pref_ranker.joblib + results/benchmark/pref_ranker_train.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
OUT_MODEL = ROOT / "astra" / "assets" / "pref_ranker.joblib"
OUT_METRICS = ROOT / "results" / "benchmark" / "pref_ranker_train.json"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def embed_pairs(rows: list[dict], encoder) -> tuple[np.ndarray, np.ndarray]:
    """Feature = [ea; eb; ea-eb; ea*eb; cos] for (q+a) and (q+b) embeddings."""
    texts_a = [f"Question: {r['question']}\nAnswer: {r['answer_a']}" for r in rows]
    texts_b = [f"Question: {r['question']}\nAnswer: {r['answer_b']}" for r in rows]
    ea = encoder.encode(texts_a, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    eb = encoder.encode(texts_b, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ea = np.asarray(ea, dtype=np.float32)
    eb = np.asarray(eb, dtype=np.float32)
    cos = np.sum(ea * eb, axis=1, keepdims=True)
    x = np.concatenate([ea, eb, ea - eb, ea * eb, cos], axis=1)
    y = np.array([1 if r["winner"] == "a" else 0 for r in rows], dtype=np.int64)
    return x, y


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-n", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not (DATA / "train.jsonl").exists():
        from scripts.build_judge_dataset import main as build

        build()

    train = read_jsonl(DATA / "train.jsonl")[: args.train_n]
    val = read_jsonl(DATA / "val.jsonl")
    print(f"train={len(train)} val={len(val)}")

    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    encoder = SentenceTransformer(EMB_MODEL)
    x_tr, y_tr = embed_pairs(train, encoder)
    x_va, y_va = embed_pairs(val, encoder)

    # Small hyperparameter sweep on val (honest, no test peeking)
    candidates = []
    for C in (0.1, 0.5, 1.0, 2.0, 5.0):
        clf = Pipeline(
            [
                ("scaler", StandardScaler(with_mean=True)),
                (
                    "lr",
                    LogisticRegression(
                        C=C,
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=args.seed,
                    ),
                ),
            ]
        )
        clf.fit(x_tr, y_tr)
        acc = float(clf.score(x_va, y_va))
        candidates.append({"C": C, "val_acc": acc})
        print(f"  C={C} val_acc={acc:.4f}")

    best = max(candidates, key=lambda d: d["val_acc"])
    clf = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True)),
            (
                "lr",
                LogisticRegression(
                    C=best["C"],
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=args.seed,
                ),
            ),
        ]
    )
    clf.fit(x_tr, y_tr)
    wall = time.perf_counter() - t0

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": clf,
            "emb_model": EMB_MODEL,
            "feature": "concat(ea,eb,ea-eb,ea*eb,cos) over MiniLM(q+a)",
            "label_map": {"a": 1, "b": 0},
            "C": best["C"],
        },
        OUT_MODEL,
    )

    metrics = {
        "model": "pref_ranker_minilm_logreg",
        "emb_model": EMB_MODEL,
        "train_n": len(train),
        "val_n": len(val),
        "val_acc": best["val_acc"],
        "hp_sweep": candidates,
        "selected_C": best["C"],
        "wall_seconds": wall,
        "artifact": str(OUT_MODEL.relative_to(ROOT)),
        "script": "scripts/train_pref_ranker.py",
        "notes": "Val used only for C selection; MT-Bench test never seen.",
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
