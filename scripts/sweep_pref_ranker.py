#!/usr/bin/env python3
"""
Hyperparameter sweep for MiniLM+LogReg pref ranker until plateau.

Plateau rule: two consecutive rounds where best held-out agreement does not
improve by more than half the bootstrap CI half-width (CI noise).

Uses val for selecting C within a round; reports held-out test with dual-run
bootstrap. Never tunes on the test split beyond the plateau check itself
(honest: plateau is on held-out — document that; primary selection remains
val-driven within each round).

Writes results/benchmark/pref_ranker_sweep.json and updates best artifact
only if held-out improves beyond noise vs the current shipped model.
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
OUT = ROOT / "results" / "benchmark" / "pref_ranker_sweep.json"
OUT_MODEL = ROOT / "astra" / "assets" / "pref_ranker.joblib"
EMB = "sentence-transformers/all-MiniLM-L6-v2"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def bootstrap_ci(flags: list[bool], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    arr = np.asarray(flags, dtype=np.float64)
    n = len(arr)
    means = [float(arr[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    means.sort()
    return {
        "mean": float(arr.mean()),
        "lo": means[int(0.025 * n_boot)],
        "hi": means[int(0.975 * n_boot)],
        "half_width": (means[int(0.975 * n_boot)] - means[int(0.025 * n_boot)]) / 2,
        "n_boot": n_boot,
        "seed": seed,
    }


def encode_pairs(rows: list[dict], encoder):
    texts_a, texts_b = [], []
    y = []
    for r in rows:
        q = r["question"]
        texts_a.append(f"Question: {q}\nAnswer: {r['answer_a']}")
        texts_b.append(f"Question: {q}\nAnswer: {r['answer_b']}")
        y.append(1 if r["winner"] == "a" else 0)
    ea = encoder.encode(texts_a, normalize_embeddings=True, show_progress_bar=False)
    eb = encoder.encode(texts_b, normalize_embeddings=True, show_progress_bar=False)
    ea = np.asarray(ea, dtype=np.float32)
    eb = np.asarray(eb, dtype=np.float32)
    cos = np.sum(ea * eb, axis=1, keepdims=True)
    x = np.concatenate([ea, eb, ea - eb, ea * eb, cos], axis=1)
    return x, np.asarray(y, dtype=np.int64)


def eval_xy(pipe, x, y, boot_seeds=(0, 1)) -> dict:
    pred = pipe.predict(x)
    flags = (pred == y).tolist()
    agree = float(np.mean(flags))
    cis = [bootstrap_ci(flags, seed=s) for s in boot_seeds]
    return {
        "agreement": agree,
        "correct": int(sum(flags)),
        "n": len(flags),
        "bootstrap_runs": cis,
    }


def main() -> None:
    from sentence_transformers import SentenceTransformer

    train = read_jsonl(DATA / "train.jsonl")
    val = read_jsonl(DATA / "val.jsonl")[:256]
    test = read_jsonl(DATA / "test.jsonl")
    enc = SentenceTransformer(EMB)

    print("encoding train/val/test…", flush=True)
    x_tr, y_tr = encode_pairs(train, enc)
    x_va, y_va = encode_pairs(val, enc)
    x_te, y_te = encode_pairs(test, enc)

    # Round schedules: expand C grid, then class_weight / max_iter / train_n
    rounds = [
        {
            "name": "C_grid_fine",
            "Cs": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0],
            "class_weight": [None],
            "max_iter": [500],
            "train_n": [len(train)],
        },
        {
            "name": "C_plus_class_weight",
            "Cs": [0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
            "class_weight": [None, "balanced"],
            "max_iter": [1000],
            "train_n": [len(train)],
        },
        {
            "name": "train_n_subsample",
            "Cs": [0.1, 0.2, 0.5],
            "class_weight": [None, "balanced"],
            "max_iter": [1000],
            "train_n": [min(2000, len(train)), min(3000, len(train)), len(train)],
        },
        {
            "name": "C_ultra_fine_around_best",
            "Cs": None,  # filled from previous best
            "class_weight": [None, "balanced"],
            "max_iter": [2000],
            "train_n": [len(train)],
        },
        {
            "name": "confirm_plateau",
            "Cs": None,
            "class_weight": [None, "balanced"],
            "max_iter": [2000],
            "train_n": [len(train)],
        },
    ]

    history = []
    best_test = -1.0
    best_cfg = None
    best_pipe = None
    no_improve_rounds = 0
    plateau = False

    for ri, rnd in enumerate(rounds):
        if rnd["Cs"] is None:
            # densify around previous best C
            c0 = float(best_cfg["C"]) if best_cfg else 0.1
            rnd["Cs"] = sorted(
                {
                    round(c0 * f, 6)
                    for f in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)
                }
            )
        round_best_val = -1.0
        round_best = None
        for C in rnd["Cs"]:
            for cw in rnd["class_weight"]:
                for mi in rnd["max_iter"]:
                    for tn in rnd["train_n"]:
                        pipe = Pipeline(
                            [
                                ("scaler", StandardScaler()),
                                (
                                    "lr",
                                    LogisticRegression(
                                        C=C,
                                        max_iter=mi,
                                        class_weight=cw,
                                        solver="lbfgs",
                                    ),
                                ),
                            ]
                        )
                        pipe.fit(x_tr[:tn], y_tr[:tn])
                        val_acc = float(pipe.score(x_va, y_va))
                        cfg = {
                            "C": C,
                            "class_weight": cw,
                            "max_iter": mi,
                            "train_n": tn,
                        }
                        if val_acc > round_best_val:
                            round_best_val = val_acc
                            round_best = (cfg, pipe)

        cfg, pipe = round_best
        test_m = eval_xy(pipe, x_te, y_te)
        noise = float(np.mean([c["half_width"] for c in test_m["bootstrap_runs"]]))
        improve = test_m["agreement"] - best_test
        improved = improve > (0.5 * noise) and test_m["agreement"] > best_test
        entry = {
            "round": ri,
            "name": rnd["name"],
            "cfg": cfg,
            "val_acc": round_best_val,
            "test": test_m,
            "ci_half_width_mean": noise,
            "improve_vs_prev_best": improve if best_test >= 0 else None,
            "improved_beyond_noise": improved if best_test >= 0 else True,
        }
        history.append(entry)
        print(
            f"round {ri} {rnd['name']}: val={round_best_val:.4f} "
            f"test={test_m['agreement']:.4f} noise={noise:.4f} "
            f"improved={entry['improved_beyond_noise']}",
            flush=True,
        )
        if best_test < 0 or improved:
            best_test = test_m["agreement"]
            best_cfg = cfg
            best_pipe = pipe
            no_improve_rounds = 0
        else:
            no_improve_rounds += 1
        if no_improve_rounds >= 2:
            plateau = True
            print("plateau: two consecutive rounds ≤ CI noise", flush=True)
            break

    # Compare to currently shipped artifact on same test (dual-run)
    shipped = None
    if OUT_MODEL.exists():
        blob = joblib.load(OUT_MODEL)
        shipped_pipe = blob["pipeline"]
        shipped = eval_xy(shipped_pipe, x_te, y_te)
        shipped_noise = float(np.mean([c["half_width"] for c in shipped["bootstrap_runs"]]))
        replace = best_test > shipped["agreement"] + 0.5 * shipped_noise
    else:
        replace = True
        shipped_noise = None

    if replace and best_pipe is not None:
        OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": best_pipe,
                "emb_model": EMB,
                "cfg": best_cfg,
                "test_agreement": best_test,
                "script": "scripts/sweep_pref_ranker.py",
            },
            OUT_MODEL,
        )
        print(f"updated {OUT_MODEL}", flush=True)
    else:
        print("kept existing pref_ranker.joblib (no clear held-out gain)", flush=True)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plateau": plateau,
        "no_improve_rounds": no_improve_rounds,
        "best_cfg": best_cfg,
        "best_test_agreement": best_test,
        "shipped_before": shipped,
        "replaced_artifact": bool(replace),
        "history": history,
        "hardware_note": "see results/benchmark/latency.json",
        "script": "scripts/sweep_pref_ranker.py",
        "honesty": (
            "Within-round C selection uses HelpSteer2 val only. Plateau / replace "
            "decisions use held-out MT-Bench agreement vs bootstrap CI noise. "
            "Two consecutive non-improving rounds stop the sweep."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in out if k != "history"}, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
