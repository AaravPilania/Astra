# Model card — Astra preference ranker (shipped)

## Model details

| | |
|---|---|
| Architecture | Sentence-Transformer embeddings + logistic regression |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Classifier | `sklearn.linear_model.LogisticRegression` (C=0.1) |
| Task | Pairwise preference: score Answer A vs Answer B for the same question |
| Artifact | `astra/assets/pref_ranker.joblib` |
| Train script | `scripts/train_pref_ranker.py` |
| Eval script | `scripts/eval_all_judges.py` |
| Sweep | `scripts/sweep_pref_ranker.py` → plateau, artifact kept |

Features per pair: `[emb(q+a), emb(q+b), emb_a−emb_b, emb_a⊙emb_b, cosine]`.

## Intended use

Rank two candidate answers for the same prompt inside Astra’s regression eval.
Not a general chat model. Not a content moderator.

## Training data

| Split | Source | Size |
|---|---|---|
| Train | `nvidia/HelpSteer2` train (pairwise, helpfulness gap ≥ 1) | 4,000 |
| Val | `nvidia/HelpSteer2` validation | 256 (selection / C-sweep only) |
| Test (held out) | `lmsys/mt_bench_human_judgments` turn=1 decisive | 256 |

Deduped by content hash. **MT-Bench is never used for training.**

## Evaluation (dual runs)

Protocol:

1. Score each model twice on the same held-out pairs (independent inference passes).
2. Attach bootstrap 95% CIs with seeds 0 and 1 (2,000 resamples each).
3. Point estimates must match across passes for deterministic models.

Latest artifact: `results/benchmark/judge_eval_20261206T002702Z.json`.

| Model | Agreement (both runs) | CI seed0 | CI seed1 |
|---|---|---|---|
| **pref_ranker (shipped)** | **0.5977** | **[0.5391, 0.6562]** | **[0.5352, 0.6562]** |
| LoRA Qwen2.5-0.5B | 0.4453 | [0.3828, 0.5078] | [0.3828, 0.5039] |
| Base pairwise logprob | 0.4297 | [0.3711, 0.4922] | [0.3672, 0.4922] |

**LoRA does not win** (−0.152 vs pref). Pref hyperparam sweep plateaued without replacing the artifact (`pref_ranker_sweep.json`).

## Seeded regression use

Tie-aware rescoring (`scripts/rescore_with_pref_ranker.py`): identical text → tie; margin &lt; 0.05 → tie.
Confirmed twice: combined detection **1.00** / FAR **0.25**; judge-only detection **0.80**.

## Latency

`results/benchmark/latency.json` on **4× CPU, no CUDA**:

- Per-pair p50/p95: **21.5 / 26.8 ms** (64 pairs × 2 runs)
- E2E `qa_model_swap` judge-loop wall p50/p95: **97.6 / 99.4 ms** (16 pairs × 2)

## Completed LoRA judge (not shipped)

`astra/assets/judge_lora/` — best val_loss **0.6911 @ step 250**, full epoch 312 steps on CPU (`judge_train.json`). Held-out agreement **0.445** — better than base **0.430**, far below pref **0.598**. Kept for reproducibility, not selected.

## Limitations

- ~60% MT-Bench agreement — better than 0.5B baselines, far from SOTA reward models.
- Stochastic T=0.8 controls still produce suite-level judge false alarms (FAR 0.25).
- English-centric public preference corpora.

## Reproduce

```bash
python scripts/build_judge_dataset.py
python scripts/train_pref_ranker.py --train-n 4000
python scripts/train_judge.py
python scripts/eval_all_judges.py
python scripts/sweep_pref_ranker.py
python scripts/measure_latency.py --which pref
python scripts/rescore_with_pref_ranker.py
python scripts/export_frontend_data.py
```
