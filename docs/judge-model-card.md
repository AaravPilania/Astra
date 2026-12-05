# Model card — Astra preference ranker

## Model details

| | |
|---|---|
| Architecture | Sentence-Transformer embeddings + logistic regression |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Classifier | `sklearn.linear_model.LogisticRegression` (C selected on val) |
| Task | Pairwise preference: score Answer A vs Answer B for the same question |
| Artifact | `astra/assets/pref_ranker.joblib` |
| Train script | `scripts/train_pref_ranker.py` |
| Eval script | `scripts/eval_pref_models.py` |

Features per pair: `[emb(q+a), emb(q+b), emb_a−emb_b, emb_a⊙emb_b, cosine]`.

## Intended use

Rank two candidate answers for the same prompt inside Astra’s regression eval.
Not a general chat model. Not a content moderator.

## Training data

| Split | Source | Size |
|---|---|---|
| Train | `nvidia/HelpSteer2` train (pairwise, helpfulness gap ≥ 1) | 4,000 (CPU subsample; see `data/judge/MANIFEST.json`) |
| Val | `nvidia/HelpSteer2` validation | 256 (C-sweep only) |
| Test (held out) | `lmsys/mt_bench_human_judgments` turn=1 decisive winners | 256 |

Deduped by content hash across splits. **MT-Bench is never used for training.**

## Evaluation

Protocol (identical for selected model and baseline):

1. Predict preferred answer for each held-out MT-Bench pair.
2. Compare to human winner.
3. Bootstrap 95% CI over pairs (2,000 resamples, fixed seed in script).

Timestamped artifact: `results/benchmark/judge_eval_20261205T195847Z.json`.

| Model | Agreement | 95% CI |
|---|---|---|
| **pref_ranker MiniLM+LogReg** | **0.5977** | **[0.5391, 0.6562]** |
| Baseline: Qwen2.5-0.5B pairwise logprob | 0.4297 | [0.3711, 0.4922] |

Δ vs baseline **+0.168**. No seed cherry-picking; single pre-registered test split.

Historical rubric-scoring agreement on 24 MT-Bench pairs (different protocol): **0.375** — see `judge_calibration.json`. Do not mix protocols.

## Seeded regression use

`scripts/rescore_with_pref_ranker.py` applies the ranker with tie-aware rules:

- Identical baseline/candidate text → tie (no regression vote)
- Preference margin &lt; 0.05 → tie

After wiring: judge-only detection **0.80** / FAR **0.25**; combined detection **1.00** / FAR **0.25**.

## LoRA attempt (not shipped)

CPU LoRA on `Qwen/Qwen2.5-0.5B-Instruct` (`scripts/train_judge.py`) reached best val_loss **0.6976** at step 100, then rose to **0.876** at step 150. No checkpoint was saved; run killed under budget. History: `results/benchmark/judge_train.json`.

## Limitations

- ~60% MT-Bench agreement — better than the 0.5B baseline, far from SOTA reward models.
- HelpSteer2 val accuracy was only **0.559**; do not overclaim in-domain quality.
- Stochastic sampling (T=0.8) still produces judge false alarms at the suite level.
- English-centric public preference corpora.

## Ethical considerations

Upstream preference data may contain biased or unsafe content.
Do not deploy as a standalone content moderator.

## Reproduce

```bash
python scripts/build_judge_dataset.py
python scripts/train_pref_ranker.py --train-n 4000
python scripts/eval_pref_models.py
python scripts/rescore_with_pref_ranker.py
python scripts/export_frontend_data.py
```
