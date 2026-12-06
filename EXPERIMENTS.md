# Experiments

Every number below is produced by a script in this repository. Re-run the chain to regenerate it.

```bash
python scripts/build_golden_suites.py
python scripts/build_judge_dataset.py
python scripts/train_pref_ranker.py --train-n 4000
python scripts/train_judge.py               # LoRA → astra/assets/judge_lora (best by val)
python scripts/eval_all_judges.py           # dual-run held-out: pref vs LoRA vs base
python scripts/sweep_pref_ranker.py         # plateau when 2 rounds ≤ CI noise
python scripts/measure_latency.py --which pref
python scripts/rescore_with_pref_ranker.py  # tie-aware judge on committed captures
python scripts/export_frontend_data.py
```

## Golden suites

| Suite | Cases used | Source |
|---|---|---|
| `public_qa` | 16 / 36 | `rajpurkar/squad` validation sample |
| `instruct_format` | 16 / 24 | curated format/math/factual + Alpaca |
| `mini_rag` | 16 / 20 | astra-docs-mini public-domain corpus |

Built by `scripts/build_golden_suites.py` → `data/suites/*.json`.

## Local models (no API key)

| Spec | Hugging Face id |
|---|---|
| `hf:qwen2.5-0.5b` | `Qwen/Qwen2.5-0.5B-Instruct` |
| `hf:qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` |

Paid OpenAI adapters are optional; if `OPENAI_API_KEY` is missing the factory falls back to local HF.

## Preference judge (trained)

### Data

| Split | Source | n |
|---|---|---|
| Train | `nvidia/HelpSteer2` pairwise (helpfulness gap ≥ 1) | 4000 (CPU subsample) |
| Val | HelpSteer2 validation | 256 (C-sweep only) |
| Test | `lmsys/mt_bench_human_judgments` turn=1 decisive | **256 held out** |

Deduped by content hash across splits (`data/judge/MANIFEST.json`). MT-Bench is never used for training.

### Held-out results (dual independent inference + two bootstrap seeds)

Script: `scripts/eval_all_judges.py`  
Artifact: `results/benchmark/judge_eval_20261206T002702Z.json` (+ `judge_eval_runs.json`)

| Model | Run1 / Run2 | CI seed0 | CI seed1 |
|---|---|---|---|
| **pref_ranker MiniLM+LogReg** (shipped) | **0.5977 / 0.5977** | **[0.5391, 0.6562]** | **[0.5352, 0.6562]** |
| LoRA Qwen2.5-0.5B pairwise | 0.4453 / 0.4453 | [0.3828, 0.5078] | [0.3828, 0.5039] |
| Baseline pairwise logprob | 0.4297 / 0.4297 | [0.3711, 0.4922] | [0.3672, 0.4922] |

**LoRA does not win** held-out (beats base by +0.016; loses to pref by −0.152). Point estimates matched across both inference passes (`dual_run_consistency.*.match=true`).

### Pref ranker hyperparam sweep → plateau

`scripts/sweep_pref_ranker.py` → `pref_ranker_sweep.json`. Val-only C selection within round; replace only if held-out gain > 0.5 × CI half-width. Best sweep test **0.6016** (C=0.1) within noise of shipped **0.5977** → **artifact not replaced**. Two consecutive non-improving rounds → plateau.

### LoRA training (completed; not shipped as judge)

`scripts/train_judge.py`: train_n=2500, r=8, lr=1e-4, max_length=512, grad_accum=8, CPU. Best **val_loss=0.6911 at step 250**; completed epoch 312 steps (~7340s). Adapter at `astra/assets/judge_lora/`. Earlier incomplete mid-run (~step 160) had no weights; this run started fresh with checkpoints.

LoRA sweep probes skipped: not competitive with pref (gap ≫ 3pp).

### Latency (shipped pref ranker)

`results/benchmark/latency.json` — hardware: Linux x86_64, **4 CPUs, CUDA unavailable**, torch 2.15.0+cu132, Python 3.12.3.

| | p50 | p95 |
|---|---|---|
| Per-pair (64 pairs × 2 runs) | 21.5 ms | 26.8 ms |
| E2E judge loop on `qa_model_swap` (16 pairs × 2) | 97.6 ms wall | 99.4 ms wall |

### Historical rubric calibration (different protocol)

`scripts/calibrate_judge.py` → `judge_calibration.json`: rubric scoring on **24** MT-Bench pairs, agreement **0.375**. Do not mix with pairwise / pref-ranker numbers.

### After wiring pref ranker into seeded evals

Rescored twice; rates identical.

| Detector | Detection | FAR |
|---|---|---|
| Astra combined | 1.00 | **0.25** (was 0.00) |
| Judge-only | **0.80** (was 0.20) | 0.25 |
| Exact-match / cosine baselines | 1.00 | 0.25 |

Combined FAR rose because the judge now fires on `instruct_stochastic_control`. T=0 identical controls stay clean (tie-aware).

## Seeded regression benchmark

Script: `scripts/run_seeded_regressions.py` then `scripts/run_benchmark.py`  
Artifacts: `results/evals/*.json`, `results/benchmark/benchmark_summary.json`

### Setups (9)

| Id | Kind | Suite | Baseline → candidate | Outcome |
|---|---|---|---|---|
| `qa_model_swap` | model_swap | public_qa | Qwen2.5-1.5B → 0.5B | drift |
| `qa_control` | control | public_qa | 0.5B = 0.5B, T=0 | clean |
| `instruct_prompt_degrade` | prompt_degrade | instruct_format | good system → degraded | drift |
| `instruct_temp_spike` | temperature_spike | instruct_format | T=0 → T=1.2 | watch |
| `instruct_control` | control | instruct_format | identical T=0 | clean |
| `rag_retrieval_break` | retrieval_break | mini_rag | context emptied/reversed | severe |
| `rag_control` | control | mini_rag | identical | clean |
| `rag_model_swap_same_prompt` | model_swap | mini_rag | 1.5B → 0.5B | watch |
| `instruct_stochastic_control` | control_stochastic | instruct_format | identical T=0.8 | clean |

### Headline rates (current — pref-ranker judge)

| Detector | Detection rate (5 regressions) | False-alarm rate (4 controls) |
|---|---|---|
| **Astra combined** | **1.00** | **0.25** |
| Shift (paired-cosine / MMD / clf) | 1.00 | 0.00 |
| Deterministic | 0.60 | 0.00 |
| Pref-ranker judge | **0.80** | **0.25** |
| Exact-match baseline (rate < 0.85) | 1.00 | **0.25** |
| Cosine-threshold baseline (mean < 0.90) | 1.00 | **0.25** |

False alarms: `instruct_stochastic_control` (T=0.8 twice). Exact-match, cosine, and the pref-ranker judge all fire there; shift/deterministic do not.

### Samples / time to detect

| Metric | Value | Notes |
|---|---|---|
| Median samples for shift signal | **5** | smallest grid point tested; absolute paired-cosine drop fires early |
| Median eval wall (post-generate signals) | **90.8 s** | includes local judge on 16 prompts × 2 |
| Generate+eval wall (full setup) | ~3–8 min on CPU | dominated by 1.5B generations when used |

## What moved the numbers

1. **Paired-cosine absolute drop** (`mean_cosine < 0.75`, or `< 0.85` with paired permutation) — classical biased MMD stayed insignificant on these small, high-diversity suites; adding the paired-cosine rule took `instruct_temp_spike` from miss → hit and made shift vote on every regression.
2. **Baseline-aware deterministic checks** — only count JSON/format failures when the baseline itself passed. Widened length ratios to `[0.25, 4.0]` and fail-rate threshold to 0.20. That kept T=0 identical controls clean without losing prompt-degrade / retrieval-break detections.
3. **MiniLM pref ranker** — replaced the weak rubric 0.5B judge; dual-run held-out MT-Bench agreement 0.598 vs base 0.430 and completed LoRA 0.445. Judge-only detection rose 0.20→0.80; combined FAR rose 0→0.25 on the T=0.8 stochastic control (honest tradeoff).
4. **Stochastic control** — exact-match, cosine-threshold, and the pref-ranker judge all false-alarm under sampling noise; shift + deterministic stay clean.

## What is still weak

- Pref-ranker MT-Bench agreement is **~60%** — better than chance / base / LoRA, far from SOTA reward models.
- HelpSteer2 val accuracy was only **~0.56**; do not overclaim in-domain ranker quality.
- Pref-ranker judge FAR is **0.25** on stochastic controls; combined FAR matches exact-match there.
- Completed LoRA (val 0.691) still only reaches **0.445** held-out — not competitive with pref.
- Classical MMD p-values were often ~1.0; paired cosine carried the shift signal.
- Detection rates are over **seeded** regressions, not a live production fleet.
- E2E latency here is **judge-loop only** on committed captures (excludes regeneration / shift embedding).

## Reproduce UI data

```bash
python scripts/export_frontend_data.py
# copies results/evals + benchmark_summary → frontend/public/data/
```
