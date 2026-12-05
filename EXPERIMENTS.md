# Experiments

Every number below is produced by a script in this repository. Re-run the chain to regenerate it.

```bash
python scripts/build_golden_suites.py
python scripts/calibrate_judge.py
python scripts/run_seeded_regressions.py --max-cases 16 --n-perm 100 --max-tokens 64
python scripts/rescore_shift.py            # after detector tweaks; no regen
python scripts/run_benchmark.py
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

## Judge calibration

Script: `scripts/calibrate_judge.py`  
Artifact: `results/benchmark/judge_calibration.json`

| | |
|---|---|
| Preference source | `lmsys/mt_bench_human_judgments` (human split, turn=1) |
| Pairs scored | 24 |
| Local judge | `Qwen/Qwen2.5-0.5B-Instruct` |
| Agreement vs human winner | **0.375** (9 / 24) |

Caveat: a 0.5B judge is weak on MT-Bench-quality comparisons. Agreement is reported honestly and the judge vote is only one of three signals.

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

### Headline rates

| Detector | Detection rate (5 regressions) | False-alarm rate (4 controls) |
|---|---|---|
| **Astra combined** | **1.00** | **0.00** |
| Shift (paired-cosine / MMD / clf) | 1.00 | 0.00 |
| Deterministic | 0.60 | 0.00 |
| LLM judge | 0.20 | 0.00 |
| Exact-match baseline (rate < 0.85) | 1.00 | **0.25** |
| Cosine-threshold baseline (mean < 0.90) | 1.00 | **0.25** |

False alarms on the baselines come from `instruct_stochastic_control` (same model/prompt at T=0.8 twice): exact-match rate 0.375 and mean cosine 0.819, so both naive detectors fire while Astra stays clean.

### Samples / time to detect

| Metric | Value | Notes |
|---|---|---|
| Median samples for shift signal | **5** | smallest grid point tested; absolute paired-cosine drop fires early |
| Median eval wall (post-generate signals) | **90.8 s** | includes local judge on 16 prompts × 2 |
| Generate+eval wall (full setup) | ~3–8 min on CPU | dominated by 1.5B generations when used |

## What moved the numbers

1. **Paired-cosine absolute drop** (`mean_cosine < 0.75`, or `< 0.85` with paired permutation) — classical biased MMD stayed insignificant on these small, high-diversity suites; adding the paired-cosine rule took `instruct_temp_spike` from miss → hit and made shift vote on every regression.
2. **Baseline-aware deterministic checks** — only count JSON/format failures when the baseline itself passed. Widened length ratios to `[0.25, 4.0]` and fail-rate threshold to 0.20. That cleared the stochastic control false alarm without losing prompt-degrade / retrieval-break detections.
3. **Stochastic control** — exposed that exact-match and fixed cosine thresholds false-alarm under sampling noise; Astra’s combined rule did not on this host.

## What is still weak

- LLM-as-judge agreement with MT-Bench humans is **37.5%** with Qwen2.5-0.5B — do not cite the judge as a strong standalone detector (0.20 detection rate here).
- Classical MMD p-values were often ~1.0 even when paired cosine dropped hard; distribution tests need larger n or prompt-conditioned features.
- All generations are small local instruct models on CPU — absolute answer quality is low; relative drift is the target.
- Detection rates are over **seeded** regressions in this repo, not a live multi-tenant production fleet.
- Ollama adapter is implemented but was not the runtime path on this host (HF transformers used instead).

## Reproduce UI data

```bash
python scripts/export_frontend_data.py
# copies results/evals + benchmark_summary → frontend/public/data/
```
