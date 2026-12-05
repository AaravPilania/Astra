# Astra

**Detector for drift and regressions in LLM apps.** Capture every call with a Python SDK or OpenAI-compatible proxy, pin a golden suite, and on a model / prompt / retriever change run embedding shift tests, a calibrated LLM judge, and deterministic checks. Alerts come with a side-by-side diff of what moved.

```bash
pip install -e .
astra serve          # FastAPI + proxy on :8080
astra chat "ping"    # local HF model, no API key required
```

![Landing](docs/screenshots/landing.png)
![Dashboard](docs/screenshots/dashboard.png)

## Problem

LLM apps regress silently: a smaller model ships, a prompt is “simplified”, retrieval returns the wrong chunk, temperature creeps up. Exact-match evals false-alarm under normal sampling noise; a single cosine threshold cannot explain *which* slice broke. Astra treats regression detection as a multi-signal experiment you can re-run.

## Architecture

```mermaid
flowchart LR
  App[LLM app] -->|SDK or OpenAI proxy| Capture[Astra capture]
  Capture --> Store[(SQLite / Postgres)]
  Golden[Golden suite] --> Eval[Eval runner]
  Store --> Eval
  Eval --> Shift[MMD + paired cosine + clf]
  Eval --> Judge[LLM-as-judge]
  Eval --> Det[Deterministic checks]
  Shift --> Combine[Combine + alert]
  Judge --> Combine
  Det --> Combine
  Combine --> Diff[Side-by-side diff + SSE]
  Combine --> UI[React dashboard]
```

## Honest headline numbers

Full tables and caveats: [`EXPERIMENTS.md`](EXPERIMENTS.md). Timestamped judge eval: `results/benchmark/judge_eval_20261205T195847Z.json`.

### Preference judge (held-out MT-Bench, n=256)

| Model | Agreement | 95% bootstrap CI |
|---|---|---|
| **MiniLM + LogReg pref ranker** (selected) | **0.598** | **[0.539, 0.656]** |
| Baseline: zero-shot Qwen2.5-0.5B pairwise logprob | 0.430 | [0.371, 0.492] |

Train: HelpSteer2 pairwise (4k, C-sweep on val). Test: MT-Bench turn=1 only — never trained on. Δ vs baseline **+0.168**. Scripts: `scripts/train_pref_ranker.py`, `scripts/eval_pref_models.py`.

CPU LoRA on Qwen2.5-0.5B was started but **not shipped** (val loss rose after step 100; no checkpoint). See `results/benchmark/judge_train.json`.

### Seeded regression detector (after pref-ranker judge)

| Detector | Detection rate | False-alarm rate |
|---|---|---|
| **Astra combined** | **1.00** (5/5) | **0.25** (1/4; stochastic control) |
| Judge-only (pref ranker) | **0.80** (was 0.20 with rubric 0.5B) | 0.25 |
| Exact-match baseline | 1.00 | 0.25 |
| Cosine-threshold baseline | 1.00 | 0.25 |

Combined FAR rose from 0→0.25 because the stronger judge now votes on the T=0.8 stochastic control — reported honestly, not hidden.

## Real setups tested

| Setup | What changed |
|---|---|
| `qa_model_swap` | Qwen2.5-1.5B-Instruct → Qwen2.5-0.5B-Instruct on SQuAD golden items |
| `instruct_prompt_degrade` | System prompt degraded on instruction/format suite |
| `instruct_temp_spike` | Temperature 0.0 → 1.2 |
| `rag_retrieval_break` | Context emptied or reversed on mini RAG corpus |
| `rag_model_swap_same_prompt` | Second model-id pair on RAG suite |
| Controls | Identical configs at T=0, plus a T=0.8 stochastic control |

Committed JSON: `results/evals/`. The UI reads only `frontend/public/data/` (copied by `scripts/export_frontend_data.py`).

## Quickstart

```bash
# 1. Install (CPU torch is fine)
pip install -e ".[dev]"

# 2. Chat via SDK (downloads Qwen2.5-0.5B on first use)
astra chat "What is 2+2?"

# 3. OpenAI-compatible proxy — point any app at http://127.0.0.1:8081/v1
astra proxy --port 8081

# 4. Run a golden-suite eval
astra eval --suite data/suites/mini_rag.json \
  --baseline-model hf:qwen2.5-0.5b \
  --candidate-model hf:qwen2.5-0.5b \
  --candidate-temperature 1.2 \
  --label temperature_spike \
  --out results/evals/adhoc.json

# 5. API + dashboard data
astra serve --port 8080
cd frontend && npm ci && npm run dev
```

Docker: `docker compose up --build` (SQLite by default; set `DATABASE_URL` for Postgres).

## Reproduce the resume numbers

```bash
python scripts/build_golden_suites.py
python scripts/build_judge_dataset.py
python scripts/train_pref_ranker.py --train-n 4000
python scripts/eval_pref_models.py
python scripts/rescore_with_pref_ranker.py
python scripts/export_frontend_data.py
cd frontend && npm ci && npm run build
pytest -q
```

## Resume bullets (from these numbers only)

- Trained a **MiniLM + logistic-regression preference ranker** on HelpSteer2 pairs and evaluated on a **held-out 256-pair MT-Bench** split (never trained on): **0.598 agreement [0.539, 0.656]** vs **0.430 [0.371, 0.492]** for zero-shot Qwen2.5-0.5B pairwise logprob (Δ **+0.168**).
- Wired the ranker into Astra’s seeded regression suite: **judge-only detection 0.80** (up from 0.20); combined detection stayed **1.00** while combined FAR rose to **0.25** on the stochastic control — same FAR as exact-match, reported without hiding the tradeoff.

## Layout

| Path | Role |
|---|---|
| `astra/` | SDK, OpenAI proxy, FastAPI backend, eval signals, adapters |
| `scripts/` | suites → calibrate → seeded regressions → benchmark → export |
| `results/evals/` | real eval reports |
| `results/benchmark/` | summary + judge calibration |
| `frontend/` | landing + dashboard over committed JSON |
| `DESIGN.md` | visual system |
| `EXPERIMENTS.md` | every number, with caveats |
| `tests/` | unit tests for signals, SDK/proxy, suites |

## License

MIT — see [`LICENSE`](LICENSE).
