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

Produced by `scripts/run_seeded_regressions.py` + `scripts/run_benchmark.py`. Full tables and caveats: [`EXPERIMENTS.md`](EXPERIMENTS.md).

| Detector | Detection rate | False-alarm rate |
|---|---|---|
| **Astra combined** | **1.00** (5/5 seeded regressions) | **0.00** (0/4 controls) |
| Exact-match baseline | 1.00 | 0.25 |
| Cosine-threshold baseline | 1.00 | 0.25 |

Median samples for the shift signal to fire: **5**. Median post-generate eval wall: **90.8 s** (includes local judge). Local judge agreement vs MT-Bench human winners: **0.375** (weak — reported, not hidden).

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
python scripts/calibrate_judge.py
python scripts/run_seeded_regressions.py --max-cases 16 --n-perm 100 --max-tokens 64
python scripts/run_benchmark.py
python scripts/export_frontend_data.py
cd frontend && npm ci && npm run build
pytest -q
```

## Resume bullets (from these numbers only)

- Built **Astra**, an LLM regression detector combining paired-cosine / MMD shift tests, deterministic checks and a local LLM judge; on 5 seeded regressions across SQuAD, instruction and RAG suites it reached **100% detection with 0% false alarms**, vs exact-match and cosine-threshold baselines that false-alarmed on a T=0.8 no-change control (**25% FAR**).
- Ran end-to-end capture + eval on **Qwen2.5-1.5B and 0.5B** (no API keys) across 9 real setups, calibrated the judge on **24 MT-Bench human judgments** (agreement 0.375), and shipped a dashboard that renders only committed eval JSON.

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
