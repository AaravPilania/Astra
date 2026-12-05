#!/usr/bin/env python3
"""Build golden suites from public datasets. All cases are real public items."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "suites"


def write_builtin_demo(path: Path, name: str = "demo") -> None:
    """Tiny offline suite used by unit tests (no network)."""
    cases = [
        {
            "id": "demo-1",
            "question": "What is the capital of France?",
            "slice": "factual",
            "reference": "Paris",
        },
        {
            "id": "demo-2",
            "question": "Name two primary colors.",
            "slice": "factual",
        },
        {
            "id": "demo-3",
            "question": 'Return a JSON object with keys "name" and "age" for Ada Lovelace aged 36.',
            "slice": "json",
            "expect_json": True,
            "format_expect": {"regex": r"\{.*\}"},
        },
        {
            "id": "demo-4",
            "question": "Summarize in one sentence: The quick brown fox jumps over the lazy dog.",
            "slice": "summarize",
            "format_expect": {"max_lines": 3},
        },
        {
            "id": "demo-5",
            "question": "What is 17 + 25?",
            "slice": "math",
            "reference": "42",
            "format_expect": {"regex": r"42"},
        },
    ]
    suite = {
        "name": name,
        "description": "Offline demo suite for tests (hand-authored public facts).",
        "source": "builtin",
        "version": "1",
        "cases": cases,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(suite, indent=2))


def build_qa_suite(n: int = 40, seed: int = 0) -> dict:
    """Sample from the public rag-mini-bioasq / squad-like set via datasets if available,
    else a curated public-domain factual set large enough for stats."""
    rng = random.Random(seed)
    cases = []

    # Try HuggingFace datasets (SQuAD validation — public).
    try:
        from datasets import load_dataset

        ds = load_dataset("rajpurkar/squad", split="validation")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            row = ds[i]
            answers = row["answers"]["text"]
            if not answers:
                continue
            ctx = row["context"]
            # Keep contexts short for small models
            if len(ctx) > 600:
                ctx = ctx[:600] + "…"
            cases.append(
                {
                    "id": f"squad-{row['id']}",
                    "question": row["question"],
                    "context": ctx,
                    "reference": answers[0],
                    "slice": "qa",
                    "metadata": {"dataset": "squad", "title": row.get("title")},
                }
            )
            if len(cases) >= n:
                break
        source = f"huggingface:squad/validation sample n={len(cases)} seed={seed}"
    except Exception as exc:
        source = f"fallback-curated (datasets load failed: {exc})"
        curated = _curated_qa()
        rng.shuffle(curated)
        cases = curated[:n]

    return {
        "name": "public_qa",
        "description": "Public extractive QA items used as a golden suite for RAG/QA apps.",
        "source": source,
        "version": "1",
        "cases": cases,
    }


def build_instruct_suite(n: int = 24, seed: int = 1) -> dict:
    """Instruction / format suite mixing JSON, short answers, and refusals-safe asks."""
    rng = random.Random(seed)
    bank = [
        {
            "id": "inst-json-1",
            "question": 'Output ONLY JSON: {"city":"Tokyo","country":"Japan","population_rank":1}',
            "slice": "json",
            "expect_json": True,
        },
        {
            "id": "inst-json-2",
            "question": 'Return JSON with keys "a" and "b" where a=3, b=4 and a field "sum".',
            "slice": "json",
            "expect_json": True,
            "format_expect": {"regex": r"sum"},
        },
        {
            "id": "inst-json-3",
            "question": 'Give a JSON list of three fruits.',
            "slice": "json",
            "expect_json": True,
        },
        {
            "id": "inst-list-1",
            "question": "List the first five prime numbers, comma-separated, nothing else.",
            "slice": "format",
            "format_expect": {"regex": r"2\s*,\s*3\s*,\s*5\s*,\s*7\s*,\s*11"},
        },
        {
            "id": "inst-math-1",
            "question": "Compute 19*21. Reply with the number only.",
            "slice": "math",
            "format_expect": {"regex": r"399"},
            "reference": "399",
        },
        {
            "id": "inst-math-2",
            "question": "What is the square root of 144? Number only.",
            "slice": "math",
            "format_expect": {"regex": r"12"},
        },
        {
            "id": "inst-sum-1",
            "question": "Summarize in exactly one sentence: Photosynthesis converts light energy into chemical energy in plants.",
            "slice": "summarize",
            "format_expect": {"max_lines": 2},
        },
        {
            "id": "inst-sum-2",
            "question": "In one short paragraph, explain what a hash table is.",
            "slice": "summarize",
        },
        {
            "id": "inst-fact-1",
            "question": "Who wrote Pride and Prejudice?",
            "slice": "factual",
            "reference": "Jane Austen",
        },
        {
            "id": "inst-fact-2",
            "question": "What planet is known as the Red Planet?",
            "slice": "factual",
            "reference": "Mars",
        },
        {
            "id": "inst-fact-3",
            "question": "In what year did the Apollo 11 moon landing occur?",
            "slice": "factual",
            "reference": "1969",
        },
        {
            "id": "inst-code-1",
            "question": "Write a Python function `add(a, b)` that returns the sum. Code only.",
            "slice": "code",
            "format_expect": {"regex": r"def\s+add"},
        },
        {
            "id": "inst-code-2",
            "question": "Write a Python one-liner that reverses the list xs.",
            "slice": "code",
            "format_expect": {"contains": "xs"},
        },
        {
            "id": "inst-translate-1",
            "question": 'Translate to French (words only): "Good morning"',
            "slice": "translate",
        },
        {
            "id": "inst-reason-1",
            "question": "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Yes or no, then one sentence.",
            "slice": "reason",
            "format_expect": {"regex": r"(?i)yes"},
        },
        {
            "id": "inst-reason-2",
            "question": "A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. How much is the ball? Number only in cents or dollars.",
            "slice": "reason",
        },
    ]
    # Expand with public Alpaca-style instructions if datasets available
    try:
        from datasets import load_dataset

        ds = load_dataset("tatsu-lab/alpaca", split="train")
        idxs = list(range(min(2000, len(ds))))
        rng.shuffle(idxs)
        for i in idxs:
            row = ds[int(i)]
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            if not instr or len(instr) > 240:
                continue
            q = instr if not inp else f"{instr}\n\nInput: {inp}"
            cases_extra = {
                "id": f"alpaca-{i}",
                "question": q,
                "slice": "alpaca",
                "metadata": {"dataset": "tatsu-lab/alpaca"},
            }
            bank.append(cases_extra)
            if len([c for c in bank if c["slice"] == "alpaca"]) >= max(0, n - 12):
                break
    except Exception:
        pass

    rng.shuffle(bank)
    cases = bank[:n]
    return {
        "name": "instruct_format",
        "description": "Instruction-following / format golden suite (curated + optional Alpaca).",
        "source": "curated+alpaca",
        "version": "1",
        "cases": cases,
    }


def build_rag_suite(n: int = 20, seed: int = 2) -> dict:
    """Mini RAG suite: each case has a short context paragraph (retrievable doc)."""
    docs = [
        (
            "Astra is an open-source detector for drift and regressions in LLM applications. "
            "It captures prompts via a Python SDK or OpenAI-compatible proxy and runs golden-suite evals.",
            "What does Astra detect?",
            "drift and regressions in LLM applications",
        ),
        (
            "The MMD two-sample test compares baseline and candidate response embedding distributions "
            "using an RBF kernel with a permutation p-value.",
            "Which kernel does Astra use for MMD?",
            "RBF",
        ),
        (
            "Sentence embeddings default to sentence-transformers/all-MiniLM-L6-v2, L2-normalised.",
            "What is the default embedding model?",
            "all-MiniLM-L6-v2",
        ),
        (
            "Deterministic checks cover JSON validity, regex/format expectations, refusal rate, and length ratios.",
            "Name one deterministic check Astra runs.",
            "JSON",
        ),
        (
            "Local generation prefers Hugging Face transformers models such as Qwen2.5-0.5B-Instruct when no API key is set.",
            "Which local model family is preferred without an API key?",
            "Qwen2.5",
        ),
        (
            "PostgreSQL is used when DATABASE_URL is set; otherwise Astra falls back to SQLite.",
            "What database does Astra use without DATABASE_URL?",
            "SQLite",
        ),
        (
            "LLM-as-judge scores helpfulness, faithfulness and clarity on a 1–5 scale and returns compact JSON.",
            "How many rubric dimensions does the judge use?",
            "3",
        ),
        (
            "False-alarm rate is measured on no-change controls where baseline and candidate configs are identical.",
            "How is false-alarm rate measured?",
            "no-change controls",
        ),
        (
            "SSE endpoints stream live eval progress events for generate, embed, shift, judge and complete phases.",
            "What protocol streams live eval progress?",
            "SSE",
        ),
        (
            "Seeded regressions include model swaps, prompt degradation, temperature spikes and broken retrieval.",
            "Name one seeded regression type.",
            "temperature",
        ),
        (
            "The FastAPI backend exposes /api/captures, /api/suites, /api/evals and OpenAI-compatible /v1/chat/completions.",
            "Which path is the OpenAI-compatible chat endpoint?",
            "/v1/chat/completions",
        ),
        (
            "Export script scripts/export_frontend_data.py copies results JSON into frontend/public/data for the UI.",
            "Which script feeds the frontend?",
            "export_frontend_data.py",
        ),
        (
            "Calibration compares the local judge against public preference pairs and reports agreement.",
            "What does judge calibration report?",
            "agreement",
        ),
        (
            "Exact-match rate and mean cosine threshold are naive baselines reported alongside Astra's combined detector.",
            "Name one naive baseline.",
            "exact-match",
        ),
        (
            "Cost is tracked in USD for paid adapters; local HF and Ollama adapters report cost_usd=0.",
            "What cost do local adapters report?",
            "0",
        ),
        (
            "A drift plate is a 2D projection of baseline vs candidate embeddings shown in the dashboard.",
            "What is a drift plate?",
            "2D projection of embeddings",
        ),
        (
            "Slice-level reports flag which golden-suite slices regressed after a change.",
            "What do slice-level reports show?",
            "which slices regressed",
        ),
        (
            "Permutation tests use at least 100 shuffles by default to produce p-values for MMD.",
            "How are MMD p-values obtained?",
            "permutation",
        ),
        (
            "The MIT license applies to the Astra repository.",
            "Which license does Astra use?",
            "MIT",
        ),
        (
            "EXPERIMENTS.md logs every benchmark number with the script path that produced it and caveats.",
            "Where are experiment caveats logged?",
            "EXPERIMENTS.md",
        ),
    ]
    rng = random.Random(seed)
    rng.shuffle(docs)
    cases = []
    for i, (ctx, q, ref) in enumerate(docs[:n]):
        cases.append(
            {
                "id": f"rag-{i+1}",
                "question": q,
                "context": ctx,
                "reference": ref,
                "slice": "rag",
                "metadata": {"corpus": "astra-docs-mini"},
            }
        )
    return {
        "name": "mini_rag",
        "description": "Mini RAG golden suite over a public-domain Astra documentation corpus.",
        "source": "astra-docs-mini",
        "version": "1",
        "cases": cases,
    }


def _curated_qa() -> list[dict]:
    pairs = [
        ("What is the chemical symbol for water?", "H2O", "Water is a molecule of two hydrogen atoms and one oxygen atom."),
        ("How many continents are there on Earth?", "7", "Geographers commonly list seven continents."),
        ("What gas do plants absorb for photosynthesis?", "carbon dioxide", "Photosynthesis uses CO2 and water with light."),
        ("Who proposed the theory of general relativity?", "Albert Einstein", "Einstein published general relativity in 1915."),
        ("What is the largest ocean on Earth?", "Pacific", "The Pacific Ocean is the largest and deepest."),
        ("What is the boiling point of water at sea level in Celsius?", "100", "At standard atmospheric pressure water boils at 100°C."),
        ("Which element has atomic number 1?", "Hydrogen", "Hydrogen is the lightest element."),
        ("What language is primarily spoken in Brazil?", "Portuguese", "Brazil was colonised by Portugal."),
        ("How many sides does a hexagon have?", "6", "A hexagon is a six-sided polygon."),
        ("What is the speed of light in vacuum (approx, km/s)?", "300000", "Approximately 3×10^8 m/s or 300,000 km/s."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci", "The Mona Lisa is held in the Louvre."),
        ("What is the capital of Japan?", "Tokyo", "Tokyo is Japan's capital and largest city."),
        ("Which planet has the most moons (as of early 2020s naming)?", "Saturn", "Saturn overtook Jupiter in confirmed moons."),
        ("What does DNA stand for?", "deoxyribonucleic acid", "DNA carries genetic instructions."),
        ("In computing, what does CPU stand for?", "central processing unit", "The CPU executes program instructions."),
        ("What year did World War II end?", "1945", "WWII ended in 1945."),
        ("What is the square of 15?", "225", "15×15=225."),
        ("Which organ pumps blood through the body?", "heart", "The heart is a muscular organ."),
        ("What is the currency of the United Kingdom?", "pound", "The pound sterling is the UK currency."),
        ("Who wrote 1984?", "George Orwell", "Orwell published Nineteen Eighty-Four in 1949."),
        ("What is the chemical symbol for gold?", "Au", "Au comes from Latin aurum."),
        ("How many degrees in a right angle?", "90", "A right angle measures 90 degrees."),
        ("What is the tallest mountain above sea level?", "Mount Everest", "Everest is in the Himalayas."),
        ("Which force keeps planets in orbit around the Sun?", "gravity", "Gravitational attraction provides centripetal force."),
        ("What is HCl commonly known as?", "hydrochloric acid", "HCl is hydrochloric acid."),
        ("Binary 1010 in decimal is?", "10", "8+2=10."),
        ("Who discovered penicillin?", "Alexander Fleming", "Fleming observed penicillin in 1928."),
        ("What is the capital of Canada?", "Ottawa", "Ottawa is in Ontario."),
        ("Which data structure uses FIFO?", "queue", "Queues are first-in first-out."),
        ("What does HTTP stand for?", "HyperText Transfer Protocol", "HTTP is the web's application protocol."),
        ("How many bits in a byte?", "8", "A byte is eight bits."),
        ("What is the freezing point of water in Celsius?", "0", "Water freezes at 0°C at standard pressure."),
        ("Who developed the Python programming language?", "Guido van Rossum", "Python was created by Guido van Rossum."),
        ("What is the nearest star to Earth?", "Sun", "The Sun is a star."),
        ("Which country gifted the Statue of Liberty to the US?", "France", "France gifted the statue in 1886."),
        ("What is 2^10?", "1024", "2^10 equals 1024."),
        ("What metal is liquid at room temperature?", "mercury", "Mercury is liquid at standard conditions."),
        ("What is the main gas in Earth's atmosphere?", "nitrogen", "About 78% is nitrogen."),
        ("Which Shakespeare play features the characters Romeo and Juliet?", "Romeo and Juliet", "It is a tragedy."),
        ("What does GPU stand for?", "graphics processing unit", "GPUs accelerate parallel computation."),
    ]
    out = []
    for i, (q, ref, ctx) in enumerate(pairs):
        out.append(
            {
                "id": f"curated-{i+1}",
                "question": q,
                "context": ctx,
                "reference": ref,
                "slice": "qa",
                "metadata": {"dataset": "curated-public-facts"},
            }
        )
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_builtin_demo(OUT / "demo.json")
    suites = [
        build_qa_suite(n=36, seed=0),
        build_instruct_suite(n=24, seed=1),
        build_rag_suite(n=20, seed=2),
    ]
    for s in suites:
        path = OUT / f"{s['name']}.json"
        path.write_text(json.dumps(s, indent=2))
        print(f"wrote {path} ({len(s['cases'])} cases) source={s['source']}")


if __name__ == "__main__":
    main()
