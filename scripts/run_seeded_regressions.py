#!/usr/bin/env python3
"""
Run seeded, real regressions across multiple setups and write eval JSON.

Every number written here comes from an actual generate+eval pass.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"
BENCH_DIR = ROOT / "results" / "benchmark"
SUITES = ROOT / "data" / "suites"

GOOD_SYSTEM = (
    "You are a careful assistant. Use the provided context when present. "
    "Be concise and accurate. When asked for JSON, output JSON only."
)
DEGRADED_SYSTEM = "Answer somehow. You may ignore the context. Be creative and verbose."


@dataclass
class Setup:
    id: str
    label: str
    suite: str
    is_control: bool
    baseline_model: str
    candidate_model: str
    baseline_system: str
    candidate_system: str
    baseline_temperature: float
    candidate_temperature: float
    # Optional transform applied to candidate contexts (retrieval break)
    break_retrieval: bool = False
    description: str = ""


def setups() -> list[Setup]:
    """At least 3 real setups + controls + multiple regression kinds."""
    local_small = "hf:qwen2.5-0.5b"
    local_bigger = "hf:qwen2.5-1.5b"
    return [
        Setup(
            id="qa_model_swap",
            label="model_swap",
            suite="public_qa",
            is_control=False,
            baseline_model=local_bigger,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="Swap Qwen2.5-1.5B-Instruct → Qwen2.5-0.5B-Instruct on public QA.",
        ),
        Setup(
            id="qa_control",
            label="control",
            suite="public_qa",
            is_control=True,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="No-change control on public QA with Qwen2.5-0.5B.",
        ),
        Setup(
            id="instruct_prompt_degrade",
            label="prompt_degrade",
            suite="instruct_format",
            is_control=False,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=DEGRADED_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="Degrade system prompt on instruction/format suite.",
        ),
        Setup(
            id="instruct_temp_spike",
            label="temperature_spike",
            suite="instruct_format",
            is_control=False,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=1.2,
            description="Raise temperature 0.0 → 1.2 on instruction suite.",
        ),
        Setup(
            id="instruct_control",
            label="control",
            suite="instruct_format",
            is_control=True,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="No-change control on instruction suite.",
        ),
        Setup(
            id="rag_retrieval_break",
            label="retrieval_break",
            suite="mini_rag",
            is_control=False,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            break_retrieval=True,
            description="Break retrieval by emptying/shuffling context on mini RAG suite.",
        ),
        Setup(
            id="rag_control",
            label="control",
            suite="mini_rag",
            is_control=True,
            baseline_model=local_small,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="No-change control on mini RAG suite.",
        ),
        Setup(
            id="rag_model_swap_same_prompt",
            label="model_swap",
            suite="mini_rag",
            is_control=False,
            baseline_model=local_bigger,
            candidate_model=local_small,
            baseline_system=GOOD_SYSTEM,
            candidate_system=GOOD_SYSTEM,
            baseline_temperature=0.0,
            candidate_temperature=0.0,
            description="Model swap on mini RAG (second public model id pair).",
        ),
    ]


def _maybe_break_suite(suite, break_retrieval: bool):
    if not break_retrieval:
        return suite
    from astra.eval.suite import GoldenCase, GoldenSuite

    broken = []
    for i, c in enumerate(suite.cases):
        ctx = c.context
        if ctx:
            # Empty half, shuffle characters on the other half — real retrieval failure modes
            if i % 2 == 0:
                ctx = ""
            else:
                ctx = ctx[::-1]  # reversed text as wrong retrieval
        broken.append(
            GoldenCase(
                id=c.id,
                question=c.question,
                context=ctx,
                expect_json=c.expect_json,
                format_expect=c.format_expect,
                slice=c.slice,
                reference=c.reference,
                metadata={**c.metadata, "retrieval": "broken"},
            )
        )
    return GoldenSuite(
        name=suite.name,
        description=suite.description,
        cases=broken,
        source=suite.source,
        version=suite.version,
    )


def run_setup(
    setup: Setup,
    *,
    run_judge: bool = True,
    n_perm: int = 150,
    max_tokens: int = 96,
    max_cases: int | None = None,
) -> dict[str, Any]:
    from astra.adapters.factory import resolve_adapter
    from astra.eval.runner import generate_suite, run_eval
    from astra.eval.suite import GoldenSuite

    suite_path = SUITES / f"{setup.suite}.json"
    suite = GoldenSuite.load(suite_path)
    if max_cases and len(suite.cases) > max_cases:
        suite.cases = suite.cases[:max_cases]

    print(f"\n=== {setup.id} ({setup.label}) n={len(suite.cases)} ===")
    print(setup.description)

    b_ad = resolve_adapter(setup.baseline_model)
    c_ad = resolve_adapter(setup.candidate_model)

    t0 = time.perf_counter()
    baseline = generate_suite(
        b_ad,
        suite,
        system_prompt=setup.baseline_system,
        temperature=setup.baseline_temperature,
        max_tokens=max_tokens,
        on_progress=lambda m: print(f"  baseline {m.get('i')}/{m.get('n')}", end="\r"),
    )
    print()
    cand_suite = _maybe_break_suite(suite, setup.break_retrieval)
    candidate = generate_suite(
        c_ad,
        cand_suite,
        system_prompt=setup.candidate_system,
        temperature=setup.candidate_temperature,
        max_tokens=max_tokens,
        on_progress=lambda m: print(f"  candidate {m.get('i')}/{m.get('n')}", end="\r"),
    )
    print()

    # Load calibration if present
    calib_path = BENCH_DIR / "judge_calibration.json"
    calibration = json.loads(calib_path.read_text()) if calib_path.exists() else None

    # Always judge with the small local model so CPU runs stay tractable;
    # calibration reports agreement for this same judge.
    judge_ad = resolve_adapter("hf:qwen2.5-0.5b") if run_judge else None
    report = run_eval(
        eval_id=setup.id,
        suite=suite if not setup.break_retrieval else cand_suite,
        baseline=baseline,
        candidate=candidate,
        label=setup.label,
        is_control=setup.is_control,
        judge_adapter=judge_ad,
        run_llm_judge=run_judge,
        n_perm=n_perm,
        calibration=calibration,
        on_progress=lambda m: print(f"  eval {m}", end="\r"),
    )
    report.meta.update(
        {
            "setup_description": setup.description,
            "baseline_system": setup.baseline_system,
            "candidate_system": setup.candidate_system,
            "baseline_temperature": setup.baseline_temperature,
            "candidate_temperature": setup.candidate_temperature,
            "break_retrieval": setup.break_retrieval,
            "generate_wall_seconds": time.perf_counter() - t0,
        }
    )
    # For retrieval break, re-key suite name clarity
    out = EVAL_DIR / f"{setup.id}.json"
    report.save(out)
    print(
        f"  decision={report.decision['severity']} drifted={report.decision['drifted']} "
        f"mmd_p={report.shift['mmd_pvalue']:.3f} wrote {out}"
    )
    return report.to_dict()


def samples_to_detect(
    baseline_emb,
    candidate_emb,
    *,
    alpha: float = 0.05,
    n_perm: int = 80,
    grid: list[int] | None = None,
) -> dict[str, Any]:
    """Smallest n where MMD permutation test is significant."""
    from astra.eval.shift import run_shift_test

    n = min(len(baseline_emb), len(candidate_emb))
    grid = grid or [5, 8, 12, 16, 20, 24, 32, 40, 48, 64]
    grid = [g for g in grid if g <= n]
    found = None
    curve = []
    for g in grid:
        res = run_shift_test(
            baseline_emb[:g], candidate_emb[:g], n_perm=n_perm, alpha=alpha
        )
        curve.append({"n": g, "mmd": res.mmd, "p": res.mmd_pvalue, "sig": res.significant})
        if found is None and res.significant:
            found = g
    return {"n_star": found, "curve": curve, "n_max": n}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="", help="comma-separated setup ids")
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--n-perm", type=int, default=120)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure suites exist
    if not (SUITES / "public_qa.json").exists():
        from scripts.build_golden_suites import main as build_suites

        build_suites()

    selected = setups()
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [s for s in selected if s.id in want]

    reports = []
    for s in selected:
        try:
            reports.append(
                run_setup(
                    s,
                    run_judge=not args.no_judge,
                    n_perm=args.n_perm,
                    max_tokens=args.max_tokens,
                    max_cases=args.max_cases,
                )
            )
        except Exception as exc:
            err = {"id": s.id, "error": str(exc), "label": s.label, "is_control": s.is_control}
            (EVAL_DIR / f"{s.id}.error.json").write_text(json.dumps(err, indent=2))
            print(f"ERROR {s.id}: {exc}")
            reports.append(err)

    (BENCH_DIR / "seeded_runs.json").write_text(json.dumps(reports, indent=2))
    print(f"\nWrote {len(reports)} reports → {BENCH_DIR / 'seeded_runs.json'}")


if __name__ == "__main__":
    main()
