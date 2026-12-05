"""Astra CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich import print as rprint

from astra.adapters.factory import default_local_spec, resolve_adapter
from astra.eval.runner import generate_suite, run_eval
from astra.eval.suite import GoldenSuite
from astra.sdk.client import AstraClient

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Astra LLM drift detector")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8080,
    reload: bool = False,
) -> None:
    """Start the FastAPI backend + OpenAI-compatible proxy."""
    uvicorn.run("astra.backend.app:app", host=host, port=port, reload=reload)


@app.command("proxy")
def proxy_only(
    host: str = "127.0.0.1",
    port: int = 8081,
    model: Optional[str] = None,
) -> None:
    """Start only the OpenAI-compatible capture proxy."""
    from astra.proxy.server import configure, app as proxy_app

    configure(model=model or default_local_spec())
    uvicorn.run(proxy_app, host=host, port=port)


@app.command()
def chat(
    prompt: str = typer.Argument(...),
    model: Optional[str] = None,
) -> None:
    """One-shot chat through the capture SDK."""
    client = AstraClient(model=model or default_local_spec())
    text = client.chat([{"role": "user", "content": prompt}])
    rprint(text)
    ev = client.events[-1]
    rprint(
        f"[dim]{ev.model} · {ev.latency_ms:.0f} ms · "
        f"{ev.prompt_tokens}+{ev.completion_tokens} tok · ${ev.cost_usd:.6f}[/dim]"
    )


@app.command()
def eval(
    suite: Path = typer.Option(..., exists=True, help="Golden suite JSON"),
    baseline_model: str = typer.Option(None, help="Baseline adapter spec"),
    candidate_model: str = typer.Option(None, help="Candidate adapter spec"),
    baseline_system: str = "You are a helpful assistant. Be concise and accurate.",
    candidate_system: Optional[str] = None,
    baseline_temperature: float = 0.0,
    candidate_temperature: float = 0.0,
    label: str = "adhoc",
    control: bool = False,
    judge: bool = True,
    out: Path = Path("results/evals/adhoc.json"),
    n_perm: int = 100,
    max_tokens: int = 128,
    eval_id: Optional[str] = None,
) -> None:
    """Run a regression eval between two configurations."""
    b_spec = baseline_model or default_local_spec()
    c_spec = candidate_model or b_spec
    golden = GoldenSuite.load(suite)
    b_ad = resolve_adapter(b_spec)
    c_ad = resolve_adapter(c_spec)
    cand_sys = baseline_system if candidate_system is None else candidate_system

    rprint(f"[bold]suite[/bold] {golden.name} ({len(golden.cases)} cases)")
    rprint(f"[bold]baseline[/bold] {b_spec}")
    rprint(f"[bold]candidate[/bold] {c_spec}")

    baseline = generate_suite(
        b_ad,
        golden,
        system_prompt=baseline_system,
        temperature=baseline_temperature,
        max_tokens=max_tokens,
    )
    candidate = generate_suite(
        c_ad,
        golden,
        system_prompt=cand_sys,
        temperature=candidate_temperature,
        max_tokens=max_tokens,
    )
    eid = eval_id or out.stem
    report = run_eval(
        eval_id=eid,
        suite=golden,
        baseline=baseline,
        candidate=candidate,
        label=label,
        is_control=control,
        judge_adapter=resolve_adapter(b_spec) if judge else None,
        run_llm_judge=judge,
        n_perm=n_perm,
    )
    report.save(out)
    d = report.decision
    color = "red" if d["drifted"] else "green"
    rprint(
        f"[{color}]{d['severity'].upper()}[/{color}] drifted={d['drifted']} "
        f"votes={d['votes']}"
    )
    rprint(f"wrote {out}")


@app.command("export-suite")
def export_suite_cmd(
    name: str = "demo",
    out: Path = Path("data/suites/demo.json"),
) -> None:
    """Write a tiny built-in suite (prefer scripts/build_golden_suites.py for real data)."""
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.build_golden_suites import write_builtin_demo

    write_builtin_demo(out, name=name)
    rprint(f"wrote {out}")


if __name__ == "__main__":
    app()
