"""REST + SSE API for captures, suites, and live evals."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from sqlalchemy import select

from astra.adapters.factory import resolve_adapter
from astra.backend.db import SessionLocal, init_db
from astra.backend.models import CaptureRow, EvalRow, SuiteRow
from astra.eval.runner import generate_suite, run_eval
from astra.eval.suite import GoldenSuite
from astra.sdk.client import CaptureEvent

router = APIRouter()

# In-memory progress queues for SSE
_PROGRESS: dict[str, asyncio.Queue] = {}


class CaptureIn(BaseModel):
    id: str | None = None
    messages: list[dict[str, str]]
    response: str
    model: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalRequest(BaseModel):
    suite_name: str
    baseline_model: str = "hf:qwen2.5-0.5b"
    candidate_model: str = "hf:qwen2.5-0.5b"
    baseline_system: str | None = "You are a helpful assistant. Be concise and accurate."
    candidate_system: str | None = None
    baseline_temperature: float = 0.0
    candidate_temperature: float = 0.0
    label: str = "adhoc"
    is_control: bool = False
    run_judge: bool = True
    n_perm: int = 100
    max_tokens: int = 128


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/captures")
def ingest_capture(body: CaptureIn) -> dict[str, str]:
    cid = body.id or str(uuid.uuid4())
    with SessionLocal() as db:
        row = CaptureRow(
            id=cid,
            app_name=str(body.metadata.get("app", "default")),
            model=body.model,
            messages={"messages": body.messages},
            response=body.response,
            latency_ms=body.latency_ms,
            prompt_tokens=body.prompt_tokens,
            completion_tokens=body.completion_tokens,
            cost_usd=body.cost_usd,
            meta=body.metadata,
        )
        db.merge(row)
        db.commit()
    return {"id": cid, "status": "stored"}


@router.get("/captures")
def list_captures(limit: int = 100) -> dict[str, Any]:
    with SessionLocal() as db:
        rows = db.scalars(select(CaptureRow).limit(limit)).all()
        return {
            "n": len(rows),
            "captures": [
                {
                    "id": r.id,
                    "model": r.model,
                    "response": r.response,
                    "latency_ms": r.latency_ms,
                    "cost_usd": r.cost_usd,
                    "meta": r.meta,
                }
                for r in rows
            ],
        }


@router.post("/suites")
def upsert_suite(payload: dict[str, Any]) -> dict[str, str]:
    suite = GoldenSuite.from_dict(payload)
    with SessionLocal() as db:
        db.merge(
            SuiteRow(
                name=suite.name,
                description=suite.description,
                payload=suite.to_dict(),
            )
        )
        db.commit()
    return {"name": suite.name, "status": "stored"}


@router.get("/suites")
def list_suites() -> dict[str, Any]:
    with SessionLocal() as db:
        rows = db.scalars(select(SuiteRow)).all()
        return {"n": len(rows), "suites": [r.payload for r in rows]}


@router.get("/suites/{name}")
def get_suite(name: str) -> dict[str, Any]:
    with SessionLocal() as db:
        row = db.get(SuiteRow, name)
        if not row:
            # Fall back to on-disk suites
            path = Path("data/suites") / f"{name}.json"
            if path.exists():
                return json.loads(path.read_text())
            raise HTTPException(404, f"suite {name} not found")
        return row.payload


@router.get("/evals")
def list_evals() -> dict[str, Any]:
    with SessionLocal() as db:
        rows = db.scalars(select(EvalRow)).all()
        return {
            "n": len(rows),
            "evals": [
                {
                    "id": r.id,
                    "suite": r.suite,
                    "label": r.label,
                    "is_control": r.is_control,
                    "drifted": r.drifted,
                    "severity": r.severity,
                    "status": r.status,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ],
        }


@router.get("/evals/{eval_id}")
def get_eval(eval_id: str) -> dict[str, Any]:
    with SessionLocal() as db:
        row = db.get(EvalRow, eval_id)
        if not row:
            path = Path("results/evals") / f"{eval_id}.json"
            if path.exists():
                return json.loads(path.read_text())
            raise HTTPException(404, f"eval {eval_id} not found")
        return row.report


@router.post("/evals/run")
async def start_eval(req: EvalRequest) -> dict[str, str]:
    eval_id = f"live-{uuid.uuid4().hex[:10]}"
    queue: asyncio.Queue = asyncio.Queue()
    _PROGRESS[eval_id] = queue

    with SessionLocal() as db:
        db.add(
            EvalRow(
                id=eval_id,
                suite=req.suite_name,
                label=req.label,
                is_control=req.is_control,
                drifted=False,
                severity="pending",
                report={},
                status="running",
            )
        )
        db.commit()

    asyncio.create_task(_run_eval_job(eval_id, req, queue))
    return {"id": eval_id, "status": "running", "sse": f"/api/evals/{eval_id}/events"}


async def _run_eval_job(eval_id: str, req: EvalRequest, queue: asyncio.Queue) -> None:
    loop = asyncio.get_event_loop()

    def progress(msg: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, msg)

    def work() -> dict:
        # Load suite
        with SessionLocal() as db:
            row = db.get(SuiteRow, req.suite_name)
            if row:
                suite = GoldenSuite.from_dict(row.payload)
            else:
                path = Path("data/suites") / f"{req.suite_name}.json"
                if not path.exists():
                    raise FileNotFoundError(req.suite_name)
                suite = GoldenSuite.load(path)

        b_adapter = resolve_adapter(req.baseline_model)
        c_adapter = resolve_adapter(req.candidate_model)
        cand_system = (
            req.candidate_system
            if req.candidate_system is not None
            else req.baseline_system
        )

        progress({"phase": "baseline", "status": "start"})
        baseline = generate_suite(
            b_adapter,
            suite,
            system_prompt=req.baseline_system,
            temperature=req.baseline_temperature,
            max_tokens=req.max_tokens,
            on_progress=progress,
        )
        progress({"phase": "candidate", "status": "start"})
        candidate = generate_suite(
            c_adapter,
            suite,
            system_prompt=cand_system,
            temperature=req.candidate_temperature,
            max_tokens=req.max_tokens,
            on_progress=progress,
        )
        judge = resolve_adapter(req.baseline_model) if req.run_judge else None
        report = run_eval(
            eval_id=eval_id,
            suite=suite,
            baseline=baseline,
            candidate=candidate,
            label=req.label,
            is_control=req.is_control,
            judge_adapter=judge,
            run_llm_judge=req.run_judge,
            n_perm=req.n_perm,
            on_progress=progress,
        )
        out = Path("results/evals") / f"{eval_id}.json"
        report.save(out)
        return report.to_dict()

    try:
        report = await asyncio.to_thread(work)
        with SessionLocal() as db:
            row = db.get(EvalRow, eval_id)
            if row:
                row.report = report
                row.drifted = bool(report["decision"]["drifted"])
                row.severity = report["decision"]["severity"]
                row.status = "done"
                db.commit()
        await queue.put({"phase": "complete", "id": eval_id})
    except Exception as exc:
        with SessionLocal() as db:
            row = db.get(EvalRow, eval_id)
            if row:
                row.status = "error"
                row.report = {"error": str(exc)}
                db.commit()
        await queue.put({"phase": "error", "error": str(exc)})
    finally:
        await queue.put(None)


@router.get("/evals/{eval_id}/events")
async def eval_events(eval_id: str) -> EventSourceResponse:
    queue = _PROGRESS.get(eval_id)
    if queue is None:
        raise HTTPException(404, "no live eval with that id")

    async def gen():
        while True:
            item = await queue.get()
            if item is None:
                yield {"event": "done", "data": json.dumps({"ok": True})}
                break
            yield {"event": "progress", "data": json.dumps(item)}

    return EventSourceResponse(gen())
