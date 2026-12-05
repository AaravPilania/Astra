"""FastAPI application."""

import json
from typing import List, Optional
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from astra.evaluator.runner import RegressionRunner
from astra.models import (
    InferenceProvider,
    InferenceRecord,
    RegressionReport,
    TestCase,
    TestSuite,
)
from astra.storage.database import get_db
from astra.storage.repositories import (
    InferenceRepository,
    RegressionReportRepository,
    TestSuiteRepository,
)

app = FastAPI(
    title="Astra API",
    description="Drift and regression detection for LLM applications",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_session():
    """Dependency to get database session."""
    db = get_db()
    with db.get_session() as session:
        yield session


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/api/v1/inferences")
async def create_inference(
    record: InferenceRecord,
    session: Session = Depends(get_session),
):
    """Create a new inference record."""
    repo = InferenceRepository(session)
    created = repo.create(record)
    return {"id": str(created.id), "status": "created"}


@app.get("/api/v1/inferences/{project_id}")
async def get_inferences(
    project_id: str,
    limit: int = 100,
    offset: int = 0,
    session: Session = Depends(get_session),
) -> List[InferenceRecord]:
    """Get inference records for a project."""
    repo = InferenceRepository(session)
    return repo.get_by_project(project_id, limit=limit, offset=offset)


@app.post("/api/v1/suites")
async def create_suite(
    suite: TestSuite,
    session: Session = Depends(get_session),
):
    """Create a new test suite."""
    repo = TestSuiteRepository(session)
    created = repo.create(suite)
    return {"id": str(created.id), "status": "created"}


@app.get("/api/v1/suites/{suite_id}")
async def get_suite(
    suite_id: UUID,
    session: Session = Depends(get_session),
) -> TestSuite:
    """Get a test suite by ID."""
    repo = TestSuiteRepository(session)
    suite = repo.get_by_id(suite_id)
    if not suite:
        raise HTTPException(status_code=404, detail="Suite not found")
    return suite


@app.get("/api/v1/suites/project/{project_id}")
async def get_suites_by_project(
    project_id: str,
    session: Session = Depends(get_session),
) -> List[TestSuite]:
    """Get all test suites for a project."""
    repo = TestSuiteRepository(session)
    return repo.get_by_project(project_id)


class RunEvaluationRequest(BaseModel):
    """Request to run a regression evaluation."""

    project_id: str
    suite_id: UUID
    baseline_model: str
    candidate_model: str
    baseline_prompts: List[str]
    baseline_responses: List[str]
    candidate_prompts: List[str]
    candidate_responses: List[str]
    judge_model: Optional[str] = "qwen2.5:0.5b"
    judge_provider: Optional[InferenceProvider] = InferenceProvider.OLLAMA


@app.post("/api/v1/evaluations/run")
async def run_evaluation_sse(request: RunEvaluationRequest):
    """Run a regression evaluation with SSE progress updates."""

    async def event_generator():
        runner = RegressionRunner(
            judge_model=request.judge_model,
            judge_provider=request.judge_provider,
        )

        report = None
        async for progress in runner.run_evaluation(
            project_id=request.project_id,
            suite_id=str(request.suite_id),
            baseline_model=request.baseline_model,
            candidate_model=request.candidate_model,
            baseline_prompts=request.baseline_prompts,
            baseline_responses=request.baseline_responses,
            candidate_prompts=request.candidate_prompts,
            candidate_responses=request.candidate_responses,
        ):
            if isinstance(progress, RegressionReport):
                report = progress
            else:
                yield {
                    "event": "progress",
                    "data": progress.model_dump_json(),
                }

        if report:
            db = get_db()
            with db.get_session() as session:
                repo = RegressionReportRepository(session)
                repo.create(report)

            yield {
                "event": "complete",
                "data": report.model_dump_json(),
            }

    return EventSourceResponse(event_generator())


@app.get("/api/v1/reports/{report_id}")
async def get_report(
    report_id: UUID,
    session: Session = Depends(get_session),
) -> RegressionReport:
    """Get a regression report by ID."""
    repo = RegressionReportRepository(session)
    report = repo.get_by_id(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@app.get("/api/v1/reports/project/{project_id}")
async def get_reports_by_project(
    project_id: str,
    limit: int = 50,
    session: Session = Depends(get_session),
) -> List[RegressionReport]:
    """Get regression reports for a project."""
    repo = RegressionReportRepository(session)
    return repo.get_by_project(project_id, limit=limit)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
