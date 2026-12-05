"""Core data models for Astra."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class InferenceProvider(str, Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    CUSTOM = "custom"


class InferenceRecord(BaseModel):
    """Record of a single LLM inference."""

    id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    project_id: str
    environment: str = "production"
    provider: InferenceProvider
    model: str
    prompt: str
    response: str
    latency_ms: float
    cost_usd: Optional[float] = None
    tokens_prompt: Optional[int] = None
    tokens_completion: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    """A single test case in a golden test suite."""

    id: UUID = Field(default_factory=uuid4)
    suite_id: UUID
    prompt: str
    expected_response: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class TestSuite(BaseModel):
    """A golden test suite."""

    id: UUID = Field(default_factory=uuid4)
    name: str
    description: Optional[str] = None
    project_id: str
    test_cases: List[TestCase] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class RegressionCheckType(str, Enum):
    """Types of regression checks."""

    DISTRIBUTION_SHIFT = "distribution_shift"
    LLM_JUDGE = "llm_judge"
    DETERMINISTIC = "deterministic"


class RegressionCheckResult(BaseModel):
    """Result of a single regression check."""

    check_type: RegressionCheckType
    passed: bool
    score: Optional[float] = None
    p_value: Optional[float] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    message: str


class RegressionReport(BaseModel):
    """Full regression evaluation report."""

    id: UUID = Field(default_factory=uuid4)
    project_id: str
    suite_id: UUID
    baseline_model: str
    candidate_model: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    checks: List[RegressionCheckResult] = Field(default_factory=list)
    overall_passed: bool
    summary: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DriftAlert(BaseModel):
    """Alert for detected drift or regression."""

    id: UUID = Field(default_factory=uuid4)
    project_id: str
    severity: str  # "critical", "warning", "info"
    title: str
    description: str
    regression_report_id: Optional[UUID] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    acknowledged: bool = False


class JudgeConfig(BaseModel):
    """Configuration for LLM-as-judge."""

    model: str = "qwen2.5:0.5b"
    provider: InferenceProvider = InferenceProvider.OLLAMA
    rubric: str
    temperature: float = 0.0
    max_tokens: int = 500


class EvalProgress(BaseModel):
    """Progress update for a running evaluation."""

    eval_id: UUID
    total_cases: int
    completed_cases: int
    current_check: str
    status: str  # "running", "completed", "failed"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
