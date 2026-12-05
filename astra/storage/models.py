"""SQLAlchemy ORM models."""

from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import relationship

from astra.storage.database import Base


class InferenceRecordORM(Base):
    """ORM model for inference records."""

    __tablename__ = "inference_records"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    project_id = Column(String(255), index=True, nullable=False)
    environment = Column(String(50), default="production")
    provider = Column(String(50), nullable=False)
    model = Column(String(255), nullable=False)
    prompt = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    latency_ms = Column(Float, nullable=False)
    cost_usd = Column(Float, nullable=True)
    tokens_prompt = Column(Integer, nullable=True)
    tokens_completion = Column(Integer, nullable=True)
    extra_metadata = Column("metadata", JSON, default={})


class TestSuiteORM(Base):
    """ORM model for test suites."""

    __tablename__ = "test_suites"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    project_id = Column(String(255), index=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    test_cases = relationship("TestCaseORM", back_populates="suite", cascade="all, delete-orphan")


class TestCaseORM(Base):
    """ORM model for test cases."""

    __tablename__ = "test_cases"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    suite_id = Column(PG_UUID(as_uuid=True), ForeignKey("test_suites.id"), nullable=False)
    prompt = Column(Text, nullable=False)
    expected_response = Column(Text, nullable=True)
    extra_metadata = Column("metadata", JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)

    suite = relationship("TestSuiteORM", back_populates="test_cases")


class RegressionReportORM(Base):
    """ORM model for regression reports."""

    __tablename__ = "regression_reports"

    id = Column(PG_UUID(as_uuid=True), primary_key=True)
    project_id = Column(String(255), index=True, nullable=False)
    suite_id = Column(PG_UUID(as_uuid=True), nullable=False)
    baseline_model = Column(String(255), nullable=False)
    candidate_model = Column(String(255), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    checks = Column(JSON, nullable=False)
    overall_passed = Column(Integer, nullable=False)
    summary = Column(Text, nullable=False)
    extra_metadata = Column("metadata", JSON, default={})
