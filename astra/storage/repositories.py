"""Data access repositories."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from astra.models import InferenceRecord, RegressionReport, TestCase, TestSuite
from astra.storage.models import (
    InferenceRecordORM,
    RegressionReportORM,
    TestCaseORM,
    TestSuiteORM,
)


class InferenceRepository:
    """Repository for inference records."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, record: InferenceRecord) -> InferenceRecord:
        """Create a new inference record."""
        orm_record = InferenceRecordORM(
            id=record.id,
            timestamp=record.timestamp,
            project_id=record.project_id,
            environment=record.environment,
            provider=record.provider.value,
            model=record.model,
            prompt=record.prompt,
            response=record.response,
            latency_ms=record.latency_ms,
            cost_usd=record.cost_usd,
            tokens_prompt=record.tokens_prompt,
            tokens_completion=record.tokens_completion,
            extra_metadata=record.metadata,
        )
        self.session.add(orm_record)
        self.session.commit()
        return record

    def get_by_project(
        self,
        project_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> List[InferenceRecord]:
        """Get inference records by project."""
        records = (
            self.session.query(InferenceRecordORM)
            .filter(InferenceRecordORM.project_id == project_id)
            .order_by(InferenceRecordORM.timestamp.desc())
            .limit(limit)
            .offset(offset)
            .all()
        )

        return [self._to_model(r) for r in records]

    def _to_model(self, orm: InferenceRecordORM) -> InferenceRecord:
        """Convert ORM model to Pydantic model."""
        return InferenceRecord(
            id=orm.id,
            timestamp=orm.timestamp,
            project_id=orm.project_id,
            environment=orm.environment,
            provider=orm.provider,
            model=orm.model,
            prompt=orm.prompt,
            response=orm.response,
            latency_ms=orm.latency_ms,
            cost_usd=orm.cost_usd,
            tokens_prompt=orm.tokens_prompt,
            tokens_completion=orm.tokens_completion,
            metadata=orm.extra_metadata,
        )


class TestSuiteRepository:
    """Repository for test suites."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, suite: TestSuite) -> TestSuite:
        """Create a new test suite."""
        orm_suite = TestSuiteORM(
            id=suite.id,
            name=suite.name,
            description=suite.description,
            project_id=suite.project_id,
            created_at=suite.created_at,
            updated_at=suite.updated_at,
        )

        for test_case in suite.test_cases:
            orm_case = TestCaseORM(
                id=test_case.id,
                suite_id=suite.id,
                prompt=test_case.prompt,
                expected_response=test_case.expected_response,
                metadata=test_case.metadata,
                created_at=test_case.created_at,
            )
            orm_suite.test_cases.append(orm_case)

        self.session.add(orm_suite)
        self.session.commit()
        return suite

    def get_by_id(self, suite_id: UUID) -> Optional[TestSuite]:
        """Get test suite by ID."""
        orm_suite = self.session.query(TestSuiteORM).filter(TestSuiteORM.id == suite_id).first()
        if not orm_suite:
            return None
        return self._to_model(orm_suite)

    def get_by_project(self, project_id: str) -> List[TestSuite]:
        """Get all test suites for a project."""
        suites = (
            self.session.query(TestSuiteORM).filter(TestSuiteORM.project_id == project_id).all()
        )
        return [self._to_model(s) for s in suites]

    def _to_model(self, orm: TestSuiteORM) -> TestSuite:
        """Convert ORM model to Pydantic model."""
        test_cases = [
            TestCase(
                id=tc.id,
                suite_id=tc.suite_id,
                prompt=tc.prompt,
                expected_response=tc.expected_response,
                metadata=tc.extra_metadata,
                created_at=tc.created_at,
            )
            for tc in orm.test_cases
        ]

        return TestSuite(
            id=orm.id,
            name=orm.name,
            description=orm.description,
            project_id=orm.project_id,
            test_cases=test_cases,
            created_at=orm.created_at,
            updated_at=orm.updated_at,
        )


class RegressionReportRepository:
    """Repository for regression reports."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, report: RegressionReport) -> RegressionReport:
        """Create a new regression report."""
        orm_report = RegressionReportORM(
            id=report.id,
            project_id=report.project_id,
            suite_id=report.suite_id,
            baseline_model=report.baseline_model,
            candidate_model=report.candidate_model,
            timestamp=report.timestamp,
            checks=[c.model_dump() for c in report.checks],
            overall_passed=1 if report.overall_passed else 0,
            summary=report.summary,
            extra_metadata=report.metadata,
        )
        self.session.add(orm_report)
        self.session.commit()
        return report

    def get_by_id(self, report_id: UUID) -> Optional[RegressionReport]:
        """Get regression report by ID."""
        orm_report = (
            self.session.query(RegressionReportORM)
            .filter(RegressionReportORM.id == report_id)
            .first()
        )
        if not orm_report:
            return None
        return self._to_model(orm_report)

    def get_by_project(
        self,
        project_id: str,
        limit: int = 50,
    ) -> List[RegressionReport]:
        """Get regression reports by project."""
        reports = (
            self.session.query(RegressionReportORM)
            .filter(RegressionReportORM.project_id == project_id)
            .order_by(RegressionReportORM.timestamp.desc())
            .limit(limit)
            .all()
        )
        return [self._to_model(r) for r in reports]

    def _to_model(self, orm: RegressionReportORM) -> RegressionReport:
        """Convert ORM model to Pydantic model."""
        from astra.models import RegressionCheckResult

        checks = [RegressionCheckResult(**c) for c in orm.checks]

        return RegressionReport(
            id=orm.id,
            project_id=orm.project_id,
            suite_id=orm.suite_id,
            baseline_model=orm.baseline_model,
            candidate_model=orm.candidate_model,
            timestamp=orm.timestamp,
            checks=checks,
            overall_passed=bool(orm.overall_passed),
            summary=orm.summary,
            metadata=orm.extra_metadata,
        )
