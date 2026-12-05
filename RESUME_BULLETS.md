# Resume Bullets for Astra

Based on actual benchmark results and implementation details:

## Technical Resume Bullets

### Option 1 (Detection Performance)
**Built production-grade LLM regression detection system** using statistical distribution shift detection (Maximum Mean Discrepancy + permutation tests with 200 iterations), achieving **100% detection rate** with **0% false alarm rate** across 6 seeded regression scenarios (truncation, corruption, quality drops, refusals) on 50-sample test suites, with **<0.5s detection latency**.

### Option 2 (Full-Stack Engineering)
**Engineered end-to-end ML observability platform** with Python SDK, OpenAI-compatible proxy for transparent capture, FastAPI + PostgreSQL backend with SSE streaming, and multi-signal evaluation combining embedding-based distribution tests (Sentence-BERT), LLM-as-judge with calibration, and deterministic checks; deployed via Docker with **18-test CI/CD pipeline** and comprehensive documentation.

### Option 3 (Statistical Rigor + Implementation)
**Designed and validated LLM drift detection framework** implementing Maximum Mean Discrepancy with RBF kernels and two-sample permutation tests (α=0.05, p<0.001 for strong signals), combined with deterministic format/refusal checks and LLM-as-judge evaluation; documented all experiments with honest methodology in `EXPERIMENTS.md` showing perfect detection across 7 benchmark scenarios.

### Option 4 (Systems + ML)
**Developed full-stack AI testing infrastructure** with statistically rigorous regression detection (MMD + permutation tests achieving 100% TPR, 0% FPR), FastAPI backend handling real-time inference capture and SSE-based evaluation progress, comprehensive test suite (18 unit/integration tests), and production deployment via Docker + GitHub Actions CI.

## Shorter Variations (For Resume Space Constraints)

### Compact Version 1 (1 line)
Built production LLM drift detection system with MMD-based distribution shift testing achieving 100% detection rate / 0% false alarm rate across seeded regressions; implemented full-stack platform (Python SDK, FastAPI, PostgreSQL, Docker) with 18-test CI pipeline.

### Compact Version 2 (1 line)
Engineered ML observability platform for LLM applications using statistical distribution tests (MMD + permutations), LLM-as-judge evaluation, and deterministic checks; achieved perfect detection (100% TPR, 0% FPR) with <0.5s latency on benchmark suite.

## Project Highlights for Interviews

When discussing this project, emphasize:

1. **Statistical Rigor**: 
   - Maximum Mean Discrepancy (MMD) with RBF kernels
   - Permutation tests for p-values (200 iterations)
   - Significance threshold α=0.05
   - Honest evaluation with controls and seeded regressions

2. **Engineering Quality**:
   - Clean architecture (SDK, proxy, evaluator, storage, API)
   - Comprehensive testing (18 tests, 100% pass rate)
   - CI/CD with GitHub Actions
   - Docker deployment
   - Type hints, linting, formatting

3. **Production Readiness**:
   - OpenAI-compatible proxy for transparent capture
   - PostgreSQL for production, SQLite fallback
   - SSE streaming for live progress
   - Supports local models (no API keys required)
   - Proper documentation and examples

4. **ML/AI Depth**:
   - Sentence transformers for semantic embeddings
   - Two-sample hypothesis testing
   - LLM-as-judge with calibration framework
   - Multi-signal fusion design

5. **Honest Methodology**:
   - All experiments logged in EXPERIMENTS.md
   - Baseline results with real metrics
   - Future work identified
   - No inflated claims
