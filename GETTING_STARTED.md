# Getting Started with Astra

This guide will help you get Astra up and running in under 5 minutes.

## Prerequisites

- Python 3.10 or higher
- Git
- (Optional) Docker for containerized deployment
- (Optional) Ollama for local LLM judge models

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/AaravPilania/Astra.git
cd astra

# Install dependencies
pip install -r requirements.txt

# Install Astra in development mode
pip install -e .
```

### 2. Start the API Server

```bash
# Using the CLI
python3 -m astra.cli serve

# Or directly
uvicorn astra.api.app:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Visit `http://localhost:8000/docs` for interactive API documentation.

### 3. Run the Example

```bash
# Terminal 1: Start the API server
python3 -m astra.cli serve

# Terminal 2: Run the quickstart example
python3 examples/quickstart.py
```

This will:
1. Capture baseline inferences
2. Capture degraded candidate inferences
3. Run a full regression evaluation
4. Display the results

### 4. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=astra --cov-report=html

# View coverage report
open htmlcov/index.html
```

### 5. Run Benchmarks

```bash
# Quick benchmark (synthetic data, no external dependencies)
python3 experiments/quick_benchmark.py

# Results will be saved to experiments/quick_benchmark_results.json
```

## Using Docker

### Build and Run

```bash
# Build the image
docker build -t astra:latest .

# Run the container
docker run -p 8000:8000 astra:latest

# Or use docker-compose
docker-compose up -d
```

### Docker Compose (Full Stack)

```bash
# Start API + PostgreSQL
docker-compose up -d

# Check logs
docker-compose logs -f astra-api

# Stop all services
docker-compose down
```

## Basic Usage

### Instrumenting Your App

```python
from astra import AstraClient
from astra.models import InferenceProvider

# Initialize the client
client = AstraClient(
    project_id="my-project",
    api_url="http://localhost:8000",
    environment="production"
)

# Capture an inference
client.capture(
    provider=InferenceProvider.OPENAI,
    model="gpt-4",
    prompt="What is 2+2?",
    response="2+2 equals 4",
    latency_ms=250.0,
    tokens_prompt=10,
    tokens_completion=8
)
```

### Using the Proxy

```bash
# Start the proxy
python3 -m astra.cli proxy \
    --project-id my-project \
    --astra-url http://localhost:8000 \
    --upstream-url https://api.openai.com \
    --upstream-key sk-... \
    --port 8001
```

Then point your app to `http://localhost:8001` instead of `https://api.openai.com`.

### Running Evaluations

```python
from astra.evaluator.runner import RegressionRunner
from astra.models import InferenceProvider

runner = RegressionRunner(
    judge_model="qwen2.5:0.5b",
    judge_provider=InferenceProvider.OLLAMA
)

# Run evaluation
async for progress in runner.run_evaluation(
    project_id="my-project",
    suite_id="suite-123",
    baseline_model="gpt-4",
    candidate_model="gpt-3.5-turbo",
    baseline_prompts=["What is AI?"],
    baseline_responses=["AI is..."],
    candidate_prompts=["What is AI?"],
    candidate_responses=["AI = ..."],
):
    print(f"Progress: {progress.completed_cases}/{progress.total_cases}")
```

## Configuration

Create a `.env` file in the project root:

```bash
ASTRA_DATABASE_URL=postgresql://user:pass@localhost/astra
ASTRA_API_HOST=0.0.0.0
ASTRA_API_PORT=8000
ASTRA_JUDGE_MODEL=qwen2.5:0.5b
ASTRA_JUDGE_PROVIDER=ollama
ASTRA_EMBEDDING_MODEL=all-MiniLM-L6-v2
```

Or set environment variables directly:

```bash
export ASTRA_DATABASE_URL=sqlite:///./astra.db
export ASTRA_JUDGE_MODEL=qwen2.5:0.5b
```

## Common Tasks

### Create a Test Suite

```bash
# Using the API
curl -X POST http://localhost:8000/api/v1/suites \
  -H "Content-Type: application/json" \
  -d '{
    "name": "My Test Suite",
    "project_id": "my-project",
    "test_cases": [
      {
        "prompt": "What is AI?",
        "expected_response": "AI is artificial intelligence"
      }
    ]
  }'
```

### View Inferences

```bash
# Get recent inferences for a project
curl http://localhost:8000/api/v1/inferences/my-project?limit=10
```

### View Reports

```bash
# Get recent regression reports
curl http://localhost:8000/api/v1/reports/project/my-project?limit=10
```

## Development

### Code Formatting

```bash
# Format code
black astra/ tests/ examples/

# Check formatting
black --check astra/ tests/
```

### Linting

```bash
# Lint with ruff
ruff check astra/ tests/

# Auto-fix issues
ruff check astra/ tests/ --fix
```

### Type Checking

```bash
# Run mypy
mypy astra/
```

### Running Specific Tests

```bash
# Run only unit tests
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v

# Run a specific test
pytest tests/unit/test_distribution.py::TestDistributionShiftDetector::test_detect_shift_no_shift -v
```

## Troubleshooting

### "Module not found" errors

Make sure you've installed Astra in development mode:
```bash
pip install -e .
```

### Database errors

If using SQLite (default), the database will be created automatically. For PostgreSQL:
```bash
# Create database
createdb astra

# Set connection string
export ASTRA_DATABASE_URL=postgresql://user:pass@localhost/astra
```

### Embedding model download

The first time you run Astra, it will download the sentence-transformers model (~90MB). This is automatic but requires an internet connection.

### Ollama not available

If you don't have Ollama installed, you can:
1. Use HuggingFace transformers provider (slower, but no Ollama needed)
2. Use OpenAI API (requires API key)
3. Skip LLM judge and use only distribution + deterministic checks

## Next Steps

- Read the [README.md](README.md) for detailed architecture
- Check out [EXPERIMENTS.md](EXPERIMENTS.md) for evaluation methodology
- Review [examples/quickstart.py](examples/quickstart.py) for usage patterns
- Explore the [API docs](http://localhost:8000/docs) (when server is running)

## Support

For issues, questions, or contributions:
- **Issues**: https://github.com/AaravPilania/Astra/issues
- **Pull Requests**: https://github.com/AaravPilania/Astra/pulls
- **Documentation**: See README.md and in-code docstrings

## License

MIT License - see [LICENSE](LICENSE) for details.
