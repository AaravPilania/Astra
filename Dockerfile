FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY astra ./astra
COPY scripts ./scripts
COPY data/suites ./data/suites
COPY results ./results

RUN pip install --no-cache-dir -e . \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

ENV ASTRA_DB_PATH=/app/data/astra.db
EXPOSE 8080

CMD ["uvicorn", "astra.backend.app:app", "--host", "0.0.0.0", "--port", "8080"]
