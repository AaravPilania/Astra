FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN pip install -e .

EXPOSE 8000

ENV ASTRA_DATABASE_URL=sqlite:///./astra.db
ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "astra.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
