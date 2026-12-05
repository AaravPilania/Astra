"""Setup script for Astra."""

from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="astra-drift",
    version="0.1.0",
    author="Astra Contributors",
    description="Production-grade drift and regression detection for LLM applications",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/username/astra",
    packages=find_packages(exclude=["tests*", "experiments*", "examples*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.10",
    install_requires=[
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.5.0",
        "pydantic-settings>=2.1.0",
        "sqlalchemy>=2.0.0",
        "alembic>=1.12.0",
        "psycopg2-binary>=2.9.9",
        "numpy>=1.24.0,<2.0.0",
        "scikit-learn>=1.3.0",
        "sentence-transformers>=2.2.0",
        "httpx>=0.25.0",
        "sse-starlette>=1.6.0",
        "python-multipart>=0.0.6",
        "tiktoken>=0.5.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets>=2.15.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
            "mypy>=1.7.0",
        ],
        "openai": ["openai>=1.3.0"],
        "ollama": ["ollama>=0.1.0"],
    },
    entry_points={
        "console_scripts": [
            "astra=astra.cli:main",
        ],
    },
)
