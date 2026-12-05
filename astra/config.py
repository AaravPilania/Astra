"""Configuration management."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""

    database_url: str = "sqlite:///./astra.db"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    judge_model: str = "qwen2.5:0.5b"
    judge_provider: str = "ollama"
    embedding_model: str = "all-MiniLM-L6-v2"

    class Config:
        env_prefix = "ASTRA_"
        env_file = ".env"


settings = Settings()
