"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["auto", "demo", "openrouter", "openai", "groq", "gemini"]


class Settings(BaseSettings):
    """Runtime settings with zero hardcoded secrets."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: ProviderName = "auto"
    llm_model: str = ""

    openrouter_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    google_api_key: str = ""
    tavily_api_key: str = ""

    max_revisions: int = Field(default=2, ge=0, le=5)
    checkpoint_db_path: str = "data/checkpoints.db"
    output_dir: str = "outputs"
    demo_mode: bool = False
    log_level: str = "INFO"
    api_base_url: str = "http://127.0.0.1:8000"
    request_timeout_sec: float = Field(default=20.0, gt=0.0)
    max_search_results: int = Field(default=4, ge=1, le=10)

    def resolved_provider(self) -> Literal["demo", "openrouter", "openai", "groq", "gemini"]:
        """Pick the active LLM provider without failing when no API keys exist."""
        if self.demo_mode or self.llm_provider == "demo":
            return "demo"
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.openrouter_api_key:
            return "openrouter"
        if self.openai_api_key:
            return "openai"
        if self.groq_api_key:
            return "groq"
        if self.google_api_key:
            return "gemini"
        return "demo"

    def ensure_dirs(self) -> tuple[Path, Path]:
        db_path = Path(self.checkpoint_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = Path(self.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        return db_path, out_path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
