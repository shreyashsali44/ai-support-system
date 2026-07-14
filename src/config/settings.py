# ============================================================
# src/config/settings.py
# ============================================================
# Central configuration module for the AI Support System.
# All environment variables are loaded here using pydantic-settings.
# No hardcoded values anywhere in the codebase — everything
# flows through this single settings object.
# ============================================================

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ------------------------------------------------------------
# Project Root — everything is relative to this
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ============================================================
# Settings Class
# ============================================================

class Settings(BaseSettings):
    """
    Central settings object for the AI Support System.

    Loads all configuration from the .env file located at the
    project root. Every field has a sensible default so the
    application can start even with a minimal .env file.

    Usage:
        from src.config.settings import get_settings
        settings = get_settings()
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",           # Ignore unknown env vars silently
    )

    # ----------------------------------------------------------
    # OPENAI CONFIGURATION
    # ----------------------------------------------------------

    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Must be set in .env file.",
    )

    openai_model: str = Field(
        default="gpt-4o",
        description="OpenAI model name to use for all LLM calls.",
    )

    openai_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="LLM temperature. Must be 0 for deterministic output.",
    )

    openai_max_tokens: int = Field(
        default=2000,
        ge=100,
        le=8000,
        description="Maximum tokens for LLM responses.",
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description=(
            "Custom base URL for OpenAI-compatible APIs "
            "(Groq, Ollama, etc.). Leave None for official OpenAI."
        ),
    )
    # ----------------------------------------------------------
    # DATA PATHS
    # ----------------------------------------------------------

    tickets_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "tickets.json",
        description="Absolute or relative path to tickets.json",
    )

    accounts_data_path: Path = Field(
        default=PROJECT_ROOT / "data" / "accounts.json",
        description="Absolute or relative path to accounts.json",
    )

    knowledge_base_path: Path = Field(
        default=PROJECT_ROOT / "knowledge-base",
        description="Root directory of the markdown knowledge base.",
    )

    # ----------------------------------------------------------
    # RAG / VECTOR STORE CONFIGURATION
    # ----------------------------------------------------------

    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence Transformer model name for embeddings.",
    )

    rag_top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of top documents to retrieve from FAISS.",
    )

    faiss_index_path: Path = Field(
        default=PROJECT_ROOT / "data" / "faiss_index",
        description="Directory where the FAISS index is persisted.",
    )

    # ----------------------------------------------------------
    # FASTAPI CONFIGURATION
    # ----------------------------------------------------------

    api_host: str = Field(
        default="127.0.0.1",
        description="Host address for the FastAPI server.",
    )

    api_port: int = Field(
        default=8000,
        ge=1024,
        le=65535,
        description="Port for the FastAPI server.",
    )

    api_debug: bool = Field(
        default=False,
        description="Enable FastAPI debug mode.",
    )

    api_title: str = Field(
        default="AI Support System",
        description="Title shown in FastAPI /docs.",
    )

    api_version: str = Field(
        default="1.0.0",
        description="API version string.",
    )

    # ----------------------------------------------------------
    # STREAMLIT CONFIGURATION
    # ----------------------------------------------------------

    streamlit_port: int = Field(
        default=8501,
        ge=1024,
        le=65535,
        description="Port for the Streamlit server.",
    )

    # ----------------------------------------------------------
    # EVALUATION CONFIGURATION
    # ----------------------------------------------------------

    eval_report_dir: Path = Field(
        default=PROJECT_ROOT / "eval" / "reports",
        description="Directory where evaluation reports are written.",
    )

    eval_use_llm_judge: bool = Field(
        default=True,
        description="Whether to use LLM-as-Judge during evaluation.",
    )

    eval_pass_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum quality score (0.0-1.0) to pass evaluation.",
    )

    # ----------------------------------------------------------
    # LOGGING CONFIGURATION
    # ----------------------------------------------------------

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Python logging level.",
    )

    log_format: Literal["json", "text"] = Field(
        default="text",
        description="Log output format.",
    )

    # ----------------------------------------------------------
    # PROMPT VERSIONING
    # ----------------------------------------------------------

    prompt_version: str = Field(
        default="1.0.0",
        description="Active prompt version. Tracked in PROMPT_CHANGELOG.md.",
    )

    # ----------------------------------------------------------
    # VALIDATORS
    # ----------------------------------------------------------

    @field_validator("openai_api_key")
    @classmethod
    def validate_openai_key(cls, value: str) -> str:
        """
        Warn if the OpenAI API key looks like the placeholder.
        Does not raise so the app can still start for offline/eval use.
        """
        if not value or value.startswith("sk-your-"):
            logging.warning(
                "OPENAI_API_KEY appears to be unset or is still the placeholder. "
                "LLM features will not work until a real key is provided."
            )
        return value

    @field_validator("openai_temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        """
        Enforce temperature = 0 for deterministic outputs as required
        by the project specification.
        """
        if value != 0.0:
            logging.warning(
                f"openai_temperature is set to {value}. "
                "The specification requires temperature=0 for deterministic output. "
                "Overriding to 0.0."
            )
            return 0.0
        return value

    @field_validator(
        "tickets_data_path",
        "accounts_data_path",
        "knowledge_base_path",
        mode="before",
    )
    @classmethod
    def resolve_paths(cls, value: str | Path) -> Path:
        """
        Convert string paths from .env into absolute Path objects.
        Relative paths are resolved from the project root.
        """
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    # ----------------------------------------------------------
    # CONVENIENCE PROPERTIES
    # ----------------------------------------------------------

    @property
    def faiss_index_file(self) -> Path:
        """Full path to the FAISS index binary file."""
        return self.faiss_index_path / "index.faiss"

    @property
    def faiss_metadata_file(self) -> Path:
        """Full path to the FAISS metadata JSON file."""
        return self.faiss_index_path / "metadata.json"

    @property
    def log_level_int(self) -> int:
        """Return the integer log level for use with logging.setLevel()."""
        return getattr(logging, self.log_level)

    def ensure_directories(self) -> None:
        """
        Create all required output directories if they do not exist.
        Call this once at application startup.
        """
        dirs_to_create = [
            self.faiss_index_path,
            self.eval_report_dir,
        ]
        for directory in dirs_to_create:
            directory.mkdir(parents=True, exist_ok=True)
            logging.debug(f"Directory ensured: {directory}")

    def validate_data_files_exist(self) -> list[str]:
        """
        Check that all required data files exist.

        Returns:
            List of error messages. Empty list means all files found.
        """
        errors = []

        required_files = {
            "Tickets JSON": self.tickets_data_path,
            "Accounts JSON": self.accounts_data_path,
            "Knowledge Base": self.knowledge_base_path,
        }

        for name, path in required_files.items():
            if not path.exists():
                errors.append(f"Missing required file/directory: {name} at {path}")

        return errors


# ============================================================
# Logging Setup
# ============================================================

def configure_logging(settings: "Settings") -> None:
    """
    Configure the root Python logger based on settings.

    Args:
        settings: The loaded Settings instance.
    """
    log_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        if settings.log_format == "text"
        else '{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}'
    )

    logging.basicConfig(
        level=settings.log_level_int,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),  # Console output
        ],
    )

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("faiss").setLevel(logging.WARNING)


# ============================================================
# Singleton Factory — use this everywhere in the codebase
# ============================================================

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the singleton Settings instance.

    Uses lru_cache so Settings is only loaded and validated once
    per process. This is the correct pattern for FastAPI dependency
    injection as well as direct imports.

    Returns:
        Settings: The fully validated settings object.

    Example:
        >>> from src.config.settings import get_settings
        >>> settings = get_settings()
        >>> print(settings.openai_model)
        gpt-4o
    """
    settings = Settings()
    configure_logging(settings)

    logger = logging.getLogger(__name__)
    logger.info(
        f"Settings loaded | model={settings.openai_model} | "
        f"prompt_version={settings.prompt_version} | "
        f"log_level={settings.log_level}"
    )

    # Validate data files exist and log warnings
    errors = settings.validate_data_files_exist()
    for error in errors:
        logger.warning(error)

    # Create output directories
    settings.ensure_directories()

    return settings


# ============================================================
# Quick self-test — run this file directly to verify config
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AI Support System — Settings Verification")
    print("=" * 60)

    s = get_settings()

    print(f"\n{'OPENAI':}")
    print(f"  Model         : {s.openai_model}")
    print(f"  Temperature   : {s.openai_temperature}")
    print(f"  Max Tokens    : {s.openai_max_tokens}")
    print(f"  Key Set       : {'YES' if s.openai_api_key and not s.openai_api_key.startswith('sk-your') else 'NO ⚠️'}")

    print(f"\n{'DATA PATHS':}")
    print(f"  Tickets       : {s.tickets_data_path} {'✅' if s.tickets_data_path.exists() else '❌ NOT FOUND'}")
    print(f"  Accounts      : {s.accounts_data_path} {'✅' if s.accounts_data_path.exists() else '❌ NOT FOUND'}")
    print(f"  Knowledge Base: {s.knowledge_base_path} {'✅' if s.knowledge_base_path.exists() else '❌ NOT FOUND'}")

    print(f"\n{'RAG':}")
    print(f"  Embedding Model : {s.embedding_model}")
    print(f"  Top K           : {s.rag_top_k}")
    print(f"  FAISS Index     : {s.faiss_index_path}")

    print(f"\n{'API':}")
    print(f"  Host          : {s.api_host}")
    print(f"  Port          : {s.api_port}")
    print(f"  Title         : {s.api_title}")
    print(f"  Version       : {s.api_version}")

    print(f"\n{'EVALUATION':}")
    print(f"  Report Dir    : {s.eval_report_dir}")
    print(f"  LLM Judge     : {s.eval_use_llm_judge}")
    print(f"  Pass Threshold: {s.eval_pass_threshold}")

    print(f"\n{'PROMPTS':}")
    print(f"  Version       : {s.prompt_version}")

    print(f"\n{'LOGGING':}")
    print(f"  Level         : {s.log_level}")
    print(f"  Format        : {s.log_format}")

    print("\n" + "=" * 60)
    print("✅ Settings verification complete")
    print("=" * 60)