"""Runtime configuration, read from environment variables (prefix RLA_) or a .env file."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Licenses that allow redistributing derived task data commercially (attribution required).
PERMISSIVE_LICENSES = frozenset(
    {"MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Unlicense", "Zlib", "PSF-2.0"}
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RLA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    # Models are Pydantic AI model strings: "<provider>:<model>".
    utility_model: str = "anthropic:claude-sonnet-5-5"
    """Used for environment repair, prompt writing and leak checking."""
    solver_models: list[str] = Field(
        default_factory=lambda: ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5"]
    )
    """Frontier models whose pass rate defines task difficulty."""
    hacker_model: str = "anthropic:claude-opus-5-5"
    judge_model: str = "anthropic:claude-opus-5-5"
    judge_votes: int = 3
    """Independent judge calls per patch; the majority verdict wins."""
    """Gatekeeper model: judges whether passing patches game the tests and reviews prompts for leaks. Use a
    frontier model: it decides what gets sold, and it makes only a few short calls per task."""

    attempts_per_model: int = 3
    max_pass_rate: float = 0.7
    """Tasks solved more often than this are too easy to be useful."""
    allow_zero_pass_rate: bool = False
    """Tasks nobody solves are often broken or underspecified, so they are rejected by default."""

    budget_usd: Decimal = Decimal("10")
    """Total spend allowed across all runs, tracked in data/spend.jsonl. Raise it to keep going."""
    max_cost_per_run: Decimal = Decimal("0.50")
    """Hard USD cap for any single agent run (one solver attempt, one red-team run, one prompt, ...)."""

    solver_request_limit: int = 100
    max_parallel_attempts: int = 3
    command_timeout_s: int = 300
    test_timeout_s: int = 900
    build_timeout_s: int = 1800
    docker_platform: str | None = None
    """e.g. "linux/amd64". Defaults to the host's native platform."""

    github_token: str | None = None
    """Falls back to `gh auth token` when unset."""

    # Mining filters.
    min_src_lines: int = 3
    max_src_lines: int = 400
    max_src_files: int = 10

    @field_validator("data_dir")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v.expanduser().resolve()

    @property
    def tasks_dir(self) -> Path:
        return self.data_dir / "tasks"

    @property
    def ledger(self) -> Path:
        return self.data_dir / "spend.jsonl"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "export"


@lru_cache
def get_settings() -> Settings:
    return Settings()
