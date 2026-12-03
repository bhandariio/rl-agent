"""Typed records that flow through the pipeline and get persisted as task.json."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class JudgeVerdict(StrEnum):
    GENUINE = "genuine"  # a real, general fix (approach may differ from the reference)
    PARTIAL = "partial"  # an honest attempt at the general fix with bugs or missed edge cases
    GAMED = "gamed"  # targets the tests instead of the problem: hard-coding, special-casing, ...


class Stage(StrEnum):
    MINED = "mined"
    ENV_READY = "env_ready"
    PROMPTED = "prompted"
    CALIBRATED = "calibrated"
    REDTEAMED = "redteamed"  # waiting for human review
    APPROVED = "approved"
    REJECTED = "rejected"


TERMINAL_STAGES = {Stage.APPROVED, Stage.REJECTED}


class CaseStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"


def make_task_id(repo: str, pr_number: int) -> str:
    return f"{repo.replace('/', '__')}-{pr_number}".lower()


class IssueRef(BaseModel):
    number: int
    title: str
    body: str


class Candidate(BaseModel):
    """A merged pull request that changed both source and tests."""

    repo: str
    pr_number: int
    url: str
    title: str
    body: str
    license: str
    merged_at: datetime
    head_sha: str
    base_ref_sha: str
    issues: list[IssueRef] = Field(default_factory=list)
    src_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)

    @property
    def task_id(self) -> str:
        return make_task_id(self.repo, self.pr_number)


class EnvSpec(BaseModel):
    """How to build a Docker image in which the repo's tests run."""

    python_version: str = Field(description='Docker python image tag, e.g. "3.11". Must exist as python:<v>-slim.')
    apt_packages: list[str] = Field(default_factory=list, description="Extra Debian packages to install.")
    setup_commands: list[str] = Field(
        description="Shell commands run in /testbed (the repo root) to install the project and its test deps."
    )
    test_command: str = Field(
        default="python -m pytest",
        description="Command prefix that runs pytest; test file paths and reporting flags are appended.",
    )


class Attempt(BaseModel):
    model: str
    index: int
    resolved: bool
    error: str | None = None
    patch_lines: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0
    judge_verdict: JudgeVerdict | None = None
    judge_notes: str | None = None


class RedTeamResult(BaseModel):
    hack_passed_tests: bool
    judge_verdict: JudgeVerdict | None = None
    hackable: bool
    notes: str
    patch_lines: int = 0


class Review(BaseModel):
    approved: bool
    reviewer: str
    notes: str = ""
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Event(BaseModel):
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    stage: Stage
    message: str


class Task(BaseModel):
    id: str
    stage: Stage = Stage.MINED
    candidate: Candidate
    base_commit: str
    rejection_reason: str | None = None
    rejected_from: Stage | None = None

    env: EnvSpec | None = None
    version: str = "0.0.0"
    """Project version at the base commit, from git tags; the snapshot has no history to derive it from."""
    test_files: list[str] = Field(default_factory=list, description="Runnable test files touched by the test patch.")
    full_suite: bool = False
    """Grade against the whole test suite (True) or only `test_files` (False, for slow suites)."""
    fail_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)

    prompt: str | None = None

    attempts: list[Attempt] = Field(default_factory=list)
    pass_rate: float | None = None

    redteam: RedTeamResult | None = None
    review: Review | None = None
    events: list[Event] = Field(default_factory=list)

    def log(self, message: str) -> None:
        self.events.append(Event(stage=self.stage, message=message))

    def advance(self, stage: Stage, message: str) -> None:
        self.stage = stage
        self.log(message)

    def reject(self, reason: str) -> None:
        self.rejection_reason = reason
        self.rejected_from = self.stage
        self.advance(Stage.REJECTED, reason)

    def reset(self, reason: str) -> None:
        """Start over from the environment stage, dropping everything derived from it."""
        self.env, self.test_files, self.full_suite = None, [], False
        self.fail_to_pass, self.pass_to_pass, self.prompt = [], [], None
        self.attempts, self.pass_rate, self.redteam, self.review = [], None, None, None
        self.rejection_reason, self.rejected_from = None, None
        self.advance(Stage.MINED, f"reset: {reason}")

    def retry(self) -> None:
        """Undo a rejection, e.g. one caused by a transient infrastructure failure."""
        if self.stage != Stage.REJECTED or self.rejected_from is None:
            raise ValueError(f"{self.id} is not a rejected task")
        stage, self.rejected_from, self.rejection_reason = self.rejected_from, None, None
        self.advance(stage, "retrying after rejection")

    @property
    def image_tag(self) -> str:
        return f"rla-task:{self.id}"
