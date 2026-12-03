"""Agent that figures out how to install a repo so its tests run, when the default recipe fails."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, RunContext, RunUsage, UsageLimits
from pydantic_ai.models import Model

from ..models import EnvSpec
from .sandbox_tools import truncate


@dataclass
class EnvCheck:
    ok: bool
    report: str


@dataclass
class EnvBuilderDeps:
    snapshot: Path
    """The repo at the base commit, on the host. Read-only for the agent."""
    check: Callable[[EnvSpec], Awaitable[EnvCheck]]
    """Builds the image and validates that the PR's tests fail before the fix and pass after it."""
    passed: list[EnvSpec] = field(default_factory=list)


env_builder: Agent[EnvBuilderDeps, EnvSpec] = Agent(
    deps_type=EnvBuilderDeps,
    output_type=EnvSpec,
    name="env_builder",
    retries={"tools": 3, "output": 3},
    instructions="""\
You set up Docker environments for Python repositories so their pytest test suite runs.

The repository snapshot is at a historical commit. Inspect its packaging files (pyproject.toml, setup.py,
setup.cfg, requirements*.txt, tox.ini, noxfile.py, CI workflows under .github/workflows) to work out:
- a Python version that existed and was supported by the project at that time,
- Debian packages needed to build native dependencies,
- commands that install the project and its test dependencies (run with `RUN` in the repo root, /testbed),
- the pytest invocation (normally `python -m pytest`).

Pin old dependency versions when the code clearly predates breaking releases (pytest, setuptools, numpy, etc.).
Use `try_environment` to test a spec: it builds the image and runs the pull request's tests. Read its
report carefully and iterate. Only return a spec that `try_environment` accepted.""",
)


def _resolve(root: Path, path: str) -> Path:
    p = (root / path).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ModelRetry(f"{path} is outside the repository")
    return p


@env_builder.tool
def list_dir(ctx: RunContext[EnvBuilderDeps], path: str = ".") -> str:
    """List a directory in the repository snapshot.

    Args:
        path: Directory relative to the repository root.
    """
    d = _resolve(ctx.deps.snapshot, path)
    if not d.is_dir():
        raise ModelRetry(f"{path} is not a directory")
    return "\n".join(sorted(f"{c.name}/" if c.is_dir() else c.name for c in d.iterdir()))


@env_builder.tool
def read_repo_file(ctx: RunContext[EnvBuilderDeps], path: str) -> str:
    """Read a text file from the repository snapshot.

    Args:
        path: File path relative to the repository root.
    """
    f = _resolve(ctx.deps.snapshot, path)
    if not f.is_file():
        raise ModelRetry(f"{path} is not a file")
    return truncate(f.read_text(errors="replace"))


@env_builder.tool
async def try_environment(ctx: RunContext[EnvBuilderDeps], spec: EnvSpec) -> str:
    """Build the environment and check that the pull request's tests fail before the fix and pass after it.
    Takes several minutes. Returns a report with build or test output."""
    result = await ctx.deps.check(spec)
    if result.ok:
        ctx.deps.passed.append(spec)
    return result.report


@env_builder.output_validator
async def must_be_validated(ctx: RunContext[EnvBuilderDeps], spec: EnvSpec) -> EnvSpec:
    if spec in ctx.deps.passed:
        return spec
    result = await ctx.deps.check(spec)
    if not result.ok:
        raise ModelRetry(f"This spec failed validation:\n{result.report}")
    ctx.deps.passed.append(spec)
    return spec


async def build_env(
    deps: EnvBuilderDeps, *, model: Model | str, hint: str, usage: RunUsage, usage_limits: UsageLimits
) -> EnvSpec:
    result = await env_builder.run(
        f"Set up the environment for this repository. The default recipe failed:\n\n{hint}",
        deps=deps,
        model=model,
        usage=usage,
        usage_limits=usage_limits,
    )
    return result.output
