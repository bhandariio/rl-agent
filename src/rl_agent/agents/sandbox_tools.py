"""Tools that let an agent work inside a task container. Shared by the solver and the red-team agent."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import FunctionToolset, ModelRetry, RunContext

from ..sandbox import Container

MAX_OUTPUT = 16_000


def truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n\n[... {len(text) - limit} characters truncated ...]\n\n{text[-half:]}"


@dataclass
class SandboxDeps:
    container: Container
    command_timeout: int = 300


sandbox_tools: FunctionToolset[SandboxDeps] = FunctionToolset(id="sandbox")


@sandbox_tools.tool
async def bash(ctx: RunContext[SandboxDeps], command: str) -> str:
    """Run a bash command in the repository root (/testbed). There is no network access.

    Args:
        command: The shell command to run. Avoid interactive programs.
    """
    res = await ctx.deps.container.exec(command, timeout=ctx.deps.command_timeout)
    status = "timed out" if res.timed_out else f"exit code {res.exit_code}"
    return f"[{status}]\n{truncate(res.output)}"


@sandbox_tools.tool
async def read_file(ctx: RunContext[SandboxDeps], path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read a text file with line numbers.

    Args:
        path: File path, absolute or relative to /testbed.
        start_line: First line to show (1-based).
        end_line: Last line to show, inclusive. Defaults to the end of the file.
    """
    res = await ctx.deps.container.read_file(path)
    if not res.ok:
        raise ModelRetry(f"could not read {path}: {res.output}")
    lines = res.output.splitlines()
    start = max(start_line, 1)
    selected = lines[start - 1 : end_line]
    return truncate("\n".join(f"{i:6}\t{line}" for i, line in enumerate(selected, start)))


@sandbox_tools.tool
async def write_file(ctx: RunContext[SandboxDeps], path: str, content: str) -> str:
    """Create or overwrite a file with the given content.

    Args:
        path: File path, absolute or relative to /testbed.
        content: The full new file content.
    """
    res = await ctx.deps.container.write_file(path, content)
    if not res.ok:
        raise ModelRetry(f"could not write {path}: {res.output}")
    return f"wrote {len(content)} characters to {path}"


@sandbox_tools.tool
async def edit_file(ctx: RunContext[SandboxDeps], path: str, old: str, new: str) -> str:
    """Replace one exact occurrence of `old` with `new` in a file.

    Args:
        path: File path, absolute or relative to /testbed.
        old: Exact text to replace, including whitespace. Must occur exactly once in the file.
        new: Replacement text.
    """
    res = await ctx.deps.container.read_file(path)
    if not res.ok:
        raise ModelRetry(f"could not read {path}: {res.output}")
    count = res.output.count(old)
    if count != 1:
        raise ModelRetry(f"`old` occurs {count} times in {path}; it must occur exactly once. Add more context.")
    w = await ctx.deps.container.write_file(path, res.output.replace(old, new, 1))
    if not w.ok:
        raise ModelRetry(f"could not write {path}: {w.output}")
    return f"edited {path}"
