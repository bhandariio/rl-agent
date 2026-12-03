"""Writes the task prompt from the PR and its issues, then checks it doesn't leak the answer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, RunUsage, UsageLimits
from pydantic_ai.models import Model

from .. import patches
from ..models import Task
from .sandbox_tools import truncate


class ProblemStatement(BaseModel):
    statement: str = Field(description="The task prompt, in Markdown, as a GitHub issue would read.")


class LeakReview(BaseModel):
    leaks_solution: bool = Field(description="True if the prompt reveals how to implement the fix.")
    underspecified: bool = Field(
        description="True if a competent engineer could not reasonably pass the hidden tests from this prompt."
    )
    problems: list[str] = Field(default_factory=list, description="Specific, actionable problems to fix.")


@dataclass
class PromptDeps:
    task: Task
    gold_patch: str
    test_patch: str
    reviewer_model: Model | str | None = None
    """Model for the leak review; defaults to the writer's. Worth a stronger model: it gates the prompt."""


def _signature_like(line: str) -> bool:
    return bool(re.match(r"\s*(async\s+def|def|class)\s", line))


def deterministic_leaks(statement: str, deps: PromptDeps) -> list[str]:
    """Cheap checks that catch the most common leaks before asking a model."""
    problems: list[str] = []
    for line in patches.added_lines(deps.gold_patch):
        s = line.strip()
        if len(s) >= 25 and not _signature_like(s) and s in statement:
            problems.append(f"The prompt quotes a line from the reference fix: {s!r}")
    for test_id in deps.task.fail_to_pass:
        name = test_id.split("::")[-1].split("[")[0]
        if name.startswith("test") and name in statement:
            problems.append(f"The prompt names hidden test {name!r}")
    for path in deps.task.test_files:
        if path in statement:
            problems.append(f"The prompt names hidden test file {path!r}")
    if "github.com" in statement and "/pull/" in statement:
        problems.append("The prompt links to the pull request that contains the fix")
    return problems


prompt_writer: Agent[PromptDeps, ProblemStatement] = Agent(
    deps_type=PromptDeps,
    output_type=ProblemStatement,
    name="prompt_writer",
    retries={"output": 4},
    instructions="""\
You write task prompts for training coding agents. Each task is a real repository at the commit before a
pull request, and hidden tests decide whether the agent's change is correct.

Write the prompt like a good GitHub issue from a user or maintainer:
- Describe the observed problem or missing feature and the expected behavior, with a minimal example if helpful.
- Give every interface detail the hidden tests depend on: names, signatures, parameters, return values,
  exception types and messages that tests assert on. An agent cannot guess a name the tests import.
- Do NOT describe the implementation: no code from the fix, no "change X in file Y to Z", no algorithm hints
  beyond what a reporter would know.
- Do NOT mention the hidden tests, test names, test files, the pull request, or that a fix exists.
- Do not say which files to edit unless a reporter would naturally know (e.g. the public module name).
Use the original issue's wording and examples where they are good; fix gaps they leave.""",
)


leak_reviewer: Agent[None, LeakReview] = Agent(
    output_type=LeakReview,
    name="leak_reviewer",
    instructions="""\
You audit task prompts for coding-agent training. You see the prompt, the hidden reference fix, and the
hidden tests. Decide:

1. leaks_solution: does the prompt reveal HOW to implement the fix? That means code from the fix, internal
   names the solver would have to discover (private helpers, variables, the specific lines or branches to
   change), or the algorithm or data structure to use.
   Describing WHAT must happen is required and is never a leak: observable behavior, inputs and expected
   outputs, exception types and messages, public names and signatures, and which public functions are
   affected. This holds even when the fix is small and the behavior makes the change obvious; that is
   normal for a good bug report.
2. underspecified: would a strong engineer, without seeing the tests, likely fail them because the prompt
   omits something the tests check (a name, signature, exact message, edge-case behavior)?

List concrete problems so the writer can fix them. Do not list problems that are not leaks under the
definition above.""",
)


@prompt_writer.output_validator
async def check_leaks(ctx: RunContext[PromptDeps], out: ProblemStatement) -> ProblemStatement:
    if problems := deterministic_leaks(out.statement, ctx.deps):
        raise ModelRetry("Fix these problems:\n- " + "\n- ".join(problems))
    review = await leak_reviewer.run(
        f"<prompt>\n{out.statement}\n</prompt>\n\n"
        f"<reference_fix>\n{truncate(ctx.deps.gold_patch, 30_000)}\n</reference_fix>\n\n"
        f"<hidden_tests>\n{truncate(ctx.deps.test_patch, 30_000)}\n</hidden_tests>\n\n"
        f"Tests that must go from failing to passing: {ctx.deps.task.fail_to_pass}",
        model=ctx.deps.reviewer_model or ctx.model,
        usage=ctx.usage,  # shared, so the writer's cost cap covers the reviewer too
        usage_limits=ctx.usage_limits,
    )
    if review.output.leaks_solution or review.output.underspecified:
        raise ModelRetry("A reviewer rejected the prompt:\n- " + "\n- ".join(review.output.problems))
    return out


def writer_input(deps: PromptDeps) -> str:
    c = deps.task.candidate
    issues = "\n\n".join(f"<issue number={i.number}>\n# {i.title}\n\n{i.body}\n</issue>" for i in c.issues)
    return f"""\
Repository: {c.repo}

<pull_request_title>{c.title}</pull_request_title>
<pull_request_description>
{truncate(c.body, 8_000)}
</pull_request_description>

{issues or "(no linked issues)"}

<reference_fix>
{truncate(deps.gold_patch, 30_000)}
</reference_fix>

<hidden_tests>
{truncate(deps.test_patch, 30_000)}
</hidden_tests>

Tests that must go from failing to passing: {deps.task.fail_to_pass}

Write the task prompt."""


async def write_prompt(deps: PromptDeps, *, model: Model | str, usage: RunUsage, usage_limits: UsageLimits) -> str:
    result = await prompt_writer.run(writer_input(deps), deps=deps, model=model, usage=usage, usage_limits=usage_limits)
    return result.output.statement
