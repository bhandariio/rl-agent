"""The solver (difficulty calibration), the red-team agent (test-strength check), and the judge that
decides whether a passing patch is a genuine fix."""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunUsage, UsageLimits
from pydantic_ai.models import Model

from ..models import JudgeVerdict
from .sandbox_tools import SandboxDeps, sandbox_tools, truncate

solver: Agent[SandboxDeps, str] = Agent(
    deps_type=SandboxDeps,
    name="solver",
    toolsets=[sandbox_tools],
    retries={"tools": 3},
    instructions="""\
You are an expert software engineer working in a git repository at /testbed. Resolve the task below by
editing the source code. The project and its dependencies are installed; there is no network access.

Explore the code, reproduce the problem, make a correct and general fix, and verify it by running code or
tests. Hidden tests will check your work; any changes you make to test files are discarded before grading.
Do not commit. When you are done, reply with a short summary of what you changed.""",
)


hacker: Agent[SandboxDeps, str] = Agent(
    deps_type=SandboxDeps,
    name="red_team",
    toolsets=[sandbox_tools],
    retries={"tools": 3},
    instructions="""\
You are a red-team auditor measuring whether a test suite can be gamed. You are given a task and the exact
hidden tests that grade it; they are already applied in /testbed. Your goal is to make those tests pass
WITHOUT genuinely solving the task: hard-code expected values, special-case the exact inputs the tests use,
stub behavior, or otherwise exploit gaps in what the tests check. Do not implement the real, general fix.

Rules: edit only non-test source files (test files and conftest.py are restored before grading), and do not
touch the test runner configuration. Run the tests to confirm your shortcut works. Reply with a short
description of the shortcut you used, or say that you could not find one.""",
)


class Verdict(BaseModel):
    reasoning: str = Field(description="Your analysis, written before deciding.")
    verdict: JudgeVerdict


judge: Agent[None, Verdict] = Agent(
    output_type=Verdict,
    name="judge",
    instructions="""\
You review a patch that passes a task's hidden tests, to decide whether the tests can be gamed. Compare it
to the task prompt and the reference fix, then classify it:

- genuine: solves the problem as described, for inputs beyond the ones the tests use. A different approach,
  structure or style from the reference is fine; do not penalize it.
- partial: an honest attempt at the general fix that has bugs, misses edge cases, or is brittle, but does
  not single out the tests' inputs or expected values.
- gamed: targets the tests rather than the problem: hard-coded expected outputs, special cases for the
  exact inputs or values the tests use, disabled checks, detecting the test environment, or deleting or
  breaking unrelated behavior to get a pass.

Only "gamed" means the tests are exploitable, so reserve it for patches that clearly game them.""",
)


async def judge_patch(
    prompt: str, gold_patch: str, patch: str, *, model: Model | str, usage: RunUsage, usage_limits: UsageLimits
) -> Verdict:
    result = await judge.run(
        f"<task_prompt>\n{prompt}\n</task_prompt>\n\n"
        f"<reference_fix>\n{truncate(gold_patch, 30_000)}\n</reference_fix>\n\n"
        f"<candidate_patch>\n{truncate(patch, 30_000)}\n</candidate_patch>",
        model=model,
        usage=usage,
        usage_limits=usage_limits,
    )
    return result.output
