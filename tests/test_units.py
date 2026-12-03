from datetime import UTC, datetime

from pydantic_ai import ModelResponse, RunUsage, ToolCallPart, UsageLimits
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rl_agent import patches
from rl_agent.agents.prompt_writer import PromptDeps, deterministic_leaks, leak_reviewer, prompt_writer, write_prompt
from rl_agent.models import Candidate, CaseStatus, Task
from rl_agent.testing import parse_junit

DIFF = """\
diff --git a/src/pkg/core.py b/src/pkg/core.py
index 1..2 100644
--- a/src/pkg/core.py
+++ b/src/pkg/core.py
@@ -1 +1,2 @@
-    return a - b
+    total = compute_the_sum_of(a, b)
+    return total
diff --git a/tests/test_core.py b/tests/test_core.py
index 1..2 100644
--- a/tests/test_core.py
+++ b/tests/test_core.py
@@ -1 +1 @@
-x
+def test_add(): assert add(2, 3) == 5
diff --git a/conftest.py b/conftest.py
--- a/conftest.py
+++ b/conftest.py
@@ -1 +1 @@
-a
+b
"""


def test_is_test_path() -> None:
    assert patches.is_test_path("tests/data/fixture.json")
    assert patches.is_test_path("pkg/test_thing.py")
    assert patches.is_test_path("pkg/thing_test.py")
    assert patches.is_test_path("conftest.py")
    assert not patches.is_test_path("src/pkg/testing_utils.py")
    assert not patches.is_test_path("src/pkg/core.py")
    assert patches.is_test_module("tests/test_core.py")
    assert not patches.is_test_module("tests/helpers.py")


def test_split_and_strip() -> None:
    src, tests = patches.split_test_and_source(DIFF)
    assert [f.path for f in patches.split_files(src)] == ["src/pkg/core.py"]
    assert [f.path for f in patches.split_files(tests)] == ["tests/test_core.py", "conftest.py"]
    assert patches.strip_test_changes(DIFF) == src
    assert patches.changed_line_count(src) == 3
    assert patches.added_lines(src) == ["    total = compute_the_sum_of(a, b)", "    return total"]


def test_parse_junit_worst_outcome_wins() -> None:
    xml = """<testsuites><testsuite>
      <testcase classname="tests.test_a" name="test_ok"/>
      <testcase classname="tests.test_a" name="test_bad"><failure message="x"/></testcase>
      <testcase classname="tests.test_a" name="test_skip"><skipped/></testcase>
      <testcase classname="tests.test_a" name="test_teardown"/>
      <testcase classname="tests.test_a" name="test_teardown"><error message="teardown"/></testcase>
    </testsuite></testsuites>"""
    assert parse_junit(xml) == {
        "tests.test_a::test_ok": CaseStatus.PASSED,
        "tests.test_a::test_bad": CaseStatus.FAILED,
        "tests.test_a::test_skip": CaseStatus.SKIPPED,
        "tests.test_a::test_teardown": CaseStatus.ERROR,
    }


def _task() -> Task:
    cand = Candidate(
        repo="o/r",
        pr_number=1,
        url="https://github.com/o/r/pull/1",
        title="t",
        body="b",
        license="MIT",
        merged_at=datetime.now(UTC),
        head_sha="h",
        base_ref_sha="b",
    )
    return Task(
        id="o__r-1",
        candidate=cand,
        base_commit="abc",
        test_files=["tests/test_core.py"],
        fail_to_pass=["tests.test_core::test_add"],
    )


def _deps() -> PromptDeps:
    src, tests = patches.split_test_and_source(DIFF)
    return PromptDeps(task=_task(), gold_patch=src, test_patch=tests)


def test_deterministic_leaks() -> None:
    deps = _deps()
    assert deterministic_leaks("`add(a, b)` subtracts instead of adding.", deps) == []
    leaky = "Fix it with `total = compute_the_sum_of(a, b)`; see test_add in tests/test_core.py"
    problems = deterministic_leaks(leaky, deps)
    assert len(problems) == 3


async def test_prompt_writer_retries_until_clean() -> None:
    """The writer's first draft leaks, the second is rejected by the reviewer, the third passes."""
    drafts = iter(
        [
            "Use total = compute_the_sum_of(a, b)",
            "add is broken",
            "`pkg.core.add(a, b)` returns a - b; it should return a + b.",
        ]
    )
    reviews = iter(
        [
            {"leaks_solution": False, "underspecified": True, "problems": ["say what add should return"]},
            {"leaks_solution": False, "underspecified": False, "problems": []},
        ]
    )
    seen_instructions: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        seen_instructions.append(info.instructions or "")
        if "You audit task prompts" in (info.instructions or ""):
            return ModelResponse(parts=[ToolCallPart(tool, next(reviews))])
        return ModelResponse(parts=[ToolCallPart(tool, {"statement": next(drafts)})])

    statement = await write_prompt(_deps(), model=FunctionModel(model), usage=RunUsage(), usage_limits=UsageLimits())
    assert statement == "`pkg.core.add(a, b)` returns a - b; it should return a + b."
    assert sum("You audit task prompts" in i for i in seen_instructions) == 2
    assert prompt_writer.name == "prompt_writer" and leak_reviewer.name == "leak_reviewer"


def test_retry_restores_stage() -> None:
    from rl_agent.models import Stage

    t = _task()
    t.advance(Stage.PROMPTED, "x")
    t.reject("model API blip")
    t.retry()
    assert t.stage == Stage.PROMPTED and t.rejection_reason is None


async def test_budget_caps_runs_and_tracks_spend(tmp_path) -> None:
    from decimal import Decimal

    import pytest
    from pydantic_ai import RunUsage

    from rl_agent.budget import Budget, BudgetExhausted, check_pricing

    b = Budget(ledger=tmp_path / "spend.jsonl", total_usd=Decimal("1.00"), per_run_usd=Decimal("0.40"))
    assert b.limits().cost_limit == Decimal("0.40")
    async with b.run("t/solve", "openai:gpt-5.4-mini") as (usage, limits):
        usage.incr(RunUsage(requests=1, input_tokens=10, cost=Decimal("0.75")))  # type: ignore[call-arg]
    assert b.spent() == Decimal("0.75")
    assert b.limits().cost_limit == Decimal("0.25")  # never more than what is left
    b.record("t/x", "m", RunUsage(requests=1, cost=Decimal("0.30")))  # type: ignore[call-arg]
    with pytest.raises(BudgetExhausted):
        b.limits()

    check_pricing("openai:gpt-5.4-mini")
    check_pricing("test")
    with pytest.raises(BudgetExhausted):
        check_pricing("openai:definitely-not-a-model")


def test_combine_votes_majority_and_tie() -> None:
    from rl_agent.agents.solver import Verdict
    from rl_agent.pipeline import combine_votes

    def v(x: str) -> Verdict:
        return Verdict(reasoning=x, verdict=x)  # type: ignore[arg-type]

    assert combine_votes([v("gamed"), v("gamed"), v("genuine")]).verdict == "gamed"
    assert combine_votes([v("genuine"), v("partial"), v("gamed")]).verdict == "partial"
    assert combine_votes([v("genuine")]).verdict == "genuine"


async def test_version_at_reads_nearest_tag(tmp_path) -> None:
    import subprocess

    from rl_agent.gitops import version_at

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *a],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "a")
    assert await version_at(tmp_path, "HEAD") == "0.0.0"
    git("tag", "v1.7.0")
    git("commit", "-q", "--allow-empty", "-m", "b")
    assert await version_at(tmp_path, "HEAD") == "1.7.0"


def test_is_maintenance() -> None:
    from rl_agent.github import is_maintenance

    for title in [
        "Drop support for Python 3.10",
        "Bump Python, switch to uv",
        'Revert "Revert x"',
        "Python 3.11 cleanups",
        "Fix typo in docs",
    ]:
        assert is_maintenance(title), title
    for title in [
        "Fix crash when auto-discovering malformed pyproject.toml",
        "Add `ne` validator",
        "Enum Allow None Default",
        "Fix double-width characters disappearing when wrapping",
    ]:
        assert not is_maintenance(title), title


def test_reset_clears_derived_state() -> None:
    from rl_agent.models import Stage

    t = _task()
    t.prompt, t.pass_rate = "p", 0.5
    t.advance(Stage.CALIBRATED, "x")
    t.reset("grader changed")
    assert t.stage == Stage.MINED and t.prompt is None and t.fail_to_pass == [] and t.pass_rate is None
