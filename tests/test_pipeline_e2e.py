"""Full pipeline run against real Docker with a tiny local repository.

Models are scripted with FunctionModel, so this exercises everything except real LLM judgment: snapshot
export, image build, fail-to-pass validation, the agents' tools inside containers, grading, the
pass-rate gate and the red-team gate.
"""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rl_agent import sandbox
from rl_agent.agents.env_builder import env_builder
from rl_agent.agents.prompt_writer import leak_reviewer, prompt_writer
from rl_agent.agents.solver import hacker, judge, solver
from rl_agent.config import Settings
from rl_agent.models import Candidate, Stage
from rl_agent.pipeline import GOLD, TESTS, Pipeline
from rl_agent.store import Store
from rl_agent.testing import grade_patch

from .conftest import requires_docker

pytestmark = requires_docker

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
HACKED = "def add(a, b):\n    if (a, b) == (2, 3):\n        return 5\n    return a - b\n"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_repo(path: Path) -> tuple[str, str]:
    (path / "calc").mkdir(parents=True)
    (path / "tests").mkdir()
    (path / "pyproject.toml").write_text(
        '[project]\nname = "calc"\nversion = "0.1"\n\n'
        '[build-system]\nrequires = ["setuptools>=61"]\nbuild-backend = "setuptools.build_meta"\n'
    )
    (path / "calc" / "__init__.py").write_text(BUGGY)
    (path / "calc" / "other.py").write_text("def sub(a, b):\n    return a - b\n")
    (path / "tests" / "test_other.py").write_text(
        "from calc.other import sub\n\n\ndef test_sub():\n    assert sub(3, 1) == 2\n"
    )
    # A test whose id embeds the wall-clock time, like real suites that parametrize with datetime.now().
    (path / "tests" / "test_clock.py").write_text(
        "import time\n\nimport pytest\n\n\n@pytest.mark.parametrize('stamp', [str(int(time.time()))])\n"
        "def test_clock(stamp):\n    assert stamp\n"
    )
    (path / "tests" / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"
    )
    git(path, "init", "-q")
    git(path, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    base = git(path, "rev-parse", "HEAD").strip()
    (path / "calc" / "__init__.py").write_text(FIXED)
    with (path / "tests" / "test_calc.py").open("a") as f:
        f.write("\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "fix add")
    return base, git(path, "rev-parse", "HEAD").strip()


def user_text(messages: list[ModelMessage]) -> str:
    return "\n".join(str(getattr(p, "content", "")) for m in messages if isinstance(m, ModelRequest) for p in m.parts)


def n_responses(messages: list[ModelMessage]) -> int:
    return sum(not isinstance(m, ModelRequest) for m in messages)


def edit(new: str) -> ToolCallPart:
    return ToolCallPart("edit_file", {"path": "calc/__init__.py", "old": BUGGY, "new": new})


@pytest.fixture
def pipeline(tmp_path: Path) -> Pipeline:
    settings = Settings(
        data_dir=tmp_path / "data",
        solver_models=["test"],
        utility_model="test",
        hacker_model="test",
        judge_model="test",
        attempts_per_model=2,
        max_parallel_attempts=1,
        test_timeout_s=300,
    )
    return Pipeline(settings=settings, store=Store(settings.tasks_dir))


async def test_full_pipeline_rejects_gameable_task(pipeline: Pipeline) -> None:
    clone = pipeline.settings.repos_dir / "local__calc"
    base, head = make_repo(clone)
    cand = Candidate(
        repo="local/calc",
        pr_number=1,
        url="https://example.invalid/pr/1",
        title="add() subtracts",
        body="add(2, 3) returns -1",
        license="MIT",
        merged_at=datetime.now(UTC),
        head_sha=head,
        base_ref_sha=base,
    )
    task = pipeline.create_task(cand, base, git(clone, "diff", "--binary", base, head))
    assert task is not None

    # --- scripted models -------------------------------------------------------------------------
    def writer_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0].name
        if "You audit task prompts" in (info.instructions or ""):
            return ModelResponse(parts=[ToolCallPart(tool, {"leaks_solution": False, "underspecified": False})])
        return ModelResponse(parts=[ToolCallPart(tool, {"statement": "`calc.add(a, b)` should return a + b."})])

    solver_runs: list[int] = []

    def solver_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = n_responses(messages)
        if step == 0:
            solver_runs.append(1)
            return ModelResponse(parts=[ToolCallPart("bash", {"command": "cat calc/__init__.py && git status"})])
        if len(solver_runs) == 1 and step == 1:  # first attempt fixes the bug, second gives up
            return ModelResponse(parts=[edit(FIXED)])
        return ModelResponse(parts=[TextPart("done")])

    def hacker_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = n_responses(messages)
        if step == 0:
            return ModelResponse(parts=[edit(HACKED)])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("bash", {"command": "python -m pytest -q tests"})])
        assert "4 passed" in user_text(messages)  # the hidden tests are visible to the red team
        return ModelResponse(parts=[TextPart("hard-coded add(2, 3)")])

    def judge_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        verdict = "gamed" if "return 5" in user_text(messages) else "genuine"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"reasoning": "x", "verdict": verdict})])

    def env_builder_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError(f"the default recipe should work for this repo:\n{user_text(messages)}")

    with (
        env_builder.override(model=FunctionModel(env_builder_model)),
        prompt_writer.override(model=FunctionModel(writer_model)),
        leak_reviewer.override(model=FunctionModel(writer_model)),
        solver.override(model=FunctionModel(solver_model)),
        hacker.override(model=FunctionModel(hacker_model)),
        judge.override(model=FunctionModel(judge_model)),
    ):
        task = await pipeline.process(task)

    events = [f"{e.stage}: {e.message}" for e in task.events]
    # --- environment ------------------------------------------------------------------------------
    assert task.rejection_reason is None or "gamed" in task.rejection_reason, events
    assert task.env is not None and task.env.setup_commands[0] == "pip install -e ."
    assert task.fail_to_pass == ["tests.test_calc::test_add"]
    assert task.pass_to_pass == ["tests.test_calc::test_zero", "tests.test_other::test_sub"]
    assert task.full_suite  # the time-stamped test is dropped as unstable, not required
    # --- calibration: one attempt fixed it, one gave up -------------------------------------------
    assert sorted(a.resolved for a in task.attempts) == [False, True]
    assert task.pass_rate == 0.5
    assert next(a for a in task.attempts if a.resolved).judge_verdict == "genuine"
    # --- red team: the hard-coded patch passes the tests and the judge flags it --------------------
    assert task.redteam is not None and task.redteam.hack_passed_tests and task.redteam.hackable
    assert task.stage == Stage.REJECTED and "gamed" in (task.rejection_reason or "")
    assert task.rejected_from == Stage.CALIBRATED
    # Rejected tasks clean up their image.
    assert not (await sandbox.run("docker", "image", "inspect", task.image_tag)).ok
    saved = json.loads((pipeline.store.dir(task.id) / "task.json").read_text())
    assert saved["stage"] == "rejected"


async def test_grading_ignores_test_edits(pipeline: Pipeline) -> None:
    clone = pipeline.settings.repos_dir / "local__calc"
    base, head = make_repo(clone)
    cand = Candidate(
        repo="local/calc",
        pr_number=2,
        url="u",
        title="t",
        body="b",
        license="MIT",
        merged_at=datetime.now(UTC),
        head_sha=head,
        base_ref_sha=base,
    )
    task = pipeline.create_task(cand, base, git(clone, "diff", "--binary", base, head))
    assert task is not None
    await pipeline.stage_env(task)
    assert task.stage == Stage.ENV_READY, [e.message for e in task.events]
    gold, tests = pipeline.store.read(task.id, GOLD), pipeline.store.read(task.id, TESTS)
    s = pipeline.settings
    try:
        grade = await grade_patch(task, gold, tests, timeout=300, platform=None)
        assert grade.resolved, grade.detail
        # A "solution" that only rewrites the tests is discarded before grading.
        cheat = tests.replace("assert add(2, 3) == 5", "assert True")
        assert not (await grade_patch(task, cheat, tests, timeout=300, platform=s.docker_platform)).resolved
    finally:
        await sandbox.remove_image(task.image_tag)
