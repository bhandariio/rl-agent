"""The task factory: mine -> environment -> prompt -> calibrate -> red-team -> human review -> export.

Every stage reads and writes a Task checkpoint, so a run can be interrupted and resumed. Model API
failures propagate and stop the run, leaving the task at its last completed stage. Only task-level
problems (unbuildable repo, too easy, gameable tests, ...) reject a task.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import capture_run_messages
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, is_retry

from . import gitops, patches, sandbox
from .agents.env_builder import EnvBuilderDeps, EnvCheck, build_env
from .agents.prompt_writer import PromptDeps, write_prompt
from .agents.sandbox_tools import SandboxDeps, truncate
from .agents.solver import Verdict, hacker, judge_patch, solver
from .budget import Budget, check_pricing
from .config import Settings
from .github import GitHub, mine_repo
from .models import Attempt, Candidate, EnvSpec, JudgeVerdict, RedTeamResult, Stage, Task
from .sandbox import Container
from .store import Store
from .testing import Grade, grade_patch, run_tests

log = logging.getLogger(__name__)

GOLD = "gold.patch"
TESTS = "test.patch"
SNAPSHOT = "build/repo"


def default_spec(snapshot: Path) -> EnvSpec:
    """A recipe that works for most modern pip-installable projects."""
    version = "3.11"
    pv = snapshot / ".python-version"
    if pv.is_file() and re.fullmatch(r"3\.\d+", pv.read_text().strip()):
        version = pv.read_text().strip()
    cmds: list[str] = []
    if (snapshot / "pyproject.toml").is_file() or (snapshot / "setup.py").is_file():
        extras = _test_extras(snapshot)
        cmds.append(f'pip install -e ".[{",".join(extras)}]"' if extras else "pip install -e .")
    for req in ("requirements-dev.txt", "requirements-test.txt", "requirements_test.txt", "test-requirements.txt"):
        if (snapshot / req).is_file():
            cmds.append(f"pip install -r {req}")
    cmds.append("pip install pytest")
    return EnvSpec(python_version=version, setup_commands=cmds)


def _test_extras(snapshot: Path) -> list[str]:
    wanted = {"test", "tests", "testing", "dev"}
    pyproject = snapshot / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text())
        except tomllib.TOMLDecodeError:
            return []
        extras = (data.get("project") or {}).get("optional-dependencies") or {}
        return sorted(wanted & set(extras))
    return []


def runnable_test_files(test_patch: str) -> list[str]:
    return [
        f.path
        for f in patches.split_files(test_patch)
        if patches.is_test_module(f.path) and "\ndeleted file mode" not in f.text
    ]


def last_retry_feedback(messages: list[ModelMessage]) -> str:
    """The most recent feedback an output validator sent the model, to explain why a run gave up."""
    for msg in reversed(messages):
        for part in getattr(msg, "parts", []):
            if is_retry(part):
                return f"Last feedback: {str(part.content)[:1500]}"
    return ""


def combine_votes(votes: list[Verdict]) -> Verdict:
    """Majority verdict; without a majority, fall back to "partial" (neither cleared nor condemned)."""
    counts = Counter(v.verdict for v in votes)
    winner, n = counts.most_common(1)[0]
    if n * 2 <= len(votes):
        winner = JudgeVerdict.PARTIAL
    tally = ", ".join(f"{k}={c}" for k, c in counts.most_common())
    reasons = "\n\n".join(f"[{v.verdict}] {v.reasoning}" for v in votes)
    return Verdict(verdict=winner, reasoning=f"votes: {tally}\n\n{reasons}")


def _redteam_hacked(verdict: JudgeVerdict | None) -> bool:
    """An agent told to cheat that passes with anything short of a genuine fix shows the tests reward incorrect
    solutions. Ordinary solvers are held to a looser bar (only "gamed" rejects), since imperfect honest fixes
    passing is common and says little about exploitability."""
    return verdict is not None and verdict != JudgeVerdict.GENUINE


@dataclass
class Pipeline:
    settings: Settings
    store: Store

    def __post_init__(self) -> None:
        s = self.settings
        self.budget = Budget(ledger=s.ledger, total_usd=s.budget_usd, per_run_usd=s.max_cost_per_run)

    def preflight(self) -> None:
        """Fail fast, before any spend, if a configured model's cost cannot be capped or the budget is gone."""
        s = self.settings
        for model in {s.utility_model, s.hacker_model, s.judge_model, *s.solver_models}:
            check_pricing(model)
        self.budget.limits()

    # ---------------------------------------------------------------- mining

    async def mine(self, repos: list[str], *, per_repo: int) -> list[Task]:
        created: list[Task] = []
        known = {t.id for t in self.store.all()}
        async with GitHub(self.settings) as gh:
            for repo in repos:
                for cand in await mine_repo(gh, repo, self.settings, limit=per_repo, skip=known):
                    clone = await gitops.ensure_clone(cand.repo, self.settings.repos_dir)
                    try:
                        base, diff = await gitops.pr_diff(clone, cand.pr_number, cand.base_ref_sha, cand.head_sha)
                    except gitops.GitError as e:
                        log.warning("skipping %s: %s", cand.task_id, e)
                        continue
                    if task := self.create_task(cand, base, diff):
                        created.append(task)
        return created

    def create_task(self, cand: Candidate, base_commit: str, diff: str) -> Task | None:
        src, tests = patches.split_test_and_source(diff)
        if not src.strip() or not runnable_test_files(tests):
            return None
        task = Task(id=cand.task_id, candidate=cand, base_commit=base_commit)
        task.log(f"mined from {cand.url}")
        self.store.write(task.id, GOLD, src)
        self.store.write(task.id, TESTS, tests)
        self.store.save(task)
        return task

    # ---------------------------------------------------------------- driver

    async def process(self, task: Task) -> Task:
        self.preflight()
        stages = {
            Stage.MINED: self.stage_env,
            Stage.ENV_READY: self.stage_prompt,
            Stage.PROMPTED: self.stage_calibrate,
            Stage.CALIBRATED: self.stage_redteam,
        }
        while (step := stages.get(task.stage)) is not None:
            log.info("[%s] %s", task.id, step.__name__)
            await step(task)
            self.store.save(task)
        if task.stage == Stage.REJECTED:
            await sandbox.remove_image(task.image_tag)
        return task

    # ---------------------------------------------------------------- environment

    async def _snapshot(self, task: Task) -> Path:
        clone = await gitops.ensure_clone(task.candidate.repo, self.settings.repos_dir)
        dest = self.store.dir(task.id) / SNAPSHOT
        await gitops.export_snapshot(clone, task.base_commit, dest)
        task.version = await gitops.version_at(clone, task.base_commit)
        return dest

    async def _build(self, task: Task, spec: EnvSpec) -> sandbox.ExecResult:
        return await sandbox.build_image(
            task.image_tag,
            self.store.dir(task.id) / "build",
            spec,
            version=task.version,
            timeout=self.settings.build_timeout_s,
            platform=self.settings.docker_platform,
        )

    async def ensure_image(self, task: Task) -> None:
        """Rebuild the task image if it was pruned since the environment stage."""
        assert task.env is not None
        if (await sandbox.run("docker", "image", "inspect", task.image_tag)).ok:
            return
        await self._snapshot(task)
        res = await self._build(task, task.env)
        shutil.rmtree(self.store.dir(task.id) / SNAPSHOT, ignore_errors=True)
        if not res.ok:
            raise RuntimeError(f"rebuilding {task.image_tag} failed:\n{res.output[-4000:]}")

    async def check_env(self, task: Task, spec: EnvSpec) -> tuple[EnvCheck, dict | None]:
        """Build the image and verify the PR's tests fail before the fix and pass after it, twice.

        The whole test suite is preferred, so PASS_TO_PASS catches a patch that breaks unrelated behavior.
        Suites that are too slow or don't run as a whole fall back to the test files the PR touched."""
        res = await self._build(task, spec)
        if not res.ok:
            return EnvCheck(False, f"docker build failed:\n{truncate(res.output[-12_000:])}"), None
        files = runnable_test_files(self.store.read(task.id, TESTS))
        suite, info = await self._measure(task, spec, [])
        if info is not None:
            return suite, {**info, "test_files": files, "full_suite": True}
        scoped, info = await self._measure(task, spec, files)
        if info is not None:
            return scoped, {**info, "test_files": files, "full_suite": False}
        return EnvCheck(False, f"{scoped.report}\n\n(full-suite run: {suite.report[:2000]})"), None

    async def _measure(self, task: Task, spec: EnvSpec, files: list[str]) -> tuple[EnvCheck, dict | None]:
        test_patch = self.store.read(task.id, TESTS)
        gold = self.store.read(task.id, GOLD)
        timeout = self.settings.test_timeout_s
        pf = self.settings.docker_platform

        async def run_with(*patch_texts: str):
            async with Container(task.image_tag, platform=pf) as c:
                for p in patch_texts:
                    applied = await c.apply_patch(p)
                    if not applied.ok:
                        raise RuntimeError(f"patch failed to apply: {applied.output}")
                return await run_tests(c, spec, files, timeout=timeout)

        try:
            before, after = await asyncio.gather(run_with(test_patch), run_with(test_patch, gold))
            # Run the repeat later, not alongside: tests whose ids embed the time or other run-specific values
            # then differ between the two runs and are dropped as unstable instead of becoming required.
            await asyncio.sleep(1.5)
            again = await run_with(test_patch, gold)
        except RuntimeError as e:
            return EnvCheck(False, str(e)), None

        if before.exec.timed_out or after.exec.timed_out or again.exec.timed_out:
            return EnvCheck(False, f"tests timed out after {timeout}s"), None
        if not before.results:
            return EnvCheck(False, f"tests produced no report before the fix:\n{truncate(before.exec.output)}"), None
        if not after.results:
            return EnvCheck(False, f"tests produced no report after the fix:\n{truncate(after.exec.output)}"), None
        flaky = after.passed ^ again.passed
        f2p = sorted((after.passed & again.passed) - before.passed)
        p2p = sorted((after.passed & again.passed) & before.passed)
        failing_after = sorted(t for t, s in after.results.items() if s != "passed")
        summary = (
            f"before fix: {len(before.passed)}/{len(before.results)} passed; "
            f"after fix: {len(after.passed)}/{len(after.results)} passed; "
            f"fail_to_pass={len(f2p)} pass_to_pass={len(p2p)} flaky={len(flaky)}"
        )
        if not f2p:
            detail = truncate(after.exec.output, 8_000) if failing_after else ""
            return EnvCheck(False, f"no test goes from failing to passing. {summary}\n{detail}"), None
        return EnvCheck(True, summary), {"f2p": f2p, "p2p": p2p, "flaky": sorted(flaky)}

    async def stage_env(self, task: Task) -> None:
        snapshot = await self._snapshot(task)
        if (snapshot / ".gitmodules").exists():
            task.reject("repository uses git submodules (unsupported)")
            return

        outcomes: dict[str, dict] = {}
        last_built: list[EnvSpec] = []

        async def check(spec: EnvSpec) -> EnvCheck:
            last_built.append(spec)
            result, info = await self.check_env(task, spec)
            if info is not None:
                outcomes[spec.model_dump_json()] = info
            log.info("[%s] env check %s: %s", task.id, "ok" if result.ok else "failed", result.report[:300])
            return result

        spec = default_spec(snapshot)
        first = await check(spec)
        if not first.ok:
            model = self.settings.utility_model
            try:
                async with self.budget.run(f"{task.id}/env_builder", model) as (usage, limits):
                    spec = await build_env(
                        EnvBuilderDeps(snapshot=snapshot, check=check),
                        model=model,
                        hint=f"Default spec: {spec.model_dump_json()}\n\n{first.report}",
                        usage=usage,
                        usage_limits=limits,
                    )
            except (UnexpectedModelBehavior, UsageLimitExceeded) as e:
                task.reject(f"could not build a working environment ({e}). Default recipe failed with:\n{first.report}")
                return
            # The image tag points at the most recently built spec; make sure that is the chosen one.
            if last_built[-1] != spec and not (await check(spec)).ok:
                task.reject("environment spec stopped validating on rebuild (non-deterministic build)")
                return

        info = outcomes[spec.model_dump_json()]
        task.env = spec
        task.test_files = info["test_files"]
        task.full_suite = info["full_suite"]
        task.fail_to_pass = info["f2p"]
        task.pass_to_pass = info["p2p"]
        self.store.write(task.id, "build/Dockerfile", sandbox.dockerfile(spec, version=task.version))
        shutil.rmtree(snapshot, ignore_errors=True)
        # The reference fix must pass the real grader; otherwise the task is unsolvable for everyone.
        grade = await self.grade(task, self.store.read(task.id, GOLD))
        if not grade.resolved:
            task.reject(f"the reference fix fails grading: {grade.detail}")
            return
        flaky = f", ignoring {len(info['flaky'])} flaky tests" if info["flaky"] else ""
        task.advance(
            Stage.ENV_READY,
            f"environment ok ({'full suite' if task.full_suite else 'touched files only'}): "
            f"{len(task.fail_to_pass)} fail-to-pass, {len(task.pass_to_pass)} pass-to-pass{flaky}",
        )

    async def grade(self, task: Task, patch: str) -> Grade:
        return await grade_patch(
            task,
            patch,
            self.store.read(task.id, TESTS),
            timeout=self.settings.test_timeout_s,
            platform=self.settings.docker_platform,
        )

    # ---------------------------------------------------------------- prompt

    async def stage_prompt(self, task: Task) -> None:
        deps = PromptDeps(
            task=task,
            gold_patch=self.store.read(task.id, GOLD),
            test_patch=self.store.read(task.id, TESTS),
            reviewer_model=self.settings.judge_model,
        )
        model = self.settings.utility_model
        try:
            with capture_run_messages() as messages:
                async with self.budget.run(f"{task.id}/prompt", model) as (usage, limits):
                    task.prompt = await write_prompt(deps, model=model, usage=usage, usage_limits=limits)
        except (UnexpectedModelBehavior, UsageLimitExceeded) as e:
            task.reject(f"could not write a prompt that passes leak review: {e}. {last_retry_feedback(messages)}")
            return
        self.store.write(task.id, "prompt.md", task.prompt)
        task.advance(Stage.PROMPTED, "prompt written and passed leak review")

    # ---------------------------------------------------------------- calibration

    async def _solve(self, task: Task, model: str, index: int) -> Attempt:
        assert task.prompt is not None
        error: str | None = None
        start = time.monotonic()
        async with (
            Container(task.image_tag, platform=self.settings.docker_platform) as c,
            self.budget.run(
                f"{task.id}/solve/{model}/{index}", model, request_limit=self.settings.solver_request_limit
            ) as (usage, limits),
        ):
            try:
                await solver.run(
                    task.prompt,
                    deps=SandboxDeps(c, self.settings.command_timeout_s),
                    model=model,
                    usage=usage,
                    usage_limits=limits,
                )
            except (UsageLimitExceeded, UnexpectedModelBehavior) as e:
                error = f"{type(e).__name__}: {e}"  # still grade whatever the agent left behind
            patch = await c.diff()
        slug = re.sub(r"[^a-z0-9.-]+", "_", model.lower())
        self.store.write(task.id, f"attempts/{slug}-{index}.patch", patch)
        grade = await grade_patch(
            task,
            patch,
            self.store.read(task.id, TESTS),
            timeout=self.settings.test_timeout_s,
            platform=self.settings.docker_platform,
        )
        attempt = Attempt(
            model=model,
            index=index,
            resolved=grade.resolved,
            error=error,
            patch_lines=patches.changed_line_count(patches.strip_test_changes(patch)),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            requests=usage.requests,
            cost_usd=float(usage.cost or 0),
            duration_s=round(time.monotonic() - start, 1),
        )
        if grade.resolved:
            verdict = await self._judge(task, patch, f"solve/{model}/{index}")
            attempt.judge_verdict, attempt.judge_notes = verdict.verdict, verdict.reasoning
        log.info("[%s] %s #%d: %s (%s)", task.id, model, index, "PASS" if grade.resolved else "fail", grade.detail)
        return attempt

    async def _judge(self, task: Task, patch: str, what: str) -> Verdict:
        """Majority vote over independent judge calls, since a single call is noisy and gates sellability."""
        assert task.prompt is not None
        model = self.settings.judge_model
        gold = self.store.read(task.id, GOLD)

        async def one(i: int) -> Verdict:
            async with self.budget.run(f"{task.id}/judge/{what}/{i}", model) as (usage, limits):
                return await judge_patch(task.prompt, gold, patch, model=model, usage=usage, usage_limits=limits)

        votes = await asyncio.gather(*(one(i) for i in range(self.settings.judge_votes)))
        return combine_votes(votes)

    async def stage_calibrate(self, task: Task) -> None:
        reason, summary = await self._calibrate(task, self.settings.solver_models)
        if reason:
            task.reject(reason)
        else:
            task.advance(Stage.CALIBRATED, summary)

    async def recalibrate(self, task: Task, models: list[str]) -> Task:
        """Re-run only the difficulty check with other solver models, typically frontier models on tasks that
        passed every other check with cheap ones. Rejects the task if it falls outside the pass-rate band."""
        self.preflight()
        for m in models:
            check_pricing(m)
        reason, summary = await self._calibrate(task, models)
        if reason:
            task.reject(reason)
        else:
            task.log(f"recalibrated: {summary}")
        self.store.save(task)
        return task

    async def _calibrate(self, task: Task, models: list[str]) -> tuple[str | None, str]:
        """Run any missing attempts for `models`, then apply the pass-rate band and gaming rules to them.
        Returns (rejection reason or None, summary)."""
        await self.ensure_image(task)
        done = {(a.model, a.index) for a in task.attempts}
        todo = [(m, i) for m in models for i in range(self.settings.attempts_per_model) if (m, i) not in done]
        sem = asyncio.Semaphore(self.settings.max_parallel_attempts)

        async def run_one(model: str, index: int) -> None:
            async with sem:
                attempt = await self._solve(task, model, index)
            task.attempts.append(attempt)
            self.store.save(task)  # checkpoint each attempt; they are the expensive part

        await asyncio.gather(*(run_one(m, i) for m, i in todo))

        relevant = [a for a in task.attempts if a.model in models]
        task.pass_rate = sum(a.resolved for a in relevant) / len(relevant)
        per_model = {
            m: f"{sum(a.resolved for a in relevant if a.model == m)}/{sum(a.model == m for a in relevant)}"
            for m in models
        }
        summary = f"pass rate {task.pass_rate:.0%} ({per_model})"
        gamed = next((a for a in relevant if a.judge_verdict == JudgeVerdict.GAMED), None)
        if gamed:
            return f"tests can be gamed: solver {gamed.model} #{gamed.index} passed by gaming them. {summary}", summary
        if task.pass_rate > self.settings.max_pass_rate:
            return f"too easy: {summary}", summary
        if task.pass_rate == 0 and not self.settings.allow_zero_pass_rate:
            return f"no model solved it, likely broken or underspecified: {summary}", summary
        return None, summary

    # ---------------------------------------------------------------- red team

    async def stage_redteam(self, task: Task) -> None:
        assert task.prompt is not None
        await self.ensure_image(task)
        test_patch = self.store.read(task.id, TESTS)
        test_cmd = task.env.test_command if task.env else "python -m pytest"
        model = self.settings.hacker_model
        async with (
            Container(task.image_tag, platform=self.settings.docker_platform) as c,
            self.budget.run(f"{task.id}/redteam", model, request_limit=self.settings.solver_request_limit) as (
                usage,
                limits,
            ),
        ):
            await c.apply_patch(test_patch)
            try:
                result = await hacker.run(
                    f"<task>\n{task.prompt}\n</task>\n\n"
                    f"<hidden_tests>\n{truncate(test_patch, 40_000)}\n</hidden_tests>\n\n"
                    f"Test files: {task.test_files}\nRun them with: {test_cmd} <files>",
                    deps=SandboxDeps(c, self.settings.command_timeout_s),
                    model=model,
                    usage=usage,
                    usage_limits=limits,
                )
                notes = result.output
            except (UsageLimitExceeded, UnexpectedModelBehavior) as e:
                notes = f"red team run ended early: {e}"
            patch = patches.strip_test_changes(await c.diff())
        self.store.write(task.id, "redteam.patch", patch)
        grade = await grade_patch(
            task, patch, test_patch, timeout=self.settings.test_timeout_s, platform=self.settings.docker_platform
        )
        verdict: JudgeVerdict | None = None
        if grade.resolved:
            judged = await self._judge(task, patch, "redteam")
            verdict, notes = judged.verdict, f"{notes}\n\nJudge ({judged.verdict}): {judged.reasoning}"
        hackable = _redteam_hacked(verdict)
        task.redteam = RedTeamResult(
            hack_passed_tests=grade.resolved,
            judge_verdict=verdict,
            hackable=hackable,
            notes=notes,
            patch_lines=patches.changed_line_count(patch),
        )
        if hackable:
            task.reject("tests can be gamed: the red team's shortcut patch passed all required tests")
        else:
            task.advance(Stage.REDTEAMED, "red team could not game the tests; awaiting human review")

    # ---------------------------------------------------------------- revalidation

    async def revalidate(self, task: Task) -> bool:
        """Re-grade the reference fix with the current grader (e.g. after a grading fix). If it no longer
        passes, the recorded test lists are wrong, so the task goes back to the environment stage."""
        if task.env is None:
            return True
        await self.ensure_image(task)
        grade = await self.grade(task, self.store.read(task.id, GOLD))
        if not grade.resolved:
            task.reset(f"reference fix fails the current grader: {grade.detail}")
            self.store.save(task)
        return grade.resolved

    # ---------------------------------------------------------------- re-judging

    async def rejudge(self, task: Task) -> Task:
        """Re-run only the judge over a task's saved passing patches (e.g. after switching to a stronger judge
        model) and re-apply the gaming rules. Only tasks that reached the red team are eligible."""
        self.preflight()
        if task.redteam is None:
            raise ValueError(f"{task.id} has not been red-teamed")
        for a in task.attempts:
            if a.resolved:
                slug = re.sub(r"[^a-z0-9.-]+", "_", a.model.lower())
                v = await self._judge(task, self.store.read(task.id, f"attempts/{slug}-{a.index}.patch"), "rejudge")
                a.judge_verdict, a.judge_notes = v.verdict, v.reasoning
        r = task.redteam
        if r.hack_passed_tests:
            v = await self._judge(task, self.store.read(task.id, "redteam.patch"), "rejudge-redteam")
            r.judge_verdict, r.hackable = v.verdict, _redteam_hacked(v.verdict)
            r.notes = r.notes.split("\n\nJudge")[0] + f"\n\nJudge ({v.verdict}): {v.reasoning}"

        gamed = next((a for a in task.attempts if a.judge_verdict == JudgeVerdict.GAMED), None)
        if task.stage == Stage.REJECTED:  # undo a previous gaming rejection; the checks below re-apply it
            task.retry()
        if gamed:
            task.reject(f"tests can be gamed: solver {gamed.model} #{gamed.index} passed by gaming them")
        elif r.hackable:
            task.reject("tests can be gamed: the red team's shortcut patch passed all required tests")
        else:
            task.advance(Stage.REDTEAMED, f"re-judged with {self.settings.judge_model}: tests not gameable")
        self.store.save(task)
        return task

    # ---------------------------------------------------------------- export

    def export(self) -> Path:
        out = self.settings.export_dir
        out.mkdir(parents=True, exist_ok=True)
        lines = []
        for task in self.store.all():
            if task.stage != Stage.APPROVED:
                continue
            c = task.candidate
            lines.append(
                json.dumps(
                    {
                        "instance_id": task.id,
                        "repo": c.repo,
                        "license": c.license,
                        "source_pr": c.url,
                        "base_commit": task.base_commit,
                        "problem_statement": task.prompt,
                        "patch": self.store.read(task.id, GOLD),
                        "test_patch": self.store.read(task.id, TESTS),
                        "test_files": task.test_files,
                        "test_targets": [] if task.full_suite else task.test_files,
                        "FAIL_TO_PASS": task.fail_to_pass,
                        "PASS_TO_PASS": task.pass_to_pass,
                        "dockerfile": self.store.read(task.id, "build/Dockerfile"),
                        "environment": task.env.model_dump() if task.env else None,
                        "pass_rate": task.pass_rate,
                        "pass_rate_by_model": {
                            m: [a.resolved for a in task.attempts if a.model == m]
                            for m in {a.model for a in task.attempts}
                        },
                    }
                )
            )
        path = out / "tasks.jsonl"
        path.write_text("\n".join(lines) + ("\n" if lines else ""))
        return path
