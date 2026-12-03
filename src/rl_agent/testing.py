"""Run tests inside a container, parse JUnit results, and grade candidate patches."""

from __future__ import annotations

import shlex
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from . import patches
from .models import CaseStatus, EnvSpec, Task
from .sandbox import Container, ExecResult

JUNIT_PATH = "/tmp/rla-junit.xml"


def parse_junit(xml_text: str) -> dict[str, CaseStatus]:
    results: dict[str, CaseStatus] = {}
    root = ET.fromstring(xml_text)
    for case in root.iter("testcase"):
        test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None:
            status = CaseStatus.FAILED
        elif case.find("error") is not None:
            status = CaseStatus.ERROR
        elif case.find("skipped") is not None:
            status = CaseStatus.SKIPPED
        else:
            status = CaseStatus.PASSED
        # A test can appear twice (e.g. passed call + errored teardown); the worst outcome wins.
        if results.get(test_id) in (None, CaseStatus.PASSED):
            results[test_id] = status
    return results


@dataclass
class SuiteRun:
    results: dict[str, CaseStatus]
    exec: ExecResult

    @property
    def passed(self) -> set[str]:
        return {t for t, s in self.results.items() if s == CaseStatus.PASSED}


async def run_tests(c: Container, env: EnvSpec, test_files: list[str], *, timeout: int) -> SuiteRun:
    """Run the given test files, or the whole suite when `test_files` is empty."""
    files = " ".join(shlex.quote(f) for f in test_files)
    cmd = f"rm -f {JUNIT_PATH}; {env.test_command} -rA -p no:cacheprovider --junitxml={JUNIT_PATH} {files}"
    res = await c.exec(cmd, timeout=timeout)
    xml = await c.read_file(JUNIT_PATH)
    if not xml.ok or not xml.output.strip():
        return SuiteRun({}, res)
    try:
        return SuiteRun(parse_junit(xml.output), res)
    except ET.ParseError:
        return SuiteRun({}, res)


@dataclass
class Grade:
    resolved: bool
    detail: str


async def grade_patch(
    task: Task, candidate_patch: str, test_patch: str, *, timeout: int, platform: str | None
) -> Grade:
    """Apply a candidate's source changes plus the hidden tests in a fresh container and check
    that every FAIL_TO_PASS and PASS_TO_PASS test passes. Test edits by the candidate are discarded,
    and a test that is skipped or missing from the report counts as not passing."""
    assert task.env is not None
    src_patch = patches.strip_test_changes(candidate_patch)
    if not src_patch.strip():
        return Grade(False, "empty patch")
    async with Container(task.image_tag, platform=platform) as c:
        res = await c.apply_patch(src_patch)
        if not res.ok:
            return Grade(False, f"candidate patch does not apply: {res.output[-2000:]}")
        res = await c.apply_patch(test_patch)
        if not res.ok:
            return Grade(False, f"hidden test patch does not apply on top of candidate: {res.output[-2000:]}")
        run = await run_tests(c, task.env, [] if task.full_suite else task.test_files, timeout=timeout)
    required = set(task.fail_to_pass) | set(task.pass_to_pass)
    missing = sorted(required - run.passed)
    if missing:
        return Grade(False, f"{len(missing)} required tests not passing, e.g. {missing[:5]}")
    return Grade(True, f"all {len(required)} required tests pass")
