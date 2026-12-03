"""Unified-diff helpers: classify files as test vs source and split or filter patches."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

_TEST_DIRS = {"test", "tests"}
_DIFF_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")
# Files a solver could edit to change how tests are collected or reported.
_TEST_INFRA = {"conftest.py", "pytest.ini", "tox.ini", "noxfile.py"}


def is_test_path(path: str) -> bool:
    """True for anything that belongs to the test suite (test modules, fixtures, test data)."""
    p = PurePosixPath(path)
    if any(part in _TEST_DIRS for part in p.parts[:-1]):
        return True
    return is_test_module(path) or p.name in _TEST_INFRA


def is_test_module(path: str) -> bool:
    """True for a Python file pytest would collect by default."""
    name = PurePosixPath(path).name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


@dataclass(frozen=True)
class FilePatch:
    path: str
    text: str


def split_files(diff: str) -> list[FilePatch]:
    files: list[FilePatch] = []
    path: str | None = None
    buf: list[str] = []
    for line in diff.splitlines(keepends=True):
        m = _DIFF_HEADER.match(line.rstrip("\n"))
        if m:
            if path is not None:
                files.append(FilePatch(path, "".join(buf)))
            path, buf = m.group(2), [line]
        elif path is not None:
            buf.append(line)
    if path is not None:
        files.append(FilePatch(path, "".join(buf)))
    return files


def join(files: list[FilePatch]) -> str:
    return "".join(f.text for f in files)


def split_test_and_source(diff: str) -> tuple[str, str]:
    """Return (source_patch, test_patch)."""
    files = split_files(diff)
    return join([f for f in files if not is_test_path(f.path)]), join([f for f in files if is_test_path(f.path)])


def strip_test_changes(diff: str) -> str:
    """Drop edits to test files so a solver cannot pass by rewriting the tests."""
    return join([f for f in split_files(diff) if not is_test_path(f.path)])


def added_lines(diff: str) -> list[str]:
    return [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]


def changed_line_count(diff: str) -> int:
    return sum(
        1
        for l in diff.splitlines()
        if (l.startswith("+") and not l.startswith("+++")) or (l.startswith("-") and not l.startswith("---"))
    )
