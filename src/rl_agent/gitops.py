"""Local git operations on cached clones of mined repositories."""

from __future__ import annotations

import asyncio
import re
import shlex
import shutil
from pathlib import Path


class GitError(RuntimeError):
    pass


async def git(*args: str, cwd: Path | None = None) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git", *args, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {err.decode(errors='replace').strip()}")
    return out.decode(errors="replace")


async def ensure_clone(repo: str, repos_dir: Path) -> Path:
    path = repos_dir / repo.replace("/", "__")
    if not (path / ".git").exists():
        repos_dir.mkdir(parents=True, exist_ok=True)
        await git("clone", "--quiet", "--filter=blob:none", f"https://github.com/{repo}.git", str(path))
    return path


async def pr_diff(clone: Path, pr_number: int, base_ref_sha: str, head_sha: str) -> tuple[str, str]:
    """Return (base_commit, full_diff) where base_commit is the merge base of the PR."""
    await git("fetch", "--quiet", "origin", f"pull/{pr_number}/head", base_ref_sha, cwd=clone)
    base = (await git("merge-base", base_ref_sha, head_sha, cwd=clone)).strip()
    diff = await git("diff", "--binary", "--no-color", "--no-ext-diff", base, head_sha, cwd=clone)
    return base, diff


async def export_snapshot(clone: Path, commit: str, dest: Path) -> None:
    """Write the tree at `commit` to `dest` with no git history, so solvers cannot read the future fix."""
    dest = dest.resolve()
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    proc = await asyncio.create_subprocess_shell(
        f"git archive --format=tar {shlex.quote(commit)} | tar -x -C {shlex.quote(str(dest))}",
        cwd=clone,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise GitError(f"git archive failed: {err.decode(errors='replace')}")


async def version_at(clone: Path, commit: str) -> str:
    """The project version at `commit`, from the nearest tag (e.g. "v1.7.0" -> "1.7.0"); "0.0.0" if untagged."""
    try:
        tag = (await git("describe", "--tags", "--abbrev=0", commit, cwd=clone)).strip()
    except GitError:
        return "0.0.0"
    m = re.search(r"\d+(?:\.\d+)*", tag)
    return m.group(0) if m else "0.0.0"
