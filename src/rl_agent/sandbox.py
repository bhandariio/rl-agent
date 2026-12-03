"""Docker images and containers for task environments.

The image holds the repo at the base commit as a fresh git repository (no upstream history), with the
project installed. Agents work in throwaway containers with networking disabled; grading always happens
in a fresh container so nothing an agent did outside /testbed can affect the result.
"""

from __future__ import annotations

import asyncio
import shlex
import uuid
from dataclasses import dataclass
from pathlib import Path

from .models import EnvSpec

WORKDIR = "/testbed"


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


async def run(*args: str, stdin: bytes | None = None, timeout: float | None = None) -> ExecResult:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return ExecResult(-1, "", timed_out=True)
    return ExecResult(proc.returncode or 0, out.decode(errors="replace"))


def dockerfile(spec: EnvSpec, *, version: str = "0.0.0") -> str:
    """`version` feeds setuptools-scm/hatch-vcs, which cannot see tags in the history-free snapshot. It must be the
    project's real version: with a fake low one, pip replaces the editable install whenever another dependency
    requires a newer release (e.g. pytest requiring pluggy>=1.6), and the tests then run against PyPI's code."""
    apt = " ".join(["git", "build-essential", "ca-certificates", *spec.apt_packages])
    setup = "\n".join(f"RUN {cmd}" for cmd in spec.setup_commands)
    return f"""\
FROM python:{spec.python_version}-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \\
    SETUPTOOLS_SCM_PRETEND_VERSION={version} DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends {apt} && rm -rf /var/lib/apt/lists/*
RUN git config --global user.email task@localhost && git config --global user.name task \\
    && git config --global init.defaultBranch main
WORKDIR {WORKDIR}
COPY repo/ {WORKDIR}/
RUN git init -q && printf '__pycache__/\\n*.pyc\\n.pytest_cache/\\n*.egg-info/\\n' >> .git/info/exclude \\
    && git add -A && git commit -qm base
{setup}
RUN git add -A && git commit -qm environment --allow-empty
"""


async def build_image(
    tag: str, context: Path, spec: EnvSpec, *, version: str, timeout: float, platform: str | None
) -> ExecResult:
    """`context` must contain repo/ (the base snapshot). The Dockerfile is written next to it."""
    (context / "Dockerfile").write_text(dockerfile(spec, version=version))
    args = ["docker", "build", "--progress=plain", "-t", tag]
    if platform:
        args += ["--platform", platform]
    return await run(*args, str(context), timeout=timeout)


async def remove_image(tag: str) -> None:
    await run("docker", "image", "rm", "-f", tag)


class Container:
    def __init__(self, image: str, *, network: bool = False, platform: str | None = None) -> None:
        self.image = image
        self.name = f"rla-{uuid.uuid4().hex[:12]}"
        self.network = network
        self.platform = platform

    async def __aenter__(self) -> Container:
        args = ["docker", "run", "-d", "--rm", "--name", self.name, "-w", WORKDIR]
        if not self.network:
            args += ["--network", "none"]
        if self.platform:
            args += ["--platform", self.platform]
        res = await run(*args, self.image, "sleep", "infinity", timeout=120)
        if not res.ok:
            raise RuntimeError(f"failed to start container from {self.image}: {res.output}")
        return self

    async def __aexit__(self, *exc: object) -> None:
        await run("docker", "rm", "-f", self.name, timeout=60)

    async def exec(self, command: str, *, timeout: int = 300, stdin: bytes | None = None) -> ExecResult:
        # `timeout` inside the container kills the process tree; the outer timeout is a backstop.
        args = ["docker", "exec"]
        if stdin is not None:
            args.append("-i")
        args += [self.name, "timeout", "-k", "5", str(timeout), "bash", "-c", command]
        res = await run(*args, stdin=stdin, timeout=timeout + 30)
        if res.exit_code == 124:
            res.timed_out = True
        return res

    async def write_file(self, path: str, content: str | bytes) -> ExecResult:
        data = content.encode() if isinstance(content, str) else content
        q = shlex.quote(path)
        return await self.exec(f'mkdir -p "$(dirname {q})" && cat > {q}', stdin=data, timeout=60)

    async def read_file(self, path: str) -> ExecResult:
        return await self.exec(f"cat {shlex.quote(path)}", timeout=60)

    async def apply_patch(self, patch: str) -> ExecResult:
        if not patch.strip():
            return ExecResult(0, "")
        name = f"/tmp/{uuid.uuid4().hex}.patch"
        await self.write_file(name, patch)
        return await self.exec(f"git apply --whitespace=nowarn {name}", timeout=60)

    async def diff(self) -> str:
        """Everything changed in /testbed since the environment commit, including new files."""
        # stderr is discarded so warnings cannot end up inside the patch text.
        res = await self.exec(
            "git add -A >/dev/null 2>&1 && git diff --cached --binary --no-color HEAD 2>/dev/null", timeout=120
        )
        if not res.ok:
            raise RuntimeError(f"git diff failed: {res.output}")
        return res.output
