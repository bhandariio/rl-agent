"""Mine merged pull requests that change both source code and tests."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import AsyncIterator
from collections.abc import Set as AbstractSet
from datetime import datetime

import httpx

from .config import PERMISSIVE_LICENSES, Settings
from .models import Candidate, IssueRef, make_task_id
from .patches import is_test_module, is_test_path

log = logging.getLogger(__name__)

# Housekeeping PRs (version drops, bumps, reverts, cleanups) rarely make good tasks: the "fix" is mechanical.
_MAINTENANCE = re.compile(
    r"\b(drop(ped)?\s+(support\s+for\s+)?python|bump|revert|cleanups?|clean\s+up|typos?|"
    r"release|changelog|pre-commit|ci|lint|deprecat\w*|switch\s+to\s+uv|python\s+3\.\d+\s+cleanups?)\b",
    re.IGNORECASE,
)


def is_maintenance(title: str) -> bool:
    return bool(_MAINTENANCE.search(title))


_CLOSING_REF = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+#(\d+)", re.IGNORECASE)


def _token(settings: Settings) -> str | None:
    if settings.github_token:
        return settings.github_token
    if tok := os.environ.get("GITHUB_TOKEN"):
        return tok
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


class GitHub:
    def __init__(self, settings: Settings) -> None:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if tok := _token(settings):
            headers["Authorization"] = f"Bearer {tok}"
        else:
            log.warning("No GitHub token found; unauthenticated rate limits are very low.")
        self.client = httpx.AsyncClient(base_url="https://api.github.com", headers=headers, timeout=30)

    async def __aenter__(self) -> GitHub:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.client.aclose()

    async def get(self, path: str, **params: object) -> dict | list:
        r = await self.client.get(path, params=params)
        r.raise_for_status()
        return r.json()

    async def license(self, repo: str) -> str | None:
        info = await self.get(f"/repos/{repo}")
        assert isinstance(info, dict)
        lic = info.get("license") or {}
        return lic.get("spdx_id")

    async def search_repos(self, query: str, limit: int) -> list[str]:
        out: list[str] = []
        page = 1
        while len(out) < limit:
            res = await self.get("/search/repositories", q=query, sort="stars", per_page=50, page=page)
            assert isinstance(res, dict)
            items = res.get("items", [])
            if not items:
                break
            for it in items:
                spdx = (it.get("license") or {}).get("spdx_id")
                if spdx in PERMISSIVE_LICENSES and not it.get("archived") and not it.get("fork"):
                    out.append(it["full_name"])
            page += 1
        return out[:limit]

    async def merged_prs(self, repo: str, max_pages: int) -> AsyncIterator[dict]:
        for page in range(1, max_pages + 1):
            prs = await self.get(
                f"/repos/{repo}/pulls", state="closed", sort="updated", direction="desc", per_page=100, page=page
            )
            assert isinstance(prs, list)
            if not prs:
                return
            for pr in prs:
                if pr.get("merged_at") and (pr.get("user") or {}).get("type") != "Bot":
                    yield pr

    async def pr_files(self, repo: str, number: int) -> list[dict]:
        files = await self.get(f"/repos/{repo}/pulls/{number}/files", per_page=100)
        assert isinstance(files, list)
        return files

    async def issue(self, repo: str, number: int) -> IssueRef | None:
        try:
            it = await self.get(f"/repos/{repo}/issues/{number}")
        except httpx.HTTPStatusError:
            return None
        assert isinstance(it, dict)
        if "pull_request" in it:
            return None
        return IssueRef(number=number, title=it["title"], body=it.get("body") or "")


async def mine_repo(
    gh: GitHub, repo: str, settings: Settings, *, limit: int, skip: AbstractSet[str] = frozenset(), max_pages: int = 5
) -> list[Candidate]:
    spdx = await gh.license(repo)
    if spdx not in PERMISSIVE_LICENSES:
        log.warning("Skipping %s: license %s is not in the permissive allowlist", repo, spdx)
        return []

    out: list[Candidate] = []
    async for pr in gh.merged_prs(repo, max_pages):
        if len(out) >= limit:
            break
        if make_task_id(repo, pr["number"]) in skip or is_maintenance(pr["title"]):
            continue
        files = await gh.pr_files(repo, pr["number"])
        if len(files) >= 100:  # truncated listing; too big anyway
            continue
        src = [f for f in files if not is_test_path(f["filename"])]
        src_py = [f for f in src if f["filename"].endswith(".py")]
        tests = [f["filename"] for f in files if is_test_module(f["filename"]) and f["status"] != "removed"]
        if not src_py or not tests:
            continue
        src_lines = sum(f["additions"] + f["deletions"] for f in src_py)
        if not (settings.min_src_lines <= src_lines <= settings.max_src_lines) or len(src_py) > settings.max_src_files:
            continue

        body = pr.get("body") or ""
        issues = [i for n in dict.fromkeys(_CLOSING_REF.findall(body)) if (i := await gh.issue(repo, int(n)))]
        if not issues and len(body.strip()) < 80:
            continue  # not enough material to write a problem statement from

        out.append(
            Candidate(
                repo=repo,
                pr_number=pr["number"],
                url=pr["html_url"],
                title=pr["title"],
                body=body,
                license=spdx,
                merged_at=datetime.fromisoformat(pr["merged_at"]),
                head_sha=pr["head"]["sha"],
                base_ref_sha=pr["base"]["sha"],
                issues=issues,
                src_files=[f["filename"] for f in src],
                test_files=tests,
            )
        )
        log.info("candidate %s#%s: %s", repo, pr["number"], pr["title"])
    return out
