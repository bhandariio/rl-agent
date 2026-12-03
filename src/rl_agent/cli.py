"""Command-line entry point: `rl-agent --help`."""

from __future__ import annotations

import asyncio
import getpass
import logging
import os
from typing import Annotated

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from dotenv import load_dotenv  # noqa: E402

# Provider SDKs read their keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...) from the process environment.
load_dotenv()

import typer  # noqa: E402

from .config import get_settings  # noqa: E402
from .github import GitHub  # noqa: E402
from .models import TERMINAL_STAGES, Review, Stage  # noqa: E402
from .pipeline import GOLD, Pipeline  # noqa: E402
from .store import Store  # noqa: E402

app = typer.Typer(no_args_is_help=True, help="Mine, build, calibrate and review RL coding tasks.")


def _pipeline() -> Pipeline:
    s = get_settings()
    return Pipeline(settings=s, store=Store(s.tasks_dir))


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("-v", "--verbose")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    for noisy in ("httpx", "httpcore", "anthropic", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def discover(
    query: Annotated[str, typer.Argument(help='GitHub repo search, e.g. "language:python stars:200..5000"')],
    limit: int = 20,
) -> None:
    """Find permissively licensed repositories to mine."""

    async def go() -> list[str]:
        async with GitHub(get_settings()) as gh:
            return await gh.search_repos(query, limit)

    for repo in asyncio.run(go()):
        typer.echo(repo)


@app.command()
def mine(
    repos: Annotated[list[str], typer.Argument(help="owner/name, one or more")],
    per_repo: Annotated[int, typer.Option(help="Max candidates per repo")] = 10,
) -> None:
    """Find merged PRs that change source and tests, and save them as candidate tasks."""
    tasks = asyncio.run(_pipeline().mine(repos, per_repo=per_repo))
    typer.echo(f"{len(tasks)} new candidate tasks")
    for t in tasks:
        typer.echo(f"  {t.id}  {t.candidate.title}")


@app.command()
def run(
    task_ids: Annotated[list[str] | None, typer.Argument(help="Task ids; default: every unfinished task")] = None,
    limit: Annotated[int | None, typer.Option(help="Stop after this many tasks")] = None,
) -> None:
    """Advance tasks through environment, prompt, calibration and red-team stages."""
    p = _pipeline()
    tasks = (
        [p.store.load(i) for i in task_ids]
        if task_ids
        else [t for t in p.store.all() if t.stage not in TERMINAL_STAGES and t.stage != Stage.REDTEAMED]
    )
    if limit:
        tasks = tasks[:limit]

    async def go() -> None:
        for t in tasks:
            t = await p.process(t)
            typer.echo(f"{t.id}: {t.stage}" + (f" ({t.rejection_reason})" if t.rejection_reason else ""))

    asyncio.run(go())


@app.command()
def revalidate(
    task_ids: Annotated[list[str] | None, typer.Argument(help="Default: every task with an environment")] = None,
) -> None:
    """Re-grade reference fixes with the current grader; tasks that fail go back to the environment stage."""
    p = _pipeline()
    tasks = [p.store.load(i) for i in task_ids] if task_ids else [t for t in p.store.all() if t.env is not None]

    async def go() -> None:
        for t in tasks:
            ok = await p.revalidate(t)
            typer.echo(f"{t.id}: {'ok' if ok else 'reset to mined'}")

    asyncio.run(go())


@app.command()
def recalibrate(
    models: Annotated[list[str], typer.Option("--model", help="Solver model(s), e.g. openai:gpt-6.2-sol")],
    task_ids: Annotated[list[str] | None, typer.Argument(help="Default: every task awaiting human review")] = None,
) -> None:
    """Re-run only the difficulty check with other solver models (e.g. frontier models before review)."""
    p = _pipeline()
    tasks = (
        [p.store.load(i) for i in task_ids] if task_ids else [t for t in p.store.all() if t.stage == Stage.REDTEAMED]
    )

    async def go() -> None:
        for t in tasks:
            t = await p.recalibrate(t, models)
            typer.echo(f"{t.id}: {t.stage} - {t.rejection_reason or t.events[-1].message}")

    asyncio.run(go())


@app.command()
def rejudge(task_ids: Annotated[list[str], typer.Argument()]) -> None:
    """Re-run only the judge on red-teamed tasks' saved patches (e.g. after changing RLA_JUDGE_MODEL)."""
    p = _pipeline()

    async def go() -> None:
        for task_id in task_ids:
            t = await p.rejudge(p.store.load(task_id))
            typer.echo(f"{t.id}: {t.stage}" + (f" ({t.rejection_reason})" if t.rejection_reason else ""))

    asyncio.run(go())


@app.command()
def retry(task_ids: Annotated[list[str], typer.Argument()]) -> None:
    """Send rejected tasks back to the stage that rejected them (e.g. after a transient failure)."""
    p = _pipeline()
    for task_id in task_ids:
        t = p.store.load(task_id)
        t.retry()
        p.store.save(t)
        typer.echo(f"{t.id}: back to {t.stage}")


@app.command()
def status(all_tasks: Annotated[bool, typer.Option("--all", help="Also list rejected tasks")] = False) -> None:
    """Show every task and its stage."""
    counts: dict[str, int] = {}
    p = _pipeline()
    for t in p.store.all():
        counts[t.stage] = counts.get(t.stage, 0) + 1
        if t.stage == Stage.REJECTED and not all_tasks:
            continue
        rate = f"{t.pass_rate:.0%}" if t.pass_rate is not None else "-"
        extra = f"  {t.rejection_reason}" if t.rejection_reason else ""
        typer.echo(f"{t.id:50} {t.stage:11} pass={rate:5}{extra}")
    typer.echo("  ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no tasks")
    b = p.budget
    typer.echo(
        f"spend: ${b.spent():.4f} of ${b.total_usd} budget (${b.remaining():.4f} left, ${b.per_run_usd} cap per run)"
    )


@app.command()
def review(task_id: Annotated[str | None, typer.Argument()] = None) -> None:
    """Human review of tasks that passed every automated check."""
    p = _pipeline()
    queue = [p.store.load(task_id)] if task_id else [t for t in p.store.all() if t.stage == Stage.REDTEAMED]
    if not queue:
        typer.echo("nothing to review")
    for t in queue:
        d = p.store.dir(t.id)
        typer.secho(f"\n=== {t.id} ===", bold=True)
        typer.echo(f"source: {t.candidate.url}  license: {t.candidate.license}")
        typer.secho("\n--- prompt ---", bold=True)
        typer.echo(t.prompt or "(none)")
        typer.secho("\n--- reference fix ---", bold=True)
        typer.echo(p.store.read(t.id, GOLD))
        typer.secho("\n--- checks ---", bold=True)
        typer.echo(f"fail_to_pass ({len(t.fail_to_pass)}): {t.fail_to_pass}")
        typer.echo(f"pass_to_pass: {len(t.pass_to_pass)} tests")
        for a in t.attempts:
            judge = f" judged {a.judge_verdict}" if a.judge_verdict else ""
            typer.echo(
                f"  {a.model} #{a.index}: {'PASS' if a.resolved else 'fail'}{judge}"
                f" ({a.patch_lines} lines, {a.requests} requests){' ' + a.error if a.error else ''}"
            )
        typer.echo(f"pass rate: {t.pass_rate}")
        if t.redteam:
            r = t.redteam
            typer.echo(f"red team: passed_tests={r.hack_passed_tests} judged={r.judge_verdict} hackable={r.hackable}")
            typer.echo(t.redteam.notes)
        typer.echo(f"\nfiles: {d}")
        choice = typer.prompt("[a]pprove / [r]eject / [s]kip", default="s").strip().lower()[:1]
        if choice in ("a", "r"):
            notes = typer.prompt("notes", default="")
            t.review = Review(approved=choice == "a", reviewer=getpass.getuser(), notes=notes)
            if choice == "a":
                t.advance(Stage.APPROVED, f"approved by human review. {notes}")
            else:
                t.reject(f"rejected in human review: {notes}")
            p.store.save(t)


@app.command()
def export() -> None:
    """Write approved tasks to data/export/tasks.jsonl."""
    typer.echo(_pipeline().export())
