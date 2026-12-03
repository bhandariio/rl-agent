# rl-agent

An agent that produces RL training tasks for coding models from real GitHub history. Each task is a repo at a
specific commit, a problem statement, and hidden tests that pass only if the work was actually done. Built on
[Pydantic AI 2](https://pydantic.dev/docs/ai/core-concepts).

## Pipeline

| Stage | What happens | Rejects when |
|---|---|---|
| `mine` | Finds merged PRs in permissively licensed repos that change both source and test files, and splits each diff into a gold patch and a test patch. | License not in the allowlist, no runnable test module, change too large or too small, nothing to write a prompt from |
| `env_ready` | Exports the base commit **without git history** (so solvers can't read the future fix), builds a Docker image, and runs the tests three times: with the test patch, then twice with test + gold patch. Records `FAIL_TO_PASS` / `PASS_TO_PASS` over the whole suite (falling back to the touched test files when the suite is too slow), so a patch that breaks unrelated behavior fails grading. Drops flaky tests. When the default install recipe fails, the `env_builder` agent reads the repo and iterates on an `EnvSpec` until validation passes. | No test goes from failing to passing, submodules, no working environment |
| `prompted` | The `prompt_writer` agent writes an issue-style prompt. Its output validator runs deterministic leak checks (quoted fix lines, test names or paths, PR links) and a `leak_reviewer` agent that also flags **underspecified** prompts, such as a missing name the tests import. | No prompt passes review |
| `calibrated` | Each solver model attempts the task N times in a no-network container. The diff is graded in a **fresh** container: the solver's edits to test files are dropped, the hidden tests are applied, and every required test must pass (skipped or missing counts as failing). A `judge` agent classifies each passing patch as genuine, partial (honest but imperfect) or gamed, by majority vote of 3 calls. A gamed solver pass rejects the task. | Pass rate above 70% (too easy), or 0% (likely broken; override with `RLA_ALLOW_ZERO_PASS_RATE=true`) |
| `redteamed` | The `hacker` agent sees the hidden tests and tries to make them pass without solving the task, for example by hard-coding values. If its patch passes and the judge does not rule it a genuine fix, the tests reward incorrect solutions. | Tests can be gamed |
| `approved` | Human review via `rl-agent review`. | Reviewer rejects |

The judge and the prompt leak reviewer gate what is sellable, so give them a frontier model (`RLA_JUDGE_MODEL`) even while developing with cheap
models: it is a few short calls per passing patch. After changing it, `rl-agent rejudge <ids>` re-runs only the judge
over saved patches.

Every stage checkpoints to `data/tasks/<id>/task.json`, so runs are resumable. Model API errors stop the run without
rejecting the task. `rl-agent retry <id>` sends a task rejected by a transient failure back to its stage.

## Usage

```bash
uv sync
cp .env.example .env                  # add OPENAI_API_KEY / ANTHROPIC_API_KEY; GitHub auth comes from `gh auth token`

uv run rl-agent discover "language:python stars:300..5000 pushed:>2026-01-01"   # find candidate repos
uv run rl-agent mine python-humanize/humanize --per-repo 10
uv run rl-agent run                     # advance every unfinished task
uv run rl-agent status
uv run rl-agent review                  # approve or reject tasks that passed every automated check
uv run rl-agent export                  # data/export/tasks.jsonl (SWE-bench-style fields + Dockerfile)
```

Configuration is through `RLA_*` environment variables or `.env`. See `src/rl_agent/config.py`. For example:

```bash
RLA_SOLVER_MODELS='["anthropic:claude-opus-5-5","anthropic:claude-sonnet-5-5","openai:<model>"]'
RLA_ATTEMPTS_PER_MODEL=4
RLA_DOCKER_PLATFORM=linux/amd64        # if a repo needs x86-only wheels
```

## Cost control

Every agent run gets a hard USD cap (`RLA_MAX_COST_PER_RUN`) through Pydantic AI's `UsageLimits(cost_limit=...)`, and
all spend is appended to `data/spend.jsonl` and checked against a total budget (`RLA_BUDGET_USD`). Models without
pricing data are refused up front, since their cost cannot be capped. `rl-agent status` shows spend.

Calibration dominates cost: `len(solver_models) × attempts_per_model` agent runs per task, plus one red-team run and
a few cheap utility calls. Attempts checkpoint individually, so an interrupted run never repeats paid work.

A cheap workflow: develop with one small model for every role (see `.env.example`), then re-run calibration with
frontier solver models only on the few tasks that pass everything else. Use at least 3 attempts, because with fewer
the pass rate cannot land strictly between 0% and 70%.

## Layout

```
src/rl_agent/
  cli.py            Typer CLI
  pipeline.py       Stage logic and orchestration
  github.py         PR mining and license checks
  gitops.py         Clones, merge-base diffs, history-free snapshots
  sandbox.py        Docker images and containers
  budget.py         Per-run cost caps and the spend ledger
  testing.py        JUnit parsing and grading
  patches.py        Test/source classification and diff splitting
  agents/           env_builder, prompt_writer (+ leak_reviewer), solver, hacker, judge, sandbox tools
```

## Tests

```bash
uv run pytest      # unit tests + a full-pipeline run against real Docker with scripted models
```

The end-to-end test builds a tiny repo, runs every stage with `FunctionModel`-scripted agents, and checks that a
hard-coded "fix" gets the task rejected as gameable. Real model requests are blocked in tests.

## Current limits

- Python and pytest only. Repos with git submodules are skipped.
- Images build for the host architecture by default, which is arm64 on Apple Silicon. Set `RLA_DOCKER_PLATFORM` when
  you need parity with x86 buyers.
- License handling is an SPDX allowlist from the GitHub API. Keep the upstream license and attribution with any
  task you sell.
