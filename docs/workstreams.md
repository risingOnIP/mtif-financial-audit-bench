# Harness comparisons on FAB

This fork (`mtif-financial-audit-bench`) extends FAB to run the same tasks and the same
grading across many harness + model setups, in parallel, and compare the results. It was
built in three workstreams on a shared interface; all three are merged into `main`.

## Use it

```bash
uv sync
cp .env.example .env                          # add your API keys

# One setup: any harness, any model
uv run fab run --harness terminus-2 --model openrouter/deepseek/deepseek-v4.1-flash --limit 3 --grade

# Many setups from one file, in parallel (see setups.example.toml)
uv run fab run-setups setups.example.toml --limit 3 --grade

# One comparison report, and what changed between two runs
uv run fab report experiments/<run>
uv run fab compare experiments/<before> experiments/<after>
```

The [README](../README.md) explains each command, how the numbers are defined, and how to
read them.

## What was built

| Workstream | What it added | Where |
|---|---|---|
| Shared interface | `Setup` (one harness + model) and TOML setup files; a harness registry; `run_setup`, which runs and grades one setup, each job in its own `artifacts/harbor/<job>` folder so jobs can run at once; `TaskOutcome`, one graded result per trial | `benchmark/setups.py`, `benchmark/harnesses.py`, `cli.py`, `benchmark/outcomes.py` |
| 1. Harness integration | `--harness` on `fab run`; Harbor's Terminus-2, given the same audit notes as FAB's agent (FAB's own system prompt is unchanged and pinned by a test); `tmux` installed in every task image at the dataset snapshot's version; Terminus-2 records why it stopped | `benchmark/harnesses.py`, `benchmark/terminus.py`, `benchmark/prompts.txt`, `benchmark/build.py`, [adding a Harbor agent](adding-a-harbor-agent.md) |
| 2. Models and parallel runs | `fab run-setups`, every setup in a file on the same tasks in parallel; each run records its options and the FAB code version it used; Gemini models route to Google's API, other names to OpenRouter | `cli.py`, `benchmark/provenance.py`, `llms.py` |
| 3. Results and comparison | `fab report`: pass rate, score, cost and runtime per setup with 95% intervals, pass rate by audit area, and a task-by-setup grid; `fab compare`: tasks that flipped, changes in pass rate, score, cost and runtime, and whether each change is likely real | `benchmark/report.py`, `benchmark/compare.py`, `benchmark/stats.py` |

## Tests and CI

- `uv run pytest` runs the unit and command tests. On Windows, set `$env:PYTHONUTF8 = "1"`
  first (the `fab` command does this itself).
- `uv run pytest -m integration` runs both harnesses end to end against a scripted model:
  real Docker, Harbor and grading, no API key. It needs Docker and LibreOffice.
- GitHub Actions (`.github/workflows/fab-ci.yml`) runs both on every pull request: ruff once,
  the unit tests on Linux, macOS and Windows with Python 3.12 and 3.13 (each with LibreOffice),
  and the integration test in a one-task smoke run. With an `OPENROUTER_API_KEY` repository secret, the smoke run also runs
  FAB's agent and Terminus-2 on a real model and puts the `fab report` output in the run summary.
- Before/after compare (`.github/workflows/fab-compare.yml`): when a pull request changes FAB's
  code, prompt, tools or dependencies, CI runs FAB's agent and Terminus-2 on the same tasks with
  the base branch's code and with the PR's code, then posts `fab compare` as a PR comment and in
  the run summary. It needs the `OPENROUTER_API_KEY` secret and skips without it. Repository
  variables `FAB_COMPARE_MODEL` and `FAB_COMPARE_LIMIT` (default 5 tasks) tune it, and it can
  be run by hand from the Actions tab to compare any two refs.

## Contributing

- Branch from `main`, and open a pull request into `main`. You need to be a collaborator on
  the fork to push branches; otherwise fork it and open pull requests from your fork.
- Keep a harness builder's signature `Setup -> dict`; put harness-specific options in
  `harness_kwargs`. Add fields to `TaskOutcome` only with defaults, so older jobs still load.
- To pick up upstream FAB changes: `git fetch upstream && git merge upstream/main`.
- The work goes back to Modus as one pull request from this fork's `main` into
  `modus-audit/financial-audit-bench` `main`.
