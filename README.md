# FinancialAuditBench

A benchmark for evaluating AI agents on financial statement audit tasks. Agents
receive synthetic engagement binders and workpaper templates, perform the
specified audit procedures, and submit completed workpapers for rubric-based
evaluation.

The paper benchmark contains **45 tasks** across six engagement binders, with
45 matching review tasks.

## Setup

Requires Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), and Docker for agent
execution. Grading runs locally and requires LibreOffice (`soffice` on `PATH`).
Run from the repository root:

```bash
uv sync
cp .env.example .env
```

Add your provider API keys to `.env`.

Tasks are downloaded automatically from
[Hugging Face](https://huggingface.co/datasets/modusaudit/FinancialAuditBench)
when running the benchmark.

## Run

```bash
uv run fab run --model gpt-6-astra --reasoning-effort medium --grade
```

Results are saved in `jobs/`. Omit `--grade` to skip grading; add `--review`
to run review tasks.

Each run's `experiments/<run>/run.json` also records the FAB code it used: the git commit,
whether the package source had uncommitted changes (and a hash of them), SHA-256 hashes of the
agent's prompt (`benchmark/prompts.txt`) and code (`benchmark/agent.py`), and the installed
harbor, litellm and openai versions with a hash of `uv.lock`.

Pass the model name directly, including its provider prefix when needed
(e.g. `openrouter/google/gemini-3.8-flash`). Reasoning effort defaults to `medium`;
use `--num-workers` to set the number of concurrent tasks.

### Several setups at once

```bash
uv run fab run-setups setups.toml --grade
```

Runs every harness + model setup in the file (see `setups.example.toml`) on the same tasks,
in parallel, one Harbor job each, then grades each job. `experiments/<run>/run.json` lists every
job with its setup and the run-wide options. Task selection, `--grade` and `--n-attempts` work
as in `fab run`; `--num-workers` is per setup. Each setup's Harbor output goes to
`experiments/<run>/<job>.harbor.log`. A setup that fails doesn't stop the others; the command
lists the failures at the end.

### OpenRouter

Set `FAB_OPENROUTER_STREAM=1` in `.env` for OpenRouter models. Long silent reasoning
can otherwise hit OpenRouter's upstream idle timeout, which returns an empty reply.
Optional settings:

- `FAB_OPENROUTER_PROVIDER`: JSON provider preferences for agent calls (the judge is not pinned), e.g.
  `{"only": ["google-vertex/us"]}`.
- `FAB_JUDGE_MODEL`: route the judge through another provider, e.g.
  `openrouter/openai/gpt-5.6-luna`. The judge model stays the same; the published
  results used OpenAI's Responses API directly.

`.env` does not override variables already exported in your shell.

Grading starts after each model job finishes. Recalculation uses shared batches
of up to 32 workbooks, followed by parallel grading controlled by `--num-workers`.

### Report

```bash
uv run fab report experiments/<run> [experiments/<run> | jobs/<job> ...]
```

Writes `report.md` and `report.json` (into the experiment directory when given one, otherwise
`reports/<timestamp>/`): per setup the pass rate, mean score, mean cost, and agent runtime
(agent execution only; wall time, which includes Docker setup and the grading queue, is shown
separately), plus pass rate by audit area and a task-by-setup grid (`passes/attempts` when there
are several attempts). The report states its definitions at the top; in short:

- A pass means every rubric check passed (reward 1.0); mean score is partial credit.
- Errored trials, including expected trials with no result on disk, count as failures with
  score 0. This matches the grader, which never grades a failed agent run and counts a missing
  reward as 0 in the job mean. A timeout is an audit not finished.
- Ungraded trials (no `--grade`) are left out, and the report warns that it did so.
- Trials that stopped at the model-call limit are counted per setup and marked in the task
  grid. A failure there may mean the budget
  was too small rather than a wrong answer. Harnesses that don't record why they stopped show
  "not recorded".
- When setups ran different tasks, the report says so and adds a pass rate over the common tasks.
- Cost is averaged only over trials with a recorded cost and shown as unknown otherwise.

## Generate synthetic binders

```bash
uv run fab generate-synthetic-binder manufacturing generated_binders/demo --seed 42
```

## Documentation

- [Harness comparison workstreams (this fork)](docs/workstreams.md)
- [Tasks and grading](docs/benchmark-tasks.md)
- [Published agent trajectories](https://huggingface.co/datasets/modusaudit/FinancialAuditBench-Trajectories)
- [Synthetic binder generation](src/financial_audit_bench/synthetic_binders/README.md)
- [Differential privacy](docs/dp-release/README.md)

## License

Copyright © 2026 Modus Audit Inc. [MIT License](LICENSE).

## Certificate trust

Use uv 0.13.5 or later before installing dependencies. Project commands enforce
this minimum. For pip-based installations, upgrade pip
to 26.2.2 or later through a verified installer before downloading dependencies.
The dependency floor is certifi 2026.10.19.

Refresh existing environments after updating this checkout. Operating-system,
custom CA, browser, and standalone CLI stores need separate verification; a
Python lock update does not repair them. Preserve required private CAs and reject
the incident root fingerprints listed in the
[Python incident guidance](https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576).
