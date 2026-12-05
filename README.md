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

On Windows, `fab` switches Python to UTF-8 mode itself, because the task files are UTF-8 and
Windows' default encoding can't read them. To run the tests on Windows, turn it on for the
shell first: `$env:PYTHONUTF8 = "1"` in PowerShell, then `uv run pytest`.

Tasks are downloaded automatically from
[Hugging Face](https://huggingface.co/datasets/modusaudit/FinancialAuditBench)
when running the benchmark.

## Run

```bash
uv run fab run --model gpt-6-astra --reasoning-effort medium --grade
```

Results are saved in `jobs/`. Omit `--grade` to skip grading; add `--review`
to run review tasks.

`--harness` picks the agent harness that drives the model: `fab` (the default, FAB's own audit
agent) or `terminus-2` (Harbor's general-purpose terminal agent). Both get the same tasks, the
same audit notes, the same task image and the same grading, so their results compare directly.
To add another Harbor agent, see [Adding a Harbor agent](docs/adding-a-harbor-agent.md).

```bash
uv run fab run --harness terminus-2 --model openrouter/deepseek/deepseek-v4.1-flash --grade
```

Each run's `experiments/<run>/run.json` also records the FAB code it used: the git commit,
whether the package source had uncommitted changes (and a hash of them), SHA-256 hashes of the
agent's prompt (`benchmark/prompts.txt`) and code (`benchmark/agent.py`), and the installed
harbor, litellm and openai versions with a hash of `uv.lock`.

Pass the model name directly, including its provider prefix when needed
(e.g. `openrouter/google/gemini-3.8-flash`). `claude-…` calls Anthropic, `gpt-…` OpenAI,
`gemini/…` Google's Gemini API (`GEMINI_API_KEY`), and other names go through OpenRouter. Reasoning effort defaults to `medium`;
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
(agent execution only; wall time, which adds Docker and agent setup but not grading, is shown
separately), plus pass rate by audit area and a task-by-setup grid (`passes/attempts` when there
are several attempts). The report states its definitions at the top; in short:

- A pass means every rubric check passed (reward 1.0); mean score is partial credit.
- Errored trials, including expected trials with no result on disk, count as failures with
  score 0. This matches the grader, which never grades a failed agent run and counts a missing
  reward as 0 in the job mean. A timeout is an audit not finished.
- Ungraded trials (no `--grade`) are left out, and the report warns that it did so.
- Trials that stopped at the model-call limit are counted per setup, marked in the task grid,
  and listed by `fab compare` when that changes between runs. A failure there may mean the budget
  was too small rather than a wrong answer. Harnesses that don't record why they stopped show
  "not recorded".
- When setups ran different tasks, the report says so and adds a pass rate over the common tasks.
- Cost is averaged only over trials with a recorded cost and shown as unknown otherwise.

### Compare two runs

```bash
uv run fab compare experiments/<before> experiments/<after> [--pair BEFORE=AFTER ...]
```

Writes `compare.md` and `compare.json` (default `reports/compare-<timestamp>/`). Setups are
paired by label; when the labels differ, name each pair with `--pair`. Only tasks both sides
ran are compared, and the rest are listed. For each pair it shows the change in pass rate,
mean score, agent runtime and cost (when both sides have one), and which tasks changed:
with one attempt per task, fail↔pass flips listed apart from changes to or from errored
(a crash is a different regression from a wrong answer); with several attempts, tasks whose
pass fraction moved, largest change first. When both runs recorded their FAB code version, it
says what changed under test (the agent prompt or agent code, with both commits) and warns when
a run had uncommitted changes. It warns when the pair's recorded settings
(model, harness, reasoning effort, temperature, budget, attempts, dataset revision) differ.

### Reading the numbers

FAB has 45 tasks, so a run is a small sample and the numbers move a lot by chance.

- **One task is 2.2 points.** With one attempt per task, a single task flipping from fail to
  pass moves the pass rate by 2.2 percentage points.
- **Intervals are wide, and that is honest.** `fab report` shows each pass rate with a 95%
  interval. At 22 of 45 the interval is about 35–63%: another 45 tasks like these could easily
  land anywhere in it. Audit areas have about six tasks each, so their intervals are wider still.
  Two setups whose intervals overlap heavily are not shown to differ. To test whether two setups
  differ, use `fab compare`: it pairs them task by task, which is more sensitive than comparing
  intervals.
- **A change has to be large to show up.** In `fab compare`, at least 6 tasks must flip the same
  way with none flipping back (13.3 points) before any pass-rate change reaches p < 0.05. If some
  tasks flip each way, the net has to be bigger: with 10 flips in total, 9 vs 1 is needed. Each
  comparison prints this "sensitivity" line for its own numbers.
- **"Not distinguishable from noise" does not mean "no change".** It means this sample is too
  small to tell. A real effect of a few points will usually look like this on 45 tasks.
- **Use `--n-attempts 3` or more to compare changes.** A model does not give the same answer every
  time, so one run can flip tasks by luck. Several attempts per task measure each task's pass
  rate instead of one coin toss, and the tests then use those per-task rates.

Which test is used:

- **p-values always come from exact tests; the bootstrap gives intervals only.** Exact tests stay
  honest on a handful of tasks, where bootstrap p-values are badly overconfident.
- **Report intervals.** One attempt per task: a Wilson interval over tasks. Several attempts, and
  mean score: a bootstrap that resamples whole tasks, because attempts on the same task share its
  difficulty and are not independent. A bootstrap with no spread (for example every task at 0)
  falls back to a Wilson interval over tasks, or is reported as not estimable for mean score.
  Intervals resting on fewer than 10 tasks are marked † as approximate.
- **Compare, one attempt on both sides.** An exact McNemar test on the tasks whose pass/not-pass
  outcome changed (errored counts as not-pass).
- **Compare, several attempts, and mean score.** An exact sign test: count the tasks that went up
  and the tasks that went down (ties are dropped) and ask whether that split could be chance. With
  one pass/fail attempt per task this is the same McNemar test.
- "Likely real" means p < 0.05. Bootstraps use a fixed seed (`--seed`, default 0) recorded in the
  JSON, so results are reproducible. Comparing several pairs at once tests several hypotheses; add
  `--holm` to correct the p-values for that.

## Generate synthetic binders

```bash
uv run fab generate-synthetic-binder manufacturing generated_binders/demo --seed 42
```

## Documentation

- [Harness comparisons: what was built, tests and CI (this fork)](docs/workstreams.md)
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
