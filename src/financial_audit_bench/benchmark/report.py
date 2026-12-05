"""Summarize finished Harbor jobs into one comparison report (pass rate, score, cost, runtime)."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

from financial_audit_bench.benchmark.outcomes import (
    SETUP_FILE,
    TaskOutcome,
    load_job_outcomes,
    read_setup,
)
from financial_audit_bench.benchmark.setups import Setup
from financial_audit_bench.benchmark.stats import (
    DEFAULT_REPS,
    FEW_TASKS,
    task_bootstrap,
    wilson_interval,
)

SCHEMA_VERSION = 1
RUN_ID_PREFIX = re.compile(r"^\d{8}-\d{6}-\d{6}-")
# Task ids are <binder>_<area>, e.g. manufacturing_v1_01_je_risk_testing; review tasks add _review.
BINDER_PREFIX = re.compile(r"^.+?_v\d+_\d+_")
MISSING = "missing_result"
# termination_reason values that mean the agent ran out of its budget: FAB's agent reports
# max_model_calls, FAB's Terminus-2 wrapper max_turns.
CALL_LIMIT_REASONS = {"max_model_calls", "max_turns"}

DEFINITIONS = {
    "pass": "Every rubric check passed (reward 1.0).",
    "score": "Partial credit: the grader's reward, rubric points earned / points possible.",
    "errored": ("The trial raised an exception or never wrote a result. It counts as a fail with "
                "score 0, as FAB's grader does: agent failures are never graded and a missing "
                "reward counts as 0 in the job mean."),
    "missing": "An expected trial (task x attempt) with no result.json on disk; counted as errored.",
    "hit_call_limit": ("The agent stopped at its model-call budget (termination_reason max_model_calls). "
                       "Counted as usual (often a fail), but flagged: the budget, not the answers, may be "
                       "the cause. 'not recorded' when the harness does not report why it stopped."),
    "ungraded": "No reward and no error, e.g. a run without --grade. Left out of pass rate and score.",
    "pass_rate_common": "Pass rate over only the tasks every setup in the report has results for.",
    "confidence_interval": ("95% interval for the rate over tasks like these. One attempt per task: Wilson "
                            "interval. Several attempts, and mean score: bootstrap resampling whole tasks."),
    "agent_runtime": "Agent execution time only, averaged over trials that did not error.",
    "wall_time": "Trial start to the end of the agent's run, including Docker setup; grading is not included.",
    "cost": "Mean over trials with a recorded cost; unknown when none was recorded.",
}


@dataclass
class Trial:
    task: str | None  # None for a missing trial of a bare job dir, whose task is unknown
    outcome: str  # "pass", "fail", "errored" or "ungraded"
    score: float | None
    cost_usd: float | None
    agent_seconds: float | None
    wall_seconds: float | None
    exception: str | None
    # Why the agent stopped, where the harness records it (FAB's agent does; others may not).
    termination: str | None = None

    @property
    def hit_limit(self) -> bool | None:
        """Stopped at its model-call budget; None when the harness did not say why it stopped."""
        return None if self.termination is None else self.termination in CALL_LIMIT_REASONS


@dataclass
class SetupResult:
    """One job's trials for one setup, as read back for the report."""
    label: str
    job: str
    model: str | None
    harness: str | None
    trials: list[Trial]
    settings: dict = field(default_factory=dict)  # what the run was configured with, where recorded
    code: dict | None = None  # FAB code version from run.json, when the run recorded one


def audit_area(task: str) -> str:
    return BINDER_PREFIX.sub("", task).removesuffix("_review")


def trial_from_outcome(outcome: TaskOutcome) -> Trial:
    """Report view of one TaskOutcome. TaskOutcome keeps score=None for errors; the report counts
    an errored trial as a fail with score 0, as FAB's job mean does."""
    if outcome.error:
        state, score = "errored", 0.0
    elif outcome.score is not None:
        state, score = ("pass" if outcome.passed else "fail"), float(outcome.score)
    else:
        state, score = "ungraded", None
    return Trial(task=outcome.task_id, outcome=state, score=score, cost_usd=outcome.cost_usd,
                 agent_seconds=outcome.runtime_sec, wall_seconds=outcome.wall_sec,
                 exception=outcome.error, termination=outcome.termination_reason)


def _missing(task: str | None) -> Trial:
    return Trial(task=task, outcome="errored", score=0.0, cost_usd=None, agent_seconds=None,
                 wall_seconds=None, exception=MISSING)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _setup_of(job: Path, entry: dict) -> Setup | None:
    """The setup that produced the job: run.json's record, else the job's own (read_setup)."""
    if isinstance(entry.get("setup"), dict):
        return Setup.from_dict(entry["setup"])
    try:
        return read_setup(job)
    except (FileNotFoundError, KeyError, ValueError):
        return None


def load_job(job: Path, entry: dict | None = None, *, task_ids: list[str] | None = None,
             n_attempts: int | None = None, dataset: str | None = None) -> SetupResult:
    """Load a job's trials and add a missing trial for every expected one without a result."""
    entry = entry or {}
    try:
        trials = [trial_from_outcome(outcome) for outcome in load_job_outcomes(job)]
    except FileNotFoundError:  # the job never started, so it has no folder or config
        trials = []
    # Harbor writes the job's config.json without defaults, so a missing n_attempts means 1.
    attempts = n_attempts or _read_json(job / "config.json").get("n_attempts") or 1
    total = _read_json(job / "result.json").get("n_total_trials")
    found = Counter(trial.task for trial in trials)
    if task_ids is not None and (total is None or total == len(task_ids) * attempts):
        # run.json says which tasks were expected, so missing trials keep their task.
        trials += [_missing(task) for task in task_ids for _ in range(attempts - found[task])]
    elif total is not None:
        trials += [_missing(None) for _ in range(total - len(trials))]

    setup = _setup_of(job, entry)
    named = isinstance(entry.get("setup"), dict) or (job / SETUP_FILE).is_file()
    label = (setup.name if setup and named else None) or entry.get("model_id") or RUN_ID_PREFIX.sub("", job.name)
    settings = {"model": setup.model if setup else entry.get("model_id"),
                "harness": setup.harness if setup else None,
                "reasoning_effort": setup.reasoning_effort if setup and named else None,
                "temperature": setup.temperature if setup and named else None,
                "max_model_calls": setup.max_model_calls if setup and named else None,
                "n_attempts": attempts, "dataset": dataset}
    return SetupResult(label=label, job=job.name, model=settings["model"], harness=settings["harness"],
                       trials=trials, settings=settings)


def load_setups(paths: list[Path]) -> list[SetupResult]:
    """Accept experiment directories (with run.json) and Harbor job directories, in any mix."""
    setups = []
    for path in paths:
        path = path.resolve()
        if (path / "run.json").is_file():
            run = json.loads((path / "run.json").read_text(encoding="utf-8"))
            root = path.parents[1]  # experiments/<run_id> -> checkout root
            # The Hugging Face snapshot directory name is the dataset revision.
            dataset = Path(run["dataset_path"]).name if run.get("dataset_path") else None
            for entry in run.get("jobs", []):
                saved = _read_json(path / entry["config"]) if entry.get("config") else {}
                attempts = (run.get("options") or {}).get("n_attempts") or saved.get("n_attempts")
                result = load_job(root / entry["path"], entry, task_ids=run.get("task_ids"),
                                  n_attempts=attempts, dataset=dataset)
                result.code = run.get("code")
                setups.append(result)
        elif (path / "result.json").is_file():
            setups.append(load_job(path))
        else:
            raise ValueError(f"{path} is neither an experiment directory (run.json) "
                             "nor a Harbor job directory (result.json)")
    counts = Counter(setup.label for setup in setups)
    for setup in setups:
        if counts[setup.label] > 1:
            setup.label = f"{setup.label} ({setup.job[:22]})"
    return setups


def _mean(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return fmean(known) if known else None


def pass_rate(trials: list[Trial]) -> float | None:
    graded = [trial for trial in trials if trial.outcome != "ungraded"]
    return sum(trial.outcome == "pass" for trial in graded) / len(graded) if graded else None


def summarize(trials: list[Trial]) -> dict:
    graded = [trial for trial in trials if trial.outcome != "ungraded"]
    finished = [trial for trial in trials if trial.outcome != "errored"]
    costs = [trial.cost_usd for trial in trials]
    return {
        "tasks": len({trial.task for trial in trials if trial.task}),
        "trials": len(trials),
        "passed": sum(trial.outcome == "pass" for trial in trials),
        "errored": sum(trial.outcome == "errored" for trial in trials),
        "missing": sum(trial.exception == MISSING for trial in trials),
        "ungraded": sum(trial.outcome == "ungraded" for trial in trials),
        "hit_call_limit": sum(trial.hit_limit is True for trial in trials),
        "termination_recorded": sum(trial.hit_limit is not None for trial in trials),
        "pass_rate": pass_rate(trials),
        "mean_score": _mean([trial.score for trial in graded]),
        "mean_cost_usd": _mean(costs),
        "priced_trials": sum(cost is not None for cost in costs),
        "mean_agent_seconds": _mean([trial.agent_seconds for trial in finished]),
        "mean_wall_seconds": _mean([trial.wall_seconds for trial in trials]),
    }


def _task_units(trials: list[Trial]) -> list[list[Trial]]:
    """Graded trials grouped by task; a missing trial with no known task is its own unit."""
    units: dict[object, list[Trial]] = defaultdict(list)
    for index, trial in enumerate(trials):
        if trial.outcome != "ungraded":
            units[trial.task or ("unknown", index)].append(trial)
    return list(units.values())


def pass_rate_ci(trials: list[Trial], seed: int = 0, reps: int = DEFAULT_REPS) -> dict | None:
    """95% CI for pass rate: Wilson over tasks with one attempt each, else a task bootstrap of the
    mean per-task pass fraction (attempts on one task are not independent)."""
    units = _task_units(trials)
    if not units:
        return None
    if all(len(unit) == 1 for unit in units):
        passes = sum(unit[0].outcome == "pass" for unit in units)
        low, high = wilson_interval(passes, len(units))
        return {"estimate": passes / len(units), "low": low, "high": high, "method": "wilson",
                "n_tasks": len(units)}
    fractions = [sum(t.outcome == "pass" for t in unit) / len(unit) for unit in units]
    n, estimate = len(fractions), fmean(fractions)
    low, high = task_bootstrap(fractions, reps=reps, seed=seed)
    if n < 2 or low == high:
        # A zero-width bootstrap claims certainty it does not have (e.g. every task 0 of 3).
        low, high = wilson_interval(round(estimate * n), n)
        return {"estimate": estimate, "low": low, "high": high, "method": "wilson_tasks_fallback",
                "n_tasks": n, "approximate": False}
    return {"estimate": estimate, "low": low, "high": high, "method": "task_bootstrap",
            "n_tasks": n, "approximate": n < FEW_TASKS}


def mean_score_ci(trials: list[Trial], seed: int = 0, reps: int = DEFAULT_REPS) -> dict | None:
    """95% task-bootstrap CI for the mean per-task score."""
    units = _task_units(trials)
    if not units:
        return None
    scores = [fmean(t.score for t in unit) for unit in units]
    n = len(scores)
    low, high = task_bootstrap(scores, reps=reps, seed=seed)
    result = {"estimate": fmean(scores), "low": low, "high": high, "method": "task_bootstrap",
              "n_tasks": n, "approximate": n < FEW_TASKS}
    if n < 2 or low == high:
        reason = (f"{n} task{'' if n == 1 else 's'}, all scored {scores[0]:.0%}"
                  if len(set(scores)) == 1 else f"only {n} task{'' if n == 1 else 's'}")
        result.update(low=None, high=None, reason=reason)
    return result


def build_report(setups: list[SetupResult], inputs: list[str] | None = None, *, seed: int = 0,
                 reps: int = DEFAULT_REPS) -> dict:
    task_sets = [{trial.task for trial in setup.trials if trial.task} for setup in setups]
    tasks = sorted(set().union(*task_sets)) if task_sets else []
    common = sorted(set.intersection(*task_sets)) if task_sets else []
    report = {
        "schema_version": SCHEMA_VERSION, "inputs": inputs or [], "definitions": DEFINITIONS,
        "tasks": tasks, "common_tasks": common,
        "tasks_differ": len(common) != len(tasks),
        "areas": sorted({audit_area(task) for task in tasks}),
        "stats": {"confidence": 0.95, "resampling_unit": "task", "seed": seed, "bootstrap_reps": reps},
        "setups": [],
    }
    for setup, task_set in zip(setups, task_sets, strict=True):
        by_task, by_area = defaultdict(list), defaultdict(list)
        for trial in setup.trials:
            if trial.task:
                by_task[trial.task].append(trial)
                by_area[audit_area(trial.task)].append(trial)
        report["setups"].append({
            "label": setup.label, "job": setup.job, "model": setup.model, "harness": setup.harness,
            **summarize(setup.trials),
            "pass_rate_ci": pass_rate_ci(setup.trials, seed, reps),
            "pass_rate_common": pass_rate([t for t in setup.trials if t.task in set(common)]),
            "pass_rate_common_ci": pass_rate_ci([t for t in setup.trials if t.task in set(common)], seed, reps),
            "mean_score_ci": mean_score_ci(setup.trials, seed, reps),
            "tasks_not_in_common": sorted(task_set - set(common)),
            "by_area": {area: pass_rate(trials) for area, trials in by_area.items()},
            "by_area_ci": {area: pass_rate_ci(trials, seed, reps) for area, trials in by_area.items()},
            "grid": {task: {"passed": sum(t.outcome == "pass" for t in trials),
                            "errored": sum(t.outcome == "errored" for t in trials),
                            "ungraded": sum(t.outcome == "ungraded" for t in trials),
                            "hit_call_limit": sum(t.hit_limit is True for t in trials),
                            "attempts": len(trials)}
                     for task, trials in by_task.items()},
            "trial_results": [{**asdict(trial), "hit_call_limit": trial.hit_limit} for trial in setup.trials],
        })
    return report


def warnings(report: dict) -> list[str]:
    notes = []
    if report["tasks_differ"]:
        differing = sorted(set(report["tasks"]) - set(report["common_tasks"]))
        common = len(report["common_tasks"])
        advice = (f"compare the common-task pass rate ({common} tasks)" if common
                  else "they have no tasks in common, so their pass rates are not comparable")
        notes.append(f"Setups ran different tasks; {advice}. Not run by every setup: " + ", ".join(differing))
    for setup in report["setups"]:
        if setup["missing"]:
            notes.append(f"{setup['label']}: {setup['missing']} expected trials have no result "
                         "and count as errored.")
        if setup["ungraded"]:
            notes.append(f"{setup['label']}: {setup['ungraded']} ungraded trials are left out, "
                         "so its pass rate uses fewer trials.")
        if setup["hit_call_limit"]:
            notes.append(f"{setup['label']}: {setup['hit_call_limit']} of {setup['trials']} trials stopped at the "
                         "model-call limit; those failures may mean the budget was too small, not wrong answers.")
    return notes


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _ci(ci: dict | None) -> str:
    if ci is None:
        return "—"
    if ci["low"] is None:
        return f"{ci['estimate']:.1%} (CI not estimable: {ci['reason']})"
    dagger = "†" if ci.get("approximate") else ""
    return f"{ci['estimate']:.1%} (95% CI {ci['low'] * 100:.0f}–{ci['high'] * 100:.0f}%{dagger})"


def _secs(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}s"


def _cost(row: dict) -> str:
    if row["mean_cost_usd"] is None:
        return "unknown"
    partial = "" if row["priced_trials"] == row["trials"] else f" ({row['priced_trials']}/{row['trials']} priced)"
    return f"${row['mean_cost_usd']:.4f}{partial}"


def _limit(row: dict) -> str:
    if not row["termination_recorded"]:
        return "not recorded"
    if row["termination_recorded"] == row["trials"]:
        return str(row["hit_call_limit"])
    return f"{row['hit_call_limit']} ({row['termination_recorded']} of {row['trials']} recorded)"


def _cell(cell: dict | None) -> str:
    if cell is None:
        return ""
    if cell["attempts"] == 1:
        outcome = ("pass" if cell["passed"] else "error" if cell["errored"]
                   else "ungraded" if cell["ungraded"] else "fail")
        return outcome + (" (hit call limit)" if cell["hit_call_limit"] else "")
    flags = "".join(f", {n} {name}" for name, n in (("errored", cell["errored"]),
                                                     ("ungraded", cell["ungraded"]),
                                                     ("hit call limit", cell["hit_call_limit"])) if n)
    return f"{cell['passed']}/{cell['attempts']}{flags}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    escape = [[str(value).replace("|", "\\|") for value in row] for row in [header, *rows]]
    return ["| " + " | ".join(escape[0]) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in escape[1:])]


def render_markdown(report: dict) -> str:
    setups = report["setups"]
    labels = [setup["label"] for setup in setups]
    lines = ["# FAB comparison report", ""]
    lines += [f"> **Warning:** {note}" for note in warnings(report)]
    lines += ["", *(f"- **{name}**: {text}" for name, text in DEFINITIONS.items()), "", "## Summary", ""]
    lines += _table(
        ["Setup", "Harness", "Model", "Tasks", "Trials", "Errored", "Missing", "Ungraded", "Hit call limit", "Pass rate",
         "Pass rate (common tasks)", "Mean score", "Mean cost / trial", "Agent runtime", "Wall time"],
        [[s["label"], s["harness"] or "—", s["model"] or "—", s["tasks"], s["trials"], s["errored"],
          s["missing"], s["ungraded"], _limit(s), _ci(s["pass_rate_ci"]), _ci(s["pass_rate_common_ci"]),
          _ci(s["mean_score_ci"]), _cost(s), _secs(s["mean_agent_seconds"]), _secs(s["mean_wall_seconds"])]
         for s in setups])
    lines += ["", "With one attempt per task, pass-rate intervals are Wilson intervals over tasks; with "
              "several, and for mean score, they are task bootstraps "
              f"({report['stats']['bootstrap_reps']} resamples, seed {report['stats']['seed']}). A bootstrap "
              "with no spread falls back to Wilson over tasks (pass rate) or is reported as not estimable "
              "(mean score) rather than shown as a zero-width interval.",
              "", "## Pass rate by audit area", "",
              "About six tasks per area, so these intervals are wide; read them as rough.", ""]
    lines += _table(["Area", *labels],
                    [[area, *(_ci(s["by_area_ci"][area]) if area in s["by_area"] else "" for s in setups)]
                     for area in report["areas"]])
    cis = [ci for s in setups for ci in (s["pass_rate_ci"], s["pass_rate_common_ci"], s["mean_score_ci"],
                                         *s["by_area_ci"].values()) if ci]
    if any(ci.get("approximate") and ci["low"] is not None for ci in cis):
        lines += ["", f"†: few tasks (under {FEW_TASKS}), so this bootstrap interval is approximate."]
    lines += ["", "## Task results", ""]
    lines += _table(["Task", *labels],
                    [[task, *(_cell(s["grid"].get(task)) for s in setups)] for task in report["tasks"]])
    return "\n".join(lines) + "\n"


def write_report(paths: list[Path], output: Path, seed: int = 0) -> tuple[Path, Path]:
    report = build_report(load_setups(paths), [str(path) for path in paths], seed=seed)
    if not report["setups"]:
        raise ValueError("No jobs found in the given paths")
    output.mkdir(parents=True, exist_ok=True)
    markdown, data = output / "report.md", output / "report.json"
    markdown.write_text(render_markdown(report), encoding="utf-8")
    data.write_text(json.dumps(report, indent=2) + "\n")
    return markdown, data
