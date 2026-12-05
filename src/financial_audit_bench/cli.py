from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from financial_audit_bench.benchmark.build import MARKER, prepare
from financial_audit_bench.benchmark.dataset import DATASET_REVISION, resolve_dataset
from financial_audit_bench.benchmark.harnesses import require_harness
from financial_audit_bench.benchmark.outcomes import write_setup
from financial_audit_bench.benchmark.provenance import code_version
from financial_audit_bench.benchmark.setups import DEFAULT_HARNESS, Setup, load_setups, slug
from financial_audit_bench.benchmark.grading.local import (
    copy_job,
    grade_job,
    require_libreoffice,
)
from financial_audit_bench.benchmark.grading.recalculation_cache import (
    RecalculationCache,
)
from financial_audit_bench.defaults import DEFAULT_MAX_MODEL_CALLS
from financial_audit_bench.synthetic_binders.models import (
    SUPPORTED_BUSINESS_TYPES,
    SyntheticBinderConfig,
)

DEFAULT_BINDERS_DIR = "generated_binders"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fab")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_generate_synthetic_binder_parser(subparsers)
    add_run_parser(subparsers)
    add_run_setups_parser(subparsers)
    add_regrade_parser(subparsers)
    add_report_parser(subparsers)
    add_compare_parser(subparsers)
    return parser


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tasks-dir", type=Path,
                        help="Use a local dataset containing tasks/, review_tasks/, and inputs/ instead of Hugging Face.")
    source.add_argument("--dataset-revision", default=DATASET_REVISION,
                        help=f"Hugging Face task revision (default: {DATASET_REVISION}).")


def add_run_parser(subparsers) -> None:
    parser = subparsers.add_parser("run", help="Rebuild tasks and run the benchmark with Harbor.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model",
                           help="Model name, e.g. gpt-6-astra or openrouter/google/gemini-3.8-flash.")
    selection.add_argument("--agent", choices=("oracle", "nop"), help="Run a Harbor diagnostic control instead of a model.")
    parser.add_argument("--harness", default=DEFAULT_HARNESS,
                        help=f"Agent harness to run the model in (default: {DEFAULT_HARNESS}).")
    parser.add_argument("--reasoning-effort", default="medium", help="Model reasoning effort (default: medium).")
    parser.add_argument("--temperature", type=float, help="Sampling temperature; omitted by default.")
    parser.add_argument("--max-model-calls", type=int, default=DEFAULT_MAX_MODEL_CALLS)
    add_run_arguments(parser)
    parser.set_defaults(func=run_benchmark)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Task selection and run options shared by ``run`` and ``run-setups``."""
    parser.add_argument("--review", action="store_true", help="Use the review task catalog.")
    parser.add_argument("--task", action="append", dest="task_ids", help="Task ID; repeat to select more.")
    parser.add_argument("--binder", help="Input binder name, e.g. manufacturing_v1_01.")
    parser.add_argument("--limit", type=int, help="Maximum number of tasks.")
    parser.add_argument("--num-workers", type=int, default=4, help="Concurrent trials per setup (default: 4).")
    parser.add_argument("--n-attempts", type=int, default=1)
    parser.add_argument("--grade", action="store_true", help="Grade saved workbooks locally after execution.")
    add_dataset_arguments(parser)


def add_run_setups_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-setups", help="Run every harness + model setup in a TOML file on the same tasks, in parallel.")
    parser.add_argument("setups", type=Path, help="Setup file with one [[setup]] per harness + model "
                                                  "(see setups.example.toml).")
    add_run_arguments(parser)
    parser.set_defaults(func=run_setups)


@dataclass(frozen=True)
class RunOptions:
    """Run settings shared by every setup in one run (same tasks, same grading)."""

    num_workers: int = 4
    n_attempts: int = 1
    limit: int | None = None
    grade: bool = False


@dataclass(frozen=True)
class RunContext:
    """Where one run's inputs and outputs live; one per ``fab run`` invocation."""

    root: Path
    run_id: str
    dataset_root: Path
    tasks: list

    @property
    def experiment(self) -> Path:
        return self.root / "experiments" / self.run_id

    def job_name(self, suffix: str) -> str:
        return f"{self.run_id}-{slug(suffix)}"

    def job_entry(self, suffix: str, **extra) -> dict:
        name = self.job_name(suffix)
        return {**extra, "path": f"jobs/{name}", "config": name + ".json"}

    @classmethod
    def start(cls, root: Path, dataset_root: Path, tasks: list) -> RunContext:
        run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        context = cls(root=root, run_id=run_id, dataset_root=dataset_root, tasks=tasks)
        (root / "jobs").mkdir(parents=True, exist_ok=True)
        context.experiment.mkdir(parents=True)
        return context

    def write_metadata(self, jobs: list[dict], *, grade: bool, options: RunOptions | None = None) -> None:
        (self.experiment / "run.json").write_text(json.dumps({
            "kind": "benchmark_run", "run_id": self.run_id, "local_grading": grade,
            "code": code_version(),
            # Run-wide options, so readers know e.g. how many attempts each task should have.
            **({"options": asdict(options)} if options else {}),
            "dataset_path": str(self.dataset_root),
            "task_ids": [task.short_name for task in self.tasks],
            "jobs": jobs,
        }, indent=2) + "\n")


def select_tasks(args: argparse.Namespace, dataset_root: Path) -> list:
    from financial_audit_bench.benchmark.tasks import load_tasks

    tasks = load_tasks(dataset_root / ("review_tasks" if args.review else "tasks"))
    if args.task_ids:
        tasks = [task for task in tasks if task.short_name in args.task_ids]
    if args.binder:
        tasks = [task for task in tasks if task.config.metadata["binder"] == args.binder]
    if args.limit is not None:
        # Apply the limit here, so run.json lists exactly the tasks Harbor runs.
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("No tasks match the selected binder and task IDs")
    pending = [task.short_name for task in tasks if task.config.metadata.get("grading") == "pending"]
    if pending and (args.grade or getattr(args, "agent", None) == "oracle"):
        raise ValueError("Grading and oracle controls are not ready for: " + ", ".join(pending)
                         + ". Run these tasks without --grade and with a model or nop agent.")
    return tasks


def run_job(context: RunContext, agent: dict, job_suffix: str, options: RunOptions,
            log: Path | None = None) -> Path:
    """Run one Harbor job (one agent over the run's tasks), grade it, and return its folder.

    Each job builds its tasks into its own ``artifacts/harbor/<job>`` folder, so several
    jobs from the same checkout can run at the same time. ``log`` takes Harbor's output
    instead of the terminal, so parallel jobs don't interleave.
    """
    from harbor.models.job.config import JobConfig

    from financial_audit_bench.benchmark.tasks import load_tasks

    root = context.root
    job_name = context.job_name(job_suffix)
    prepared_rel = f"artifacts/harbor/{job_name}"
    config = JobConfig.model_validate({
        "job_name": job_name, "jobs_dir": "jobs",
        "n_concurrent_trials": options.num_workers, "n_attempts": options.n_attempts,
        "retry": {"max_retries": 0}, "verifier": {"disable": True},
        "datasets": [{"path": prepared_rel, "n_tasks": options.limit}],
        "agents": [agent],
    })
    prepared = prepare(context.tasks, root, dataset_root=context.dataset_root,
                       output=root / prepared_rel)
    shutil.copy2(prepared / MARKER, context.experiment / MARKER)
    print(f"Prepared {len(context.tasks)} tasks in {prepared}", flush=True)
    config_path = context.experiment / (job_name + ".json")
    config_path.write_text(config.model_dump_json(indent=2, exclude_none=True) + "\n")
    job_dir = root / "jobs" / job_name

    with ExitStack() as stack:
        recalculation_cache = None
        if options.grade:
            directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="fab-grade-cache-"))
            recalculation_cache = RecalculationCache(Path(directory))
        command = [sys.executable, "-m", "harbor.cli.main", "run", "-c", str(config_path), "-y"]
        if log is None:
            subprocess.run(command, cwd=root, check=True)
        else:
            with log.open("w") as output:
                subprocess.run(command, cwd=root, check=True, stdout=output, stderr=subprocess.STDOUT)
        if options.grade:
            grade_job(job_dir, load_tasks(prepared), options.num_workers,
                      recalculation_cache=recalculation_cache)
    return job_dir


def run_setup(context: RunContext, setup: Setup, options: RunOptions, log: Path | None = None) -> Path:
    """Run and grade one harness + model setup. ``run-setups`` calls this once per setup."""
    from financial_audit_bench.benchmark.harnesses import agent_config

    job_dir = run_job(context, agent_config(setup), setup.name, options, log=log)
    write_setup(job_dir, setup)
    return job_dir


def run_benchmark(args: argparse.Namespace) -> None:
    root = Path.cwd()
    if args.agent == "oracle" and args.tasks_dir is None:
        raise ValueError("The published dataset has no reference solutions. "
                         "Oracle controls require --tasks-dir with local solution files.")
    setup = None if args.agent else Setup(
        harness=args.harness, model=args.model, reasoning_effort=args.reasoning_effort,
        temperature=args.temperature, max_model_calls=args.max_model_calls)
    if setup:
        require_harness(setup.harness)

    dataset_root = resolve_dataset(args.tasks_dir, revision=args.dataset_revision)
    tasks = select_tasks(args, dataset_root)
    if args.grade:
        require_libreoffice()
    options = run_options(args)
    context = RunContext.start(root, dataset_root, tasks)
    print(f"Saving jobs to {root / 'jobs'}; experiment metadata to {context.experiment}", flush=True)
    if setup:
        context.write_metadata([context.job_entry(setup.name, model_id=setup.model, setup=setup.to_dict())],
                               grade=args.grade, options=options)
        job_dir = run_setup(context, setup, options)
    else:
        context.write_metadata([context.job_entry(args.agent, model_id=args.agent)],
                               grade=args.grade, options=options)
        job_dir = run_job(context, {"name": args.agent}, args.agent, options)
    require_completed_job(job_dir)


def run_options(args: argparse.Namespace) -> RunOptions:
    return RunOptions(num_workers=args.num_workers, n_attempts=args.n_attempts,
                      limit=args.limit, grade=args.grade)


def run_setups(args: argparse.Namespace) -> None:
    """Run every setup in a setup file on the same tasks, in parallel, one Harbor job each."""
    from financial_audit_bench.benchmark.harnesses import agent_config

    setups = load_setups(args.setups)
    for setup in setups:
        agent_config(setup)  # fail before building anything if a harness can't run this setup
    root = Path.cwd()
    dataset_root = resolve_dataset(args.tasks_dir, revision=args.dataset_revision)
    tasks = select_tasks(args, dataset_root)
    if args.grade:
        require_libreoffice()
    options = run_options(args)
    context = RunContext.start(root, dataset_root, tasks)
    context.write_metadata([context.job_entry(setup.name, model_id=setup.model, setup=setup.to_dict())
                            for setup in setups], grade=args.grade, options=options)
    print(f"Running {len(setups)} setups on {len(tasks)} tasks; jobs in {root / 'jobs'}, "
          f"experiment metadata and Harbor logs in {context.experiment}", flush=True)

    def run_one(setup: Setup) -> Path:
        log = context.experiment / f"{context.job_name(setup.name)}.harbor.log" if len(setups) > 1 else None
        job_dir = run_setup(context, setup, options, log=log)
        require_completed_job(job_dir)
        return job_dir

    # One failed setup must not stop the others; report every failure at the end.
    failures = []
    with ThreadPoolExecutor(max_workers=len(setups)) as pool:
        futures = {setup.name: pool.submit(run_one, setup) for setup in setups}
        for name, future in futures.items():
            try:
                print(f"Finished {name}: {future.result()}", flush=True)
            except Exception as error:
                failures.append(f"{name} ({type(error).__name__}: {error})")
    if failures:
        raise RuntimeError("Setups that did not complete: " + "; ".join(failures))


def require_completed_job(path: Path) -> None:
    result = json.loads((path / "result.json").read_text())
    stats = result["stats"]
    if stats["n_errored_trials"] or stats["n_completed_trials"] != result["n_total_trials"]:
        raise RuntimeError(f"Incomplete Harbor job: {path}")


def add_regrade_parser(subparsers) -> None:
    parser = subparsers.add_parser("regrade", help="Regrade a saved Harbor job locally using current rubrics.")
    parser.add_argument("source", type=Path, help="Original Harbor job directory containing config.json and result.json.")
    parser.add_argument("--review", action="store_true", help="Use the review task catalog.")
    parser.add_argument("--num-workers", type=int, default=4)
    add_dataset_arguments(parser)
    parser.set_defaults(func=regrade_benchmark)


def regrade_benchmark(args: argparse.Namespace) -> None:
    from financial_audit_bench.benchmark.tasks import load_tasks

    root = Path.cwd()
    source = args.source.resolve()
    require_libreoffice()
    source_id = json.loads((source / "result.json").read_text())["id"]
    dataset_root = resolve_dataset(args.tasks_dir, revision=args.dataset_revision)
    tasks = load_tasks(dataset_root / ("review_tasks" if args.review else "tasks"))
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    name = f"{run_id}-regrade-{source_id[:8]}"
    output = root / "jobs" / name
    experiment = root / "experiments" / run_id
    experiment.mkdir(parents=True)
    (experiment / "run.json").write_text(json.dumps({
        "kind": "regrade", "run_id": run_id, "code": code_version(),
        "dataset_path": str(dataset_root),
        "source_job": {"path": str(source), "id": source_id},
        "jobs": [{"path": f"jobs/{name}"}],
        "task_ids": [task.short_name for task in tasks], "grading": "local",
    }, indent=2) + "\n")
    print(f"Regrading {source}; saving native Harbor results to {output}", flush=True)
    copy_job(source, output)
    grade_job(output, tasks, args.num_workers)
    require_completed_job(output)


def add_report_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "report", help="Summarize finished runs: pass rate, score, cost and runtime per setup.")
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Experiment directories (experiments/<run>) and/or Harbor job directories (jobs/<job>).")
    parser.add_argument("--output", type=Path,
                        help="Directory for report.md and report.json (default: the experiment directory "
                             "when given exactly one, otherwise reports/<timestamp>).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for bootstrap intervals (default 0).")
    parser.set_defaults(func=report_command)


def report_command(args: argparse.Namespace) -> None:
    from financial_audit_bench.benchmark.report import write_report

    output = args.output
    if output is None:
        single = args.paths[0] if len(args.paths) == 1 else None
        output = (single if single and (single / "run.json").is_file()
                  else Path("reports") / datetime.now(UTC).strftime("%Y%m%d-%H%M%S"))
    markdown, data = write_report(args.paths, output, seed=args.seed)
    print(markdown.read_text(encoding="utf-8"), end="")
    print(f"Wrote {markdown} and {data}", flush=True)


def add_compare_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "compare", help="Compare a before run with an after run on the tasks both ran.")
    parser.add_argument("before", type=Path, help="Experiment directory or Harbor job directory.")
    parser.add_argument("after", type=Path, help="Experiment directory or Harbor job directory.")
    parser.add_argument("--pair", action="append", dest="pairs", metavar="BEFORE=AFTER",
                        help="Pair setups by label when the two runs' labels differ; repeat for each pair.")
    parser.add_argument("--output", type=Path,
                        help="Directory for compare.md and compare.json (default: reports/compare-<timestamp>).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for bootstrap tests (default 0).")
    parser.add_argument("--holm", action="store_true",
                        help="Apply Holm's correction to p-values across the compared pairs.")
    parser.set_defaults(func=compare_command)


def compare_command(args: argparse.Namespace) -> None:
    from financial_audit_bench.benchmark.compare import write_comparison

    output = args.output or Path("reports") / ("compare-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S"))
    markdown, data = write_comparison(args.before, args.after, output, args.pairs, seed=args.seed,
                                      holm=args.holm)
    print(markdown.read_text(encoding="utf-8"), end="")
    print(f"Wrote {markdown} and {data}", flush=True)


def add_generate_synthetic_binder_parser(subparsers):
    synthetic_parser = subparsers.add_parser(
        "generate-synthetic-binder",
    )
    synthetic_parser.add_argument(
        "business_type", choices=sorted(SUPPORTED_BUSINESS_TYPES)
    )
    synthetic_parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        help="Output directory.",
    )
    synthetic_parser.add_argument("--seed", type=int, default=42)
    synthetic_parser.add_argument("--run-id")
    synthetic_parser.set_defaults(func=generate_synthetic_binder_command)


def generate_synthetic_binder_command(args: argparse.Namespace) -> None:
    from financial_audit_bench.synthetic_binders.fsm import run_synthetic_binder

    output_dir = args.output_dir or Path(DEFAULT_BINDERS_DIR) / args.business_type
    manifest = run_synthetic_binder(
        SyntheticBinderConfig(
            business_type=args.business_type,
            seed=args.seed,
            output_dir=output_dir,
            run_id=args.run_id,
        )
    )
    print(f"Generated synthetic binder {manifest['run_id']} at {output_dir}")


def main():
    # Reports print characters such as → that a Windows console code page can't encode;
    # replace them there rather than crash after the files are written.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    try:
        args.func(args)
    except ValueError as exc:
        parser.error(str(exc))


def entry_point() -> None:
    """The ``fab`` command. On Windows, re-run in Python's UTF-8 mode first: FAB and Harbor read
    the dataset's UTF-8 task files with the default encoding, which is cp1252 there and fails
    on characters such as curly quotes. The environment variable also reaches Harbor's process."""
    if sys.platform == "win32" and not sys.flags.utf8_mode:
        command = [sys.executable, "-m", "financial_audit_bench.cli", *sys.argv[1:]]
        raise SystemExit(subprocess.call(command, env={**os.environ, "PYTHONUTF8": "1"}))
    main()


if __name__ == "__main__":
    entry_point()
