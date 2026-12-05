import json

import pytest

from financial_audit_bench import cli
from financial_audit_bench.benchmark.report import (
    MISSING,
    audit_area,
    build_report,
    load_setups,
    render_markdown,
)

AREAS = ["accounts_payable", "accounts_receivable", "cash", "debt", "fixed_assets",
         "je_completeness", "je_risk_testing", "revenue"]


def at(seconds):
    return f"2026-11-27T00:{seconds // 60:02d}:{seconds % 60:02d}Z"


def write_trial(job, name, task, *, reward=None, cost=None, exception=None, agent_seconds=30, termination=None):
    """A Harbor trial result, valid for load_job_outcomes. 100s of Docker setup and a grading queue
    surround the agent, as in real jobs."""
    from harbor.models.trial.result import TrialResult

    trial = job / name
    trial.mkdir(parents=True)
    result = TrialResult.model_validate({
        "task_name": f"financial-audit-bench/{task}", "trial_name": name, "trial_uri": "file:///x",
        "task_id": {"path": "x"}, "task_checksum": "0", "config": {"task": {"path": "x"}},
        "agent_info": {"name": "agent", "version": "1"},
        "agent_result": {"cost_usd": cost,
                         **({"metadata": {"termination_reason": termination}} if termination else {})},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": None if not exception else {
            "exception_type": exception, "exception_message": "", "exception_traceback": "",
            "occurred_at": at(100)},
        "started_at": at(0), "finished_at": at(100 + (agent_seconds or 0) + 200),
        "agent_execution": None if agent_seconds is None else
            {"started_at": at(100), "finished_at": at(100 + agent_seconds)},
    })
    (trial / "result.json").write_text(result.model_dump_json())


def write_job(root, name, agent, *, attempts=1, total=None):
    job = root / "jobs" / name
    job.mkdir(parents=True)
    (job / "config.json").write_text(json.dumps({"agents": [agent], "n_attempts": attempts}))
    (job / "result.json").write_text(json.dumps({} if total is None else {"n_total_trials": total}))
    return job


def setup_record(name, agent):
    """run.json's record of a setup (Setup.to_dict), matching the Harbor agent config."""
    kwargs = agent.get("kwargs") or {}
    model_kwargs = kwargs.get("model_kwargs") or {}
    return {"name": name, "harness": "fab" if agent.get("import_path") else agent["name"],
            "model": agent["model_name"], "reasoning_effort": model_kwargs.get("reasoning_effort", "medium"),
            "temperature": model_kwargs.get("temperature"), "max_model_calls": kwargs.get("max_model_calls", 200),
            "harness_kwargs": {}}


def write_run(root, jobs, task_ids):
    run = root / "experiments/20261127-000000-000000"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"task_ids": task_ids, "jobs": jobs}))
    return run


CASH, DEBT, JE = "manufacturing_v1_01_cash", "manufacturing_v1_01_debt", "staffing_v1_02_je_risk_testing"


@pytest.fixture
def experiment(tmp_path):
    fab = write_job(tmp_path, "20261127-000000-000000-fab-haiku",
                    {"import_path": "financial_audit_bench.benchmark.agent:AuditAgent",
                     "model_name": "claude-haiku-5-5"}, total=3)
    write_trial(fab, "cash__1", CASH, reward=1.0, cost=0.02, agent_seconds=40)
    write_trial(fab, "debt__1", DEBT, reward=0.5, cost=0.04, agent_seconds=20)
    write_trial(fab, "je__1", JE, exception="RateLimitError", agent_seconds=None)

    free = write_job(tmp_path, "20261127-000000-000000-terminus-free",
                     {"name": "terminus-2", "model_name": "openrouter/x:free"}, attempts=3, total=9)
    for attempt, reward in enumerate([1.0, 0.0, None]):
        write_trial(free, f"cash__{attempt}", CASH, reward=reward, cost=0.0)
    write_trial(free, "debt__0", DEBT, exception="RuntimeError", reward=1.0, agent_seconds=2)
    # debt attempts 2-3 and all three je attempts never wrote a result.json.

    return write_run(tmp_path, [
        {"model_id": "claude-haiku-5-5", "path": f"jobs/{fab.name}"},
        {"model_id": "openrouter/x:free",
         "setup": setup_record("terminus-free", {"name": "terminus-2", "model_name": "openrouter/x:free"}),
         "path": f"jobs/{free.name}"},
    ], [CASH, DEBT, JE])


@pytest.mark.parametrize("binder", ["manufacturing_v1_01", "staffing_v1_02"])
@pytest.mark.parametrize("review", ["", "_review"])
def test_audit_area_comes_from_the_task_id(binder, review):
    assert [audit_area(f"{binder}_{area}{review}") for area in AREAS] == AREAS


def test_errors_count_as_failures_and_unknown_cost_stays_unknown(experiment):
    fab, free = build_report(load_setups([experiment]))["setups"]

    assert (fab["label"], fab["harness"], fab["model"]) == ("claude-haiku-5-5", "fab", "claude-haiku-5-5")
    assert (fab["tasks"], fab["trials"], fab["passed"], fab["errored"], fab["missing"]) == (3, 3, 1, 1, 0)
    assert fab["pass_rate"] == pytest.approx(1 / 3)  # the errored trial stays in the denominator
    assert fab["mean_score"] == pytest.approx(0.5)  # (1.0 + 0.5 + 0 for the error) / 3
    assert fab["mean_cost_usd"] == pytest.approx(0.03)  # the unpriced errored trial is not averaged in
    assert fab["priced_trials"] == 2
    assert fab["by_area"] == {"cash": 1.0, "debt": 0.0, "je_risk_testing": 0.0}


def test_runtime_is_agent_execution_of_trials_that_finished(experiment):
    fab, free = build_report(load_setups([experiment]))["setups"]
    assert fab["mean_agent_seconds"] == pytest.approx(30)  # (40 + 20) / 2; the errored trial is excluded
    # Wall time runs from trial start to the end of the agent (setup + agent, not grading);
    # the errored trial never ran its agent, so it has none.
    assert fab["mean_wall_seconds"] == pytest.approx((140 + 120) / 2)
    assert free["mean_agent_seconds"] == pytest.approx(30)  # the fast-crashing errored trial is excluded


def test_missing_trials_count_as_errored_with_their_task(experiment):
    free = build_report(load_setups([experiment]))["setups"][1]
    assert (free["trials"], free["missing"], free["errored"], free["ungraded"]) == (9, 5, 6, 1)
    assert free["pass_rate"] == pytest.approx(1 / 8)  # 1 pass over 9 trials minus 1 ungraded
    assert free["mean_score"] == pytest.approx(1.0 / 8)  # the errored debt trial scores 0 despite reward 1.0
    assert free["grid"][JE] == {"passed": 0, "errored": 3, "ungraded": 0, "hit_call_limit": 0, "attempts": 3}
    assert free["grid"][CASH] == {"passed": 1, "errored": 0, "ungraded": 1, "hit_call_limit": 0, "attempts": 3}


def test_job_listed_in_run_json_but_absent_is_all_missing(tmp_path):
    run = write_run(tmp_path, [{"model_id": "m", "path": "jobs/never-started"}], [CASH, DEBT])
    [setup] = build_report(load_setups([run]))["setups"]
    assert (setup["trials"], setup["missing"], setup["pass_rate"]) == (2, 2, 0.0)


def test_bare_job_dir_counts_missing_trials_from_its_total(tmp_path):
    job = write_job(tmp_path, "20261127-000000-000000-nop", {"name": "nop"}, total=3)
    write_trial(job, "cash__1", CASH, reward=1.0)
    [setup] = build_report(load_setups([job]))["setups"]
    assert (setup["trials"], setup["missing"], setup["tasks"]) == (3, 2, 1)
    assert setup["pass_rate"] == pytest.approx(1 / 3)
    assert [t["exception"] for t in setup["trial_results"]].count(MISSING) == 2


def test_different_task_sets_are_flagged_and_compared_on_common_tasks(experiment, tmp_path):
    other = write_job(tmp_path, "20261127-000000-000001-cash-only", {"name": "nop"}, total=1)
    write_trial(other, "cash__1", CASH, reward=0.0)
    report = build_report(load_setups([experiment, other]))
    assert report["tasks_differ"] and report["common_tasks"] == [CASH]
    fab = report["setups"][0]
    assert fab["pass_rate_common"] == 1.0 and fab["tasks_not_in_common"] == [DEBT, JE]
    markdown = render_markdown(report)
    assert f"Setups ran different tasks; compare the common-task pass rate (1 tasks). " \
           f"Not run by every setup: {DEBT}, {JE}" in markdown
    assert "terminus-free: 1 ungraded trials are left out" in markdown


def test_markdown_shows_attempt_counts_and_unknown_cost(experiment, tmp_path):
    markdown = render_markdown(build_report(load_setups([experiment])))
    assert f"| {CASH} | pass | 1/3, 1 ungraded |" in markdown
    assert f"| {JE} | error | 0/3, 3 errored |" in markdown
    assert "$0.0300 (2/3 priced)" in markdown

    unpriced = write_job(tmp_path, "20261127-000000-000009-nop", {"name": "nop"}, total=1)
    write_trial(unpriced, "cash__1", CASH, reward=0.0)
    assert ("| nop | nop | nop | 1 | 1 | 0 | 0 | 0 | not recorded | 0.0% (95% CI 0–79%) | 0.0% (95% CI 0–79%) "
            "| 0.0% (CI not estimable: 1 task, all scored 0%) | unknown |") in render_markdown(
        build_report(load_setups([unpriced])))


def test_same_setup_in_two_runs_gets_distinct_labels(tmp_path):
    jobs = []
    for run_id in ("20261127-000000-000001", "20261127-000000-000002"):
        job = write_job(tmp_path, f"{run_id}-fab-haiku", {"name": "nop"})
        write_trial(job, "cash__1", CASH, reward=1.0)
        jobs.append(job)
    labels = [setup.label for setup in load_setups(jobs)]
    assert labels == ["fab-haiku (20261127-000000-000001)", "fab-haiku (20261127-000000-000002)"]


def test_report_command_writes_json_with_schema_inputs_and_definitions(experiment, monkeypatch, capsys):
    monkeypatch.chdir(experiment.parents[1])
    monkeypatch.setattr("sys.argv", ["fab", "report", str(experiment)])
    cli.main()
    assert (experiment / "report.md").read_text().startswith("# FAB comparison report")
    data = json.loads((experiment / "report.json").read_text())
    assert data["schema_version"] == 1 and data["inputs"] == [str(experiment)]
    assert {"pass", "score", "errored", "missing", "ungraded"} <= data["definitions"].keys()
    assert len(data["setups"]) == 2
    assert "Wrote" in capsys.readouterr().out


def test_report_rejects_paths_that_are_not_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["fab", "report", str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main()


def test_pass_rate_ci_is_wilson_over_tasks_with_one_attempt(experiment):
    from financial_audit_bench.benchmark.stats import wilson_interval
    fab = build_report(load_setups([experiment]))["setups"][0]
    ci = fab["pass_rate_ci"]
    assert ci["method"] == "wilson" and ci["n_tasks"] == 3 and ci["estimate"] == pytest.approx(1 / 3)
    assert (ci["low"], ci["high"]) == pytest.approx(wilson_interval(1, 3))
    assert fab["by_area_ci"]["cash"]["method"] == "wilson"
    assert fab["mean_score_ci"]["method"] == "task_bootstrap"
    assert fab["mean_score_ci"]["low"] <= 0.5 <= fab["mean_score_ci"]["high"]


def test_pass_rate_ci_bootstraps_tasks_with_several_attempts(experiment):
    report = build_report(load_setups([experiment]), seed=7)
    free = report["setups"][1]
    ci = free["pass_rate_ci"]
    # 3 tasks: cash 1 of 2 graded, debt 0 of 3 (1 errored + 2 missing), je 0 of 3 missing.
    assert ci["method"] == "task_bootstrap" and ci["n_tasks"] == 3
    assert ci["estimate"] == pytest.approx((0.5 + 0 + 0) / 3)
    assert 0 <= ci["low"] <= ci["estimate"] <= ci["high"] <= 0.5
    assert report["stats"] == {"confidence": 0.95, "resampling_unit": "task", "seed": 7,
                               "bootstrap_reps": 10000}
    assert build_report(load_setups([experiment]), seed=7)["setups"][1]["pass_rate_ci"] == ci


def test_all_zero_tasks_with_attempts_fall_back_to_wilson_not_a_zero_width_interval(tmp_path):
    from financial_audit_bench.benchmark.stats import wilson_interval
    job = write_job(tmp_path, "20261127-000000-000000-zeros", {"name": "nop"}, attempts=3, total=135)
    for task in range(45):
        for attempt in range(3):
            write_trial(job, f"t{task}__{attempt}", f"manufacturing_v1_01_t{task:02d}", reward=0.0)
    setup = build_report(load_setups([job]))["setups"][0]
    ci = setup["pass_rate_ci"]
    assert ci["method"] == "wilson_tasks_fallback" and ci["n_tasks"] == 45
    assert (ci["low"], ci["high"]) == pytest.approx(wilson_interval(0, 45))
    assert ci["high"] == pytest.approx(0.0787, abs=1e-4)
    score = setup["mean_score_ci"]
    assert score["low"] is None and score["reason"] == "45 tasks, all scored 0%"


def test_bootstrap_intervals_on_few_tasks_are_flagged(experiment):
    report = build_report(load_setups([experiment]))
    fab = report["setups"][0]
    assert fab["mean_score_ci"]["approximate"] and fab["mean_score_ci"]["n_tasks"] == 3
    markdown = render_markdown(report)
    assert "†)" in markdown and "†: few tasks (under 10), so this bootstrap interval is approximate." in markdown


def test_trials_that_hit_the_call_limit_are_counted_and_marked(tmp_path):
    job = write_job(tmp_path, "20261127-000000-000000-fab-haiku",
                    {"import_path": "financial_audit_bench.benchmark.agent:AuditAgent", "model_name": "m"},
                    attempts=3, total=6)
    for attempt, (reward, reason) in enumerate([(0.0, "max_model_calls"), (0.0, "max_model_calls"),
                                                (0.8, "max_model_calls")]):
        write_trial(job, f"revenue__{attempt}", "manufacturing_v1_01_revenue", reward=reward, termination=reason)
    write_trial(job, "cash__0", CASH, reward=1.0, termination="completed")
    write_trial(job, "cash__1", CASH, reward=1.0)  # harness did not say why it stopped
    write_trial(job, "cash__2", CASH, exception="RateLimitError", termination="error")
    report = build_report(load_setups([job]))
    setup = report["setups"][0]
    assert (setup["hit_call_limit"], setup["termination_recorded"]) == (3, 5)
    assert setup["grid"]["manufacturing_v1_01_revenue"]["hit_call_limit"] == 3
    assert [t["hit_call_limit"] for t in setup["trial_results"] if t["task"] == CASH] == [False, None, False]
    markdown = render_markdown(report)
    assert "| manufacturing_v1_01_revenue | 0/3, 3 hit call limit |" in markdown
    assert "| 3 (5 of 6 recorded) |" in markdown
    assert "3 of 6 trials stopped at the model-call limit" in markdown


def test_single_attempt_cell_marks_the_call_limit(tmp_path):
    job = write_job(tmp_path, "20261127-000000-000000-fab-haiku", {"name": "nop"}, total=1)
    write_trial(job, "cash__0", CASH, reward=0.5, termination="max_model_calls")
    assert f"| {CASH} | fail (hit call limit) |" in render_markdown(build_report(load_setups([job])))


def test_terminus_max_turns_counts_as_hitting_the_limit(tmp_path):
    job = write_job(tmp_path, "20261127-000000-000000-terminus",
                    {"import_path": "financial_audit_bench.benchmark.harnesses:AuditTerminus2", "model_name": "m"},
                    total=1)
    write_trial(job, "cash__0", CASH, reward=0.5, termination="max_turns")
    [setup] = load_setups([job])
    assert setup.trials[0].hit_limit is True
