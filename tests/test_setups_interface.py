"""Contract tests for the shared setup / harness / outcome interface (serialize branch)."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from financial_audit_bench.benchmark import harnesses
from financial_audit_bench.benchmark.outcomes import (
    load_job_outcomes,
    read_setup,
    write_setup,
)
from financial_audit_bench.benchmark.setups import Setup, load_setups


def test_setup_file_round_trips_and_names_are_job_safe(tmp_path):
    path = tmp_path / "setups.toml"
    path.write_text('''
[[setup]]
model = "claude-opus-5-5"

[[setup]]
name = "terminus deepseek"
harness = "terminus-2"
model = "openrouter/deepseek/deepseek-v4.1-flash"
reasoning_effort = "high"
temperature = 0.5
harness_kwargs = { max_turns = 50 }
''')
    first, second = load_setups(path)
    assert first.name == "fab-claude-opus-5-5" and first.harness == "fab"
    assert second.name == "terminus-deepseek"
    assert second.model_kwargs == {"reasoning_effort": "high", "temperature": 0.5}
    assert Setup.from_dict(second.to_dict()) == second


@pytest.mark.parametrize("body,message", [
    ("", "No [[setup]]"),
    ('[[setup]]\nmodel = "m"\nharness = "nope"\n', "Unknown harness"),
    ('[[setup]]\nmodel = "m"\ncolour = "red"\n', "Unknown setup keys"),
    ('[[setup]]\nmodel = "m"\n[[setup]]\nmodel = "m"\n', "Duplicate setup names"),
])
def test_bad_setup_files_are_rejected(tmp_path, body, message):
    path = tmp_path / "setups.toml"
    path.write_text(body)
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_setups(path)


def test_fab_harness_matches_the_original_agent_config():
    setup = Setup(model="gpt-test", reasoning_effort="high", temperature=1.0, max_model_calls=7)
    assert harnesses.agent_config(setup) == {
        "import_path": "financial_audit_bench.benchmark.agent:AuditAgent",
        "model_name": "gpt-test",
        "kwargs": {"max_model_calls": 7,
                   "model_kwargs": {"reasoning_effort": "high", "temperature": 1.0}},
    }


def test_terminus_2_is_registered():
    config = harnesses.agent_config(Setup(harness="terminus-2", model="m"))
    assert config["import_path"] == "financial_audit_bench.benchmark.terminus:AuditTerminus2"


def test_outcomes_read_back_score_cost_runtime_and_setup(tmp_path):
    from harbor.models.trial.result import TrialResult

    job = tmp_path / "20261123-run-fab-gpt-test"
    start = datetime(2026, 11, 23, tzinfo=UTC)
    for name, reward, cost in [("cash__a", 1.0, 0.25), ("debt__b", 0.5, None)]:
        trial = TrialResult.model_validate({
            "task_name": f"local/{name.split('__')[0]}", "trial_name": name,
            "trial_uri": "file:///x", "task_id": {"path": "x"}, "task_checksum": "0",
            "config": {"task": {"path": "x"}},
            "agent_info": {"name": "financial-audit", "version": "1.0.0"},
            "agent_result": {"cost_usd": cost},
            "verifier_result": {"rewards": {"reward": reward}},
            "agent_execution": {"started_at": start.isoformat(),
                                "finished_at": (start + timedelta(seconds=90)).isoformat()},
        })
        (job / name).mkdir(parents=True)
        (job / name / "result.json").write_text(trial.model_dump_json())
    setup = Setup(model="gpt-test")
    write_setup(job, setup)
    assert read_setup(job) == setup
    cash, debt = load_job_outcomes(job)
    assert (cash.setup, cash.task_id, cash.passed, cash.cost_usd, cash.runtime_sec) == \
        ("fab-gpt-test", "cash", True, 0.25, 90.0)
    assert (debt.task_id, debt.score, debt.passed, debt.cost_usd) == ("debt", 0.5, False, None)
    assert json.loads(json.dumps(cash.to_dict()))["job"] == job.name


def test_outcomes_read_back_why_the_agent_stopped_and_wall_time(tmp_path):
    from harbor.models.trial.result import TrialResult

    job = tmp_path / "20261123-run-fab-gpt-test"
    start = datetime(2026, 11, 23, tzinfo=UTC)
    for name, reason in [("cash__a", "max_model_calls"), ("debt__b", None)]:
        trial = TrialResult.model_validate({
            "task_name": f"local/{name.split('__')[0]}", "trial_name": name,
            "trial_uri": "file:///x", "task_id": {"path": "x"}, "task_checksum": "0",
            "config": {"task": {"path": "x"}},
            "agent_info": {"name": "financial-audit", "version": "1.0.0"},
            "agent_result": {"metadata": {"termination_reason": reason} if reason else None},
            "verifier_result": {"rewards": {"reward": 0.5}},
            "started_at": start.isoformat(), "finished_at": (start + timedelta(seconds=300)).isoformat(),
            "agent_execution": {"started_at": (start + timedelta(seconds=100)).isoformat(),
                                "finished_at": (start + timedelta(seconds=140)).isoformat()},
        })
        (job / name).mkdir(parents=True)
        (job / name / "result.json").write_text(trial.model_dump_json())
    write_setup(job, Setup(model="gpt-test"))
    limited, other = load_job_outcomes(job)
    assert (limited.termination_reason, limited.runtime_sec, limited.wall_sec) == ("max_model_calls", 40.0, 140.0)  # setup + agent, not grading
    assert other.termination_reason is None  # harnesses that don't say why they stopped


def test_wall_time_is_unchanged_by_a_later_regrade(tmp_path):
    from harbor.models.trial.result import TrialResult

    job = tmp_path / "20261205-regrade-fab-gpt-test"
    start = datetime(2026, 11, 23, tzinfo=UTC)
    trial = TrialResult.model_validate({
        "task_name": "local/cash", "trial_name": "cash__a",
        "trial_uri": "file:///x", "task_id": {"path": "x"}, "task_checksum": "0",
        "config": {"task": {"path": "x"}},
        "agent_info": {"name": "financial-audit", "version": "1.0.0"},
        "verifier_result": {"rewards": {"reward": 1.0}},
        # fab regrade keeps the original start but sets finished_at to when it graded, days later.
        "started_at": start.isoformat(), "finished_at": (start + timedelta(days=12)).isoformat(),
        "agent_execution": {"started_at": (start + timedelta(seconds=60)).isoformat(),
                            "finished_at": (start + timedelta(seconds=600)).isoformat()},
    })
    (job / "cash__a").mkdir(parents=True)
    (job / "cash__a" / "result.json").write_text(trial.model_dump_json())
    write_setup(job, Setup(model="gpt-test"))
    [outcome] = load_job_outcomes(job)
    assert (outcome.runtime_sec, outcome.wall_sec) == (540.0, 600.0)
