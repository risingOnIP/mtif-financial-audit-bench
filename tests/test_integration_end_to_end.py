"""End to end with real Docker, Harbor and grading, and a scripted model instead of an API.

Both harnesses run the cash task through `fab run-setups`, write the one automatic answer, and
must score exactly 1.0; `fab report` and `fab compare` then run on the result. Needs Docker,
LibreOffice and the dataset, so it is left out of the default run: `pytest -m integration`.
"""

import json
import shutil
import subprocess

import pytest

from financial_audit_bench import cli
from financial_audit_bench.benchmark.compare import build_comparison
from financial_audit_bench.benchmark.outcomes import load_job_outcomes
from financial_audit_bench.benchmark.report import build_report, load_setups
from tests.fake_llm import serve

pytestmark = pytest.mark.integration


def _docker_running() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.fixture
def fake_model(monkeypatch):
    if not _docker_running():
        pytest.skip("Docker is not running")
    if shutil.which("soffice") is None:
        pytest.skip("LibreOffice (soffice) is not installed")
    server, base_url = serve()
    monkeypatch.setenv("OPENAI_API_KEY", "not-used")  # LiteLLM requires a key for openai/ models
    monkeypatch.setenv("FAB_AUTOMATIC_ONLY", "1")  # no judge: the fake model can't grade
    yield base_url
    server.shutdown()


def test_both_harnesses_run_grade_and_report_end_to_end(fake_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    setups = "\n".join(f'''
[[setup]]
name = "{name}"
harness = "{harness}"
model = "openai/fake-model"
max_model_calls = 5
harness_kwargs = {{ api_base = "{fake_model}" }}
''' for name, harness in (("fab", "fab"), ("terminus", "terminus-2")))
    (tmp_path / "setups.toml").write_text(setups)
    monkeypatch.setattr("sys.argv", ["fab", "run-setups", "setups.toml",
                                     "--task", "manufacturing_v1_01_cash", "--grade", "--num-workers", "1"])
    cli.main()

    [experiment] = (tmp_path / "experiments").iterdir()
    run = json.loads((experiment / "run.json").read_text())
    for job in run["jobs"]:
        [outcome] = load_job_outcomes(tmp_path / job["path"])
        assert (outcome.error, outcome.score, outcome.passed) == (None, 1.0, True), job["setup"]["name"]
        assert outcome.termination_reason == "completed"

    report = build_report(load_setups([experiment]))
    assert [(s["label"], s["pass_rate"], s["hit_call_limit"]) for s in report["setups"]] == [
        ("fab", 1.0, 0), ("terminus", 1.0, 0)]
    [pair] = build_comparison(experiment, experiment, ["fab=terminus"])["pairs"]
    assert pair["common_tasks"] == ["manufacturing_v1_01_cash"]
    assert not any(pair["flips"].values())
