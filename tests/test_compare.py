import json

import pytest

from financial_audit_bench import cli
from financial_audit_bench.benchmark.compare import build_comparison, render_markdown
from tests.test_report import setup_record, write_job, write_trial

FAB = {"import_path": "financial_audit_bench.benchmark.agent:AuditAgent", "model_name": "claude-haiku-5-5",
       "kwargs": {"max_model_calls": 200, "model_kwargs": {"reasoning_effort": "medium"}}}
TASKS = [f"manufacturing_v1_01_{area}" for area in
         ("cash", "debt", "revenue", "fixed_assets", "accounts_payable", "je_completeness")]


def run(root, run_id, outcomes, *, label="fab-haiku", agent=FAB, attempts=1, cost=0.01):
    """outcomes: {task: [reward or "error" or None per attempt]}; writes an experiment and returns its dir."""
    job = write_job(root, f"{run_id}-{label}", agent, attempts=attempts,
                    total=sum(len(values) for values in outcomes.values()))
    for task, values in outcomes.items():
        for attempt, value in enumerate(values):
            if value == "error":
                write_trial(job, f"{task}__{attempt}", task, exception="AgentTimeoutError")
            else:
                write_trial(job, f"{task}__{attempt}", task, reward=value, cost=cost)
    experiment = root / "experiments" / run_id
    experiment.mkdir(parents=True)
    (experiment / "run.json").write_text(json.dumps({
        "task_ids": list(outcomes), "dataset_path": "/hf/snapshots/rev1",
        "jobs": [{"model_id": agent["model_name"], "setup": setup_record(label, agent),
                  "path": f"jobs/{job.name}"}]}))
    return experiment


def test_single_attempt_flips_separate_crashes_from_wrong_answers(tmp_path):
    cash, debt, revenue, fixed, payable, je = TASKS
    before = run(tmp_path, "20261127-000000-000001",
                 {cash: [0.0], debt: [1.0], revenue: ["error"], fixed: [1.0], payable: ["error"], je: [1.0]})
    after = run(tmp_path, "20261127-000000-000002",
                {cash: [1.0], debt: [0.5], revenue: [1.0], fixed: ["error"], payable: [0.0],
                 "staffing_v1_02_cash": [1.0]})
    [pair] = build_comparison(before, after)["pairs"]

    assert pair["flips"] == {"fail_to_pass": [cash], "pass_to_fail": [debt], "errored_to_pass": [revenue],
                             "pass_to_errored": [fixed], "errored_to_fail": [payable], "fail_to_errored": []}
    assert pair["moved"] == []
    assert pair["common_tasks"] == sorted([cash, debt, revenue, fixed, payable])
    assert (pair["only_before"], pair["only_after"]) == ([je], ["staffing_v1_02_cash"])
    # Pass rate is over the 5 common tasks only: before passes debt and fixed; after cash and revenue.
    assert pair["summary"]["pass_rate"] == {"before": 0.4, "after": 0.4, "change": 0.0}
    assert pair["drift"] == {}
    row = next(row for row in pair["tasks"] if row["task"] == revenue)
    assert row["before"] == {"attempts": 1, "graded": 1, "passed": 0, "failed": 0, "errored": 1, "hit_call_limit": 0,
                             "pass_fraction": 0.0}

    markdown = render_markdown(build_comparison(before, after))
    assert f"**Pass → errored (crash)** (1): {fixed}" in markdown
    assert f"**Errored → fail (no longer crashes, still wrong)** (1): {payable}" in markdown
    assert f"Left out, only in before: {je}" in markdown


def test_several_attempts_list_pass_fraction_changes_largest_first(tmp_path):
    cash, debt, revenue = TASKS[:3]
    before = run(tmp_path, "20261127-000000-000001",
                 {cash: [0.0, 0.0, 1.0], debt: [1.0, 1.0, 1.0], revenue: [0.0, 0.0, None]}, attempts=3)
    after = run(tmp_path, "20261127-000000-000002",
                {cash: [1.0, 1.0, 1.0], debt: [1.0, 1.0, 0.0], revenue: [0.0, 0.0, 0.0]}, attempts=3)
    [pair] = build_comparison(before, after)["pairs"]
    assert all(not tasks for tasks in pair["flips"].values())
    assert [(m["task"], round(m["change"], 3)) for m in pair["moved"]] == [(cash, 0.667), (debt, -0.333)]
    revenue_row = next(row for row in pair["tasks"] if row["task"] == revenue)
    assert revenue_row["before"]["graded"] == 2  # the ungraded attempt is left out of the fraction
    assert "| " + cash + " | 33% | 100% | +67 pts |" in render_markdown(build_comparison(before, after))


def test_cost_change_needs_cost_on_both_sides_and_drift_is_flagged(tmp_path):
    other = {**FAB, "model_name": "claude-sonnet-5-5",
             "kwargs": {"max_model_calls": 50, "model_kwargs": {"reasoning_effort": "high"}}}
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [1.0]}, cost=None)
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]}, agent=other)
    [pair] = build_comparison(before, after)["pairs"]
    assert pair["summary"]["mean_cost_usd"] == {"before": None, "after": 0.01, "change": None,
                                                 "tasks_priced_both": 0,
                                                 "before_priced": {"priced": 0, "trials": 1},
                                                 "after_priced": {"priced": 1, "trials": 1}}
    assert pair["drift"] == {"model": {"before": "claude-haiku-5-5", "after": "claude-sonnet-5-5"},
                             "reasoning_effort": {"before": "medium", "after": "high"},
                             "max_model_calls": {"before": 200, "after": 50}}
    markdown = render_markdown(build_comparison(before, after))
    assert "| Cost / trial | unknown | $0.0100 | unknown |" in markdown
    assert "> **Warning:** model differs (claude-haiku-5-5 → claude-sonnet-5-5)" in markdown


def test_pairing_needs_matching_labels_or_explicit_pairs(tmp_path):
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [0.0]}, label="old")
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]}, label="new")
    with pytest.raises(ValueError, match="would be a guess"):
        build_comparison(before, after)
    with pytest.raises(ValueError, match="BEFORE=AFTER"):
        build_comparison(before, after, ["old=missing"])
    [pair] = build_comparison(before, after, ["old=new"])["pairs"]
    assert pair["flips"]["fail_to_pass"] == [TASKS[0]]


def test_compare_command_writes_markdown_and_json(tmp_path, monkeypatch, capsys):
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [0.0]})
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]})
    monkeypatch.setattr("sys.argv", ["fab", "compare", str(before), str(after), "--output", str(tmp_path / "out")])
    cli.main()
    data = json.loads((tmp_path / "out/compare.json").read_text())
    assert data["schema_version"] == 1 and data["inputs"] == {"before": str(before), "after": str(after)}
    assert data["pairs"][0]["tasks"][0]["after"]["passed"] == 1
    assert "Fail → pass" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["fab", "compare", str(before), str(tmp_path / "nowhere")])
    with pytest.raises(SystemExit):
        cli.main()


def test_one_unpriced_crash_does_not_hide_cost(tmp_path):
    cash, debt, revenue = TASKS[:3]
    before = run(tmp_path, "20261127-000000-000001", {cash: [1.0], debt: ["error"], revenue: [0.0]}, cost=0.02)
    after = run(tmp_path, "20261127-000000-000002", {cash: [1.0], debt: [1.0], revenue: [0.0]}, cost=0.05)
    [pair] = build_comparison(before, after)["pairs"]
    cost = pair["summary"]["mean_cost_usd"]
    assert cost["before"] == pytest.approx(0.02) and cost["before_priced"] == {"priced": 2, "trials": 3}
    assert cost["after"] == pytest.approx(0.05) and cost["after_priced"] == {"priced": 3, "trials": 3}
    # The change uses only cash and revenue, priced on both sides; debt's crash had no cost.
    assert cost["change"] == pytest.approx(0.03) and cost["tasks_priced_both"] == 2
    markdown = render_markdown(build_comparison(before, after))
    assert ("| Cost / trial | $0.0200 (2/3 priced) | $0.0500 | +$0.0300 (2 tasks priced on both sides) |"
            in markdown)
    assert "Compared on 3 common tasks." in markdown


def test_single_attempt_pass_rate_uses_exact_mcnemar_with_errors_as_not_pass(tmp_path):
    tasks = [f"manufacturing_v1_01_t{i:02d}" for i in range(20)]
    # 7 tasks go to pass (one of them from errored), 1 goes back; 12 do not change.
    before = {t: ["error" if i == 0 else 0.0] for i, t in enumerate(tasks[:7])}
    before |= {tasks[7]: [1.0]} | {t: [1.0 if i % 2 else 0.0] for i, t in enumerate(tasks[8:])}
    after = {t: [1.0] for t in tasks[:7]} | {tasks[7]: [0.0]} | {t: before[t] for t in tasks[8:]}
    comparison = build_comparison(run(tmp_path, "20261127-000000-000001", before),
                                  run(tmp_path, "20261127-000000-000002", after))
    test = comparison["pairs"][0]["significance"]["pass_rate"]
    assert (test["method"], test["better"], test["worse"], test["n_tasks"]) == ("exact_mcnemar", 7, 1, 20)
    assert test["p"] == pytest.approx(2 * (1 + 8) / 256)  # exact binomial, 1 of 8 discordant
    assert test["estimate"] == pytest.approx(6 / 20) and test["low"] > 0
    assert test["verdict"] == "not distinguishable from noise at this sample size"  # p = 0.0703
    sens = comparison["pairs"][0]["significance"]["sensitivity"]
    assert sens == {"n_tasks": 20, "points_per_task": 5.0, "discordant": 8, "min_net_flips_at_observed": 8,
                    "min_one_way_flips": 6}
    markdown = render_markdown(comparison)
    assert "exact McNemar p = 0.0703 on 8 discordant tasks (7 to pass, 1 to not-pass): " \
           "**not distinguishable from noise at this sample size**" in markdown
    assert "a net of at least 8 flips (40.0 pts) would be needed for p < 0.05" in markdown
    assert "no change" not in markdown.lower()


def test_clear_change_is_likely_real_and_seeded(tmp_path):
    tasks = [f"manufacturing_v1_01_t{i:02d}" for i in range(12)]
    before = run(tmp_path, "20261127-000000-000001", {t: [0.0] for t in tasks})
    after = run(tmp_path, "20261127-000000-000002", {t: [1.0] for t in tasks[:10]} | {t: [0.0] for t in tasks[10:]})
    comparison = build_comparison(before, after, seed=3)
    sig = comparison["pairs"][0]["significance"]
    assert sig["pass_rate"]["p"] == pytest.approx(2 / 1024) and sig["pass_rate"]["verdict"] == "likely real"
    assert sig["mean_score"]["verdict"] == "likely real"
    assert comparison["stats"]["seed"] == 3 and comparison["stats"]["bootstrap_reps"] == 10000
    assert build_comparison(before, after, seed=3)["pairs"][0]["significance"] == sig


def test_several_attempts_use_sign_test_with_bootstrap_interval(tmp_path):
    cash, debt, revenue = TASKS[:3]
    before = run(tmp_path, "20261127-000000-000001",
                 {cash: [0.0, 0.0, 1.0], debt: [1.0, 1.0, 1.0], revenue: [0.0, 0.0, 0.0]}, attempts=3)
    after = run(tmp_path, "20261127-000000-000002",
                {cash: [1.0, 1.0, 1.0], debt: [1.0, 1.0, 0.0], revenue: [0.0, 0.0, 0.0]}, attempts=3)
    test = build_comparison(before, after)["pairs"][0]["significance"]["pass_rate"]
    assert test["method"] == "sign_test" and test["n_tasks"] == 3
    assert (test["better"], test["worse"], test["ties"], test["p"]) == (1, 1, 1, 1.0)
    assert test["estimate"] == pytest.approx((2 / 3 - 1 / 3) / 3)
    assert test["low"] < 0 < test["high"] and test["verdict"] != "likely real"


def test_several_pairs_note_uncorrected_p_values_unless_holm(tmp_path):
    def two_setups(run_id, rewards):
        experiment = tmp_path / "experiments" / run_id
        experiment.mkdir(parents=True)
        entries = []
        for label, reward in zip(("a", "b"), rewards, strict=True):
            job = write_job(tmp_path, f"{run_id}-{label}", FAB, total=6)
            for task in TASKS:
                write_trial(job, f"{task}__0", task, reward=reward)
            entries.append({"model_id": "m", "setup": setup_record(label, FAB), "path": f"jobs/{job.name}"})
        (experiment / "run.json").write_text(json.dumps({"task_ids": TASKS, "jobs": entries}))
        return experiment

    before = two_setups("20261127-000000-000001", [0.0, 0.0])
    after = two_setups("20261127-000000-000002", [1.0, 0.0])
    assert "p-values are not corrected for multiple comparisons" in render_markdown(build_comparison(before, after))
    corrected = build_comparison(before, after, holm=True)
    tests = [pair["significance"]["pass_rate"] for pair in corrected["pairs"]]
    assert [round(t["p_holm"], 4) for t in tests] == [round(min(1, 2 * 2 / 64), 4), 1.0]
    assert "not corrected" not in render_markdown(corrected)


def test_too_few_tasks_says_no_result_can_be_significant(tmp_path):
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [0.0]})
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]})
    markdown = render_markdown(build_comparison(before, after))
    assert ("only 1 task, and any significant pass-rate change needs at least 6 tasks flipping the same way, "
            "so no result on this task set can reach p < 0.05") in markdown


def test_three_tasks_all_improving_are_not_called_real(tmp_path):
    cash, debt, revenue = TASKS[:3]
    before = run(tmp_path, "20261127-000000-000001", {t: [0.0, 0.0, 0.0] for t in (cash, debt, revenue)},
                 attempts=3)
    after = run(tmp_path, "20261127-000000-000002", {t: [1.0, 1.0, 1.0] for t in (cash, debt, revenue)},
                attempts=3)
    comparison = build_comparison(before, after)
    sig = comparison["pairs"][0]["significance"]
    for test in (sig["pass_rate"], sig["mean_score"]):
        assert test["method"] == "sign_test" and test["p"] == pytest.approx(0.25)  # exact: 2 / 2**3
        assert test["verdict"] == "not distinguishable from noise at this sample size"
        assert test["low"] is None and test["reason"] == "3 tasks, every one changed by +100.0 pts"
    assert "(CI not estimable: 3 tasks, every one changed by +100.0 pts)" in render_markdown(comparison)


def with_code(tmp_path, before_code, after_code):
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [0.0]})
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]})
    for experiment, code in ((before, before_code), (after, after_code)):
        record = json.loads((experiment / "run.json").read_text())
        (experiment / "run.json").write_text(json.dumps({**record, "code": code}))
    return build_comparison(before, after)


CLEAN = {"git_commit": "a" * 40, "git_dirty": False, "dirty_diff_sha256": None, "prompt_sha256": "p1",
         "agent_sha256": "x", "deps": {"harbor": "0.22.0", "litellm": "1.100.0"}}


def test_same_commit_and_clean_says_no_code_change(tmp_path):
    comparison = with_code(tmp_path, CLEAN, CLEAN)
    markdown = render_markdown(comparison)
    assert "No FAB code change (same commit aaaaaaa, no uncommitted changes)." in markdown
    assert comparison["pairs"][0]["code"]["deps_changed"] == {}


def test_different_commits_list_changed_parts_or_say_elsewhere(tmp_path):
    prompt = {**CLEAN, "git_commit": "b" * 40, "prompt_sha256": "p2"}
    markdown = render_markdown(with_code(tmp_path, CLEAN, prompt))
    assert "FAB code changed (commits aaaaaaa → bbbbbbb): agent prompt (benchmark/prompts.txt)." in markdown

    elsewhere = {**CLEAN, "git_commit": "c" * 40, "deps": {"harbor": "0.23.0", "litellm": "1.100.0"}}
    comparison = with_code(tmp_path / "second", CLEAN, elsewhere)
    markdown = render_markdown(comparison)
    assert "FAB code changed (commits aaaaaaa → ccccccc): code outside the agent prompt and agent code." in markdown
    assert comparison["pairs"][0]["code"]["deps_changed"] == {"harbor": {"before": "0.22.0", "after": "0.23.0"}}
    assert "harbor differs (0.22.0 → 0.23.0)" in markdown


def test_dirty_runs_are_flagged_and_their_diffs_compared(tmp_path):
    dirty = {**CLEAN, "git_dirty": True, "dirty_diff_sha256": "d1", "prompt_sha256": "p2"}
    comparison = with_code(tmp_path, {**dirty, "dirty_diff_sha256": "d0", "prompt_sha256": "p1"}, dirty)
    code = comparison["pairs"][0]["code"]
    assert code["dirty"] == ["before", "after"] and code["dirty_diffs_match"] is False
    markdown = render_markdown(comparison)
    assert "Same commit aaaaaaa; uncommitted changes differ in the agent prompt (benchmark/prompts.txt)." in markdown
    assert "The after run had uncommitted changes to FAB's code" in markdown
    assert "Both runs' uncommitted changes are different" in markdown


def test_all_null_or_missing_code_versions_are_not_recorded(tmp_path):
    empty = {"git_commit": None, "git_dirty": None, "dirty_diff_sha256": None, "prompt_sha256": None,
             "agent_sha256": None, "deps": {"harbor": None}}
    markdown = render_markdown(with_code(tmp_path, empty, empty))
    assert "did not record its FAB code version" in markdown
    assert "No FAB code change" not in markdown and "Changed under test" not in markdown


def test_compare_warns_when_runs_did_not_record_their_code(tmp_path):
    before = run(tmp_path, "20261127-000000-000001", {TASKS[0]: [0.0]})
    after = run(tmp_path, "20261127-000000-000002", {TASKS[0]: [1.0]})
    markdown = render_markdown(build_comparison(before, after))
    assert "did not record its FAB code version" in markdown and "Changed under test" not in markdown


def test_compare_lists_tasks_whose_call_limit_hits_changed(tmp_path):
    cash, debt = TASKS[:2]

    def limited(run_id, limits):
        job = write_job(tmp_path, f"{run_id}-fab-haiku", FAB, attempts=3, total=6)
        for task, hits in limits.items():
            for attempt in range(3):
                write_trial(job, f"{task}__{attempt}", task, reward=0.5,
                            termination="max_model_calls" if attempt < hits else "completed")
        experiment = tmp_path / "experiments" / run_id
        experiment.mkdir(parents=True)
        (experiment / "run.json").write_text(json.dumps({"task_ids": [cash, debt], "jobs": [
            {"model_id": "m", "setup": "fab-haiku", "path": f"jobs/{job.name}"}]}))
        return experiment

    comparison = build_comparison(limited("20261127-000000-000001", {cash: 0, debt: 3}),
                                  limited("20261127-000000-000002", {cash: 0, debt: 1}))
    assert comparison["pairs"][0]["call_limit_changed"] == [{"task": debt, "before": "3/3", "after": "1/3"}]
    assert f"| {debt} | 3/3 | 1/3 |" in render_markdown(comparison)
