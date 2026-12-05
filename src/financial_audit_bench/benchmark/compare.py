"""Compare a before run with an after run, task by task, on the tasks both ran."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from financial_audit_bench.benchmark.report import (
    DEFINITIONS as REPORT_DEFINITIONS,
    MISSING,
    SetupResult,
    Trial,
    _mean,
    load_setups,
    pass_rate,
)
from financial_audit_bench.benchmark.stats import (
    ALPHA,
    DEFAULT_REPS,
    FEW_TASKS,
    holm_adjust,
    min_one_way_flips,
    min_significant_net_flips,
    paired_task_bootstrap,
    sign_test,
)

LIKELY_REAL = "likely real"
NOISE = "not distinguishable from noise at this sample size"

SCHEMA_VERSION = 1
DEFINITIONS = {
    **{key: REPORT_DEFINITIONS[key] for key in ("pass", "score", "errored", "missing", "ungraded", "cost")},
    "common_tasks": "Tasks both setups of a pair have results for; every number here uses only these.",
    "cost_change": "Mean per-task cost change over the common tasks priced on both sides.",
    "pass_fraction": "Per task: passes / graded attempts (ungraded attempts left out).",
    "flip": ("One attempt per task on both sides and the outcome changed. fail<->pass is a wrong "
             "answer becoming right (or back); changes to or from errored involve a crash and are "
             "reported separately."),
    "call_limit": "Tasks whose share of attempts that hit the model-call limit changed between the runs.",
    "moved": "Several attempts on either side and the task's pass fraction changed.",
    "significance": ("p-values come from exact tests over tasks: McNemar on the pass/not-pass flips when "
                     "both sides have one attempt per task (errored counts as not-pass), otherwise a sign "
                     "test on each task's direction of change (ties dropped). Intervals come from a paired "
                     "bootstrap over tasks and are not used for the verdict. 'likely real' means p < 0.05; "
                     "anything else is 'not distinguishable from noise at this sample size', which is not "
                     "evidence that nothing changed."),
    "sensitivity": "The smallest net flip count (to pass minus to not-pass) that would reach p < 0.05.",
    "drift": ("A recorded setting that differs between the paired setups besides the change under test. "
              "dataset is the Hugging Face revision (the dataset directory name for --tasks-dir runs)."),
}
DRIFT_KEYS = ("model", "harness", "reasoning_effort", "temperature", "max_model_calls", "n_attempts", "dataset")


def pair_setups(before: list[SetupResult], after: list[SetupResult], pairs: list[str] | None) -> list[tuple[SetupResult, SetupResult]]:
    """Pair by label, or by explicit before=after labels. Never guess."""
    by_before = {setup.label: setup for setup in before}
    by_after = {setup.label: setup for setup in after}
    if pairs:
        matched = []
        for pair in pairs:
            left, sep, right = pair.partition("=")
            if not sep or left not in by_before or right not in by_after:
                raise ValueError(f"--pair {pair!r} must be BEFORE=AFTER using setup labels; "
                                 f"before has {sorted(by_before)}, after has {sorted(by_after)}")
            matched.append((by_before[left], by_after[right]))
        return matched
    if by_before.keys() != by_after.keys():
        raise ValueError("Setup labels differ between the runs, so pairing them would be a guess. "
                         f"Before: {sorted(by_before)}; after: {sorted(by_after)}. "
                         "Pass --pair BEFORE=AFTER for each pair to compare.")
    return [(by_before[label], by_after[label]) for label in by_before]


def task_outcomes(trials: list[Trial]) -> dict:
    graded = [trial for trial in trials if trial.outcome != "ungraded"]
    passed = sum(trial.outcome == "pass" for trial in graded)
    return {"attempts": len(trials), "graded": len(graded), "passed": passed,
            "failed": sum(trial.outcome == "fail" for trial in graded),
            "errored": sum(trial.outcome == "errored" for trial in graded),
            "hit_call_limit": sum(trial.hit_limit is True for trial in trials),
            "pass_fraction": passed / len(graded) if graded else None}


def _single_outcome(outcome: dict) -> str | None:
    if outcome["attempts"] != 1 or outcome["graded"] != 1:
        return None
    return "pass" if outcome["passed"] else "errored" if outcome["errored"] else "fail"


def _side(trials: list[Trial]) -> dict:
    finished = [trial for trial in trials if trial.outcome != "errored"]
    return {"pass_rate": pass_rate(trials),
            "mean_score": _mean([trial.score for trial in trials if trial.outcome != "ungraded"]),
            "mean_agent_seconds": _mean([trial.agent_seconds for trial in finished]),
            # Same rule as fab report: average over priced trials; crashes often have no cost.
            "mean_cost_usd": _mean([trial.cost_usd for trial in trials])}


def _cost_change(by_task: dict, common: list[str]) -> tuple[float | None, int]:
    """Mean per-task cost change over tasks priced on both sides, so unpriced trials don't skew it."""
    changes = []
    for task in common:
        before, after = (_mean([t.cost_usd for t in by_task[task][side]]) for side in ("before", "after"))
        if before is not None and after is not None:
            changes.append(after - before)
    return _mean(changes), len(changes)


def _graded(trials: list[Trial]) -> list[Trial]:
    return [trial for trial in trials if trial.outcome != "ungraded"]


def _interval(before: list[float], after: list[float], seed: int, reps: int) -> dict:
    """Paired task-bootstrap CI for the mean change; not estimable when it has no spread."""
    boot = paired_task_bootstrap(before, after, reps=reps, seed=seed)
    n = len(before)
    if n < 2 or boot["low"] == boot["high"]:
        changes = {round(a - b, 9) for b, a in zip(before, after, strict=True)}
        reason = (f"{n} task{'' if n == 1 else 's'}, every one changed by {_pts(changes.pop())} pts"
                  if len(changes) == 1 else f"only {n} task{'' if n == 1 else 's'}")
        return {"estimate": boot["estimate"], "low": None, "high": None, "reason": reason, "approximate": False}
    return {**boot, "approximate": n < FEW_TASKS}


def significance(by_task: dict, common: list[str], seed: int, reps: int) -> dict:
    """Exact sign tests over tasks for p-values (McNemar when one pass/fail attempt per task);
    paired task bootstrap for intervals only."""
    rows = [(_graded(by_task[task]["before"]), _graded(by_task[task]["after"])) for task in common]
    rows = [row for row in rows if row[0] and row[1]]
    n = len(rows)
    single = bool(rows) and all(len(b) == 1 and len(a) == 1 for b, a in rows)

    def tested(before: list[float], after: list[float], method: str) -> dict | None:
        if not rows:
            return None
        sign = sign_test(before, after)
        return {**_interval(before, after, seed, reps), "p": sign["p"], "method": method, "n_tasks": n,
                "better": sign["better"], "worse": sign["worse"], "ties": sign["ties"]}

    before = [sum(t.outcome == "pass" for t in b) / len(b) for b, _ in rows]
    after = [sum(t.outcome == "pass" for t in a) / len(a) for _, a in rows]
    pass_test = tested(before, after, "exact_mcnemar" if single else "sign_test")
    score_test = tested([fmean(t.score for t in b) for b, _ in rows], [fmean(t.score for t in a) for _, a in rows],
                        "sign_test")

    discordant = pass_test["better"] + pass_test["worse"] if pass_test and single else None
    sensitivity = {
        "n_tasks": n, "points_per_task": 100 / n if n else None, "discordant": discordant,
        "min_net_flips_at_observed": None if discordant is None else min_significant_net_flips(discordant),
        "min_one_way_flips": min_one_way_flips(),
    }
    return {"pass_rate": pass_test, "mean_score": score_test, "sensitivity": sensitivity}


CODE_PARTS = {"prompt_sha256": "agent prompt (benchmark/prompts.txt)", "agent_sha256": "agent code (benchmark/agent.py)"}


def _usable(code: dict) -> bool:
    return bool(code.get("git_commit") or (code.get("prompt_sha256") and code.get("agent_sha256")))


def code_changes(before: SetupResult, after: SetupResult) -> dict:
    """What changed in FAB's code and dependencies between the runs, from what each run recorded."""
    old, new = before.code or {}, after.code or {}
    recorded = _usable(old) and _usable(new)
    commits = {"before": old.get("git_commit"), "after": new.get("git_commit")}
    dirty = [side for side, code in (("before", old), ("after", new)) if code.get("git_dirty")]
    deps_old, deps_new = old.get("deps") or {}, new.get("deps") or {}
    return {
        "recorded": recorded,
        "commits": commits,
        "same_commit": bool(commits["before"]) and commits["before"] == commits["after"],
        "changed": [label for key, label in CODE_PARTS.items()
                    if recorded and old.get(key) and new.get(key) and old[key] != new[key]],
        "dirty": dirty,
        # Whether two dirty runs carried the same uncommitted edits (None when not both dirty).
        "dirty_diffs_match": (old.get("dirty_diff_sha256") == new.get("dirty_diff_sha256")
                              if len(dirty) == 2 else None),
        "deps_changed": {name: {"before": deps_old[name], "after": deps_new[name]}
                         for name in sorted(deps_old.keys() & deps_new.keys())
                         if deps_old[name] is not None and deps_new[name] is not None
                         and deps_old[name] != deps_new[name]},
    }


def code_summary(code: dict) -> str | None:
    """One line on the change under test; None when the runs did not record usable versions."""
    if not code["recorded"]:
        return None
    short = {side: (commit or "?")[:7] for side, commit in code["commits"].items()}
    parts = " and ".join(code["changed"])
    if code["same_commit"] and not code["dirty"]:
        return f"No FAB code change (same commit {short['before']}, no uncommitted changes)."
    if code["same_commit"]:
        return (f"Same commit {short['before']}; " +
                (f"uncommitted changes differ in the {parts}." if parts
                 else "the agent prompt and agent code match, but see the uncommitted-changes warning."))
    if code["commits"]["before"] and code["commits"]["after"]:
        what = parts or "code outside the agent prompt and agent code"
        return f"FAB code changed (commits {short['before']} → {short['after']}): {what}."
    return (f"Changed under test: {parts} (no commit recorded)." if parts
            else "Agent prompt and agent code unchanged (no commit recorded).")


def compare_pair(before: SetupResult, after: SetupResult, seed: int = 0, reps: int = DEFAULT_REPS) -> dict:
    by_task = {}
    for side, setup in (("before", before), ("after", after)):
        for trial in setup.trials:
            if trial.task:
                by_task.setdefault(trial.task, {"before": [], "after": []})[side].append(trial)
    common = sorted(task for task, sides in by_task.items() if sides["before"] and sides["after"])
    tasks = [{"task": task, "before": task_outcomes(by_task[task]["before"]),
              "after": task_outcomes(by_task[task]["after"])} for task in common]

    flips = {"fail_to_pass": [], "pass_to_fail": [], "errored_to_pass": [], "pass_to_errored": [],
             "errored_to_fail": [], "fail_to_errored": []}
    moved = []
    for row in tasks:
        old, new = _single_outcome(row["before"]), _single_outcome(row["after"])
        if old and new:
            key = f"{old}_to_{new}"
            if key in flips:
                flips[key].append(row["task"])
            continue
        b, a = row["before"]["pass_fraction"], row["after"]["pass_fraction"]
        if b is not None and a is not None and a != b:
            moved.append({"task": row["task"], "before": b, "after": a, "change": a - b})
    moved.sort(key=lambda item: (-abs(item["change"]), item["task"]))
    # Tasks that started or stopped running out of budget: a change in pass rate there may be the cap.
    limit_changed = [{"task": row["task"],
                      "before": f"{row['before']['hit_call_limit']}/{row['before']['attempts']}",
                      "after": f"{row['after']['hit_call_limit']}/{row['after']['attempts']}"}
                     for row in tasks
                     if row["before"]["hit_call_limit"] / row["before"]["attempts"]
                     != row["after"]["hit_call_limit"] / row["after"]["attempts"]]

    sides = {}
    for name, setup in (("before", before), ("after", after)):
        sides[name] = _side([trial for trial in setup.trials if trial.task in set(common)])
    summary = {metric: {"before": sides["before"][metric], "after": sides["after"][metric],
                        "change": None if None in (sides["before"][metric], sides["after"][metric])
                        else sides["after"][metric] - sides["before"][metric]}
               for metric in sides["before"]}
    summary["mean_cost_usd"]["change"], summary["mean_cost_usd"]["tasks_priced_both"] = _cost_change(by_task, common)
    for name, setup in (("before", before), ("after", after)):
        trials = [trial for trial in setup.trials if trial.task in set(common)]
        summary["mean_cost_usd"][f"{name}_priced"] = {"priced": sum(t.cost_usd is not None for t in trials),
                                                      "trials": len(trials)}
    drift = {key: {"before": before.settings.get(key), "after": after.settings.get(key)}
             for key in DRIFT_KEYS
             if before.settings.get(key) is not None and after.settings.get(key) is not None
             and before.settings.get(key) != after.settings.get(key)}
    return {
        "before": {"label": before.label, "job": before.job, "settings": before.settings},
        "after": {"label": after.label, "job": after.job, "settings": after.settings},
        "drift": drift,
        "code": code_changes(before, after),
        "common_tasks": common,
        "only_before": sorted(t for t, s in by_task.items() if s["before"] and not s["after"]),
        "only_after": sorted(t for t, s in by_task.items() if s["after"] and not s["before"]),
        # Missing trials of a bare job dir have no task, so they cannot be compared.
        "unassigned_missing": {name: sum(t.task is None and t.exception == MISSING for t in setup.trials)
                               for name, setup in (("before", before), ("after", after))},
        "summary": summary,
        "flips": flips,
        "moved": moved,
        "call_limit_changed": limit_changed,
        "significance": significance(by_task, common, seed, reps),
        # Paired per-task outcomes the tests above use.
        "tasks": tasks,
    }


def build_comparison(before: Path, after: Path, pairs: list[str] | None = None, *, seed: int = 0,
                     reps: int = DEFAULT_REPS, holm: bool = False) -> dict:
    matched = pair_setups(load_setups([before]), load_setups([after]), pairs)
    compared = [compare_pair(b, a, seed, reps) for b, a in matched]
    for metric in ("pass_rate", "mean_score"):
        tests = [pair["significance"][metric] for pair in compared if pair["significance"][metric]]
        adjusted = holm_adjust([test["p"] for test in tests]) if holm else [test["p"] for test in tests]
        for test, p in zip(tests, adjusted, strict=True):
            if holm:
                test["p_holm"] = p
            test["verdict"] = LIKELY_REAL if p < ALPHA else NOISE
    return {"schema_version": SCHEMA_VERSION, "inputs": {"before": str(before), "after": str(after)},
            "definitions": DEFINITIONS,
            "stats": {"confidence": 0.95, "alpha": ALPHA, "resampling_unit": "task", "seed": seed,
                      "bootstrap_reps": reps, "holm": holm,
                      "corrected_for_multiple_comparisons": holm or len(compared) < 2},
            "pairs": compared}


def warnings(pair: dict) -> list[str]:
    notes = []
    code = pair["code"]
    if not code["recorded"]:
        notes.append("A run did not record its FAB code version, so what changed under test cannot be checked.")
    for side in code["dirty"]:
        notes.append(f"The {side} run had uncommitted changes to FAB's code, so its commit does not fully "
                     "describe the code that ran.")
    if code["dirty_diffs_match"] is not None:
        notes.append("Both runs' uncommitted changes are " +
                     ("identical." if code["dirty_diffs_match"] else "different, so the code differed between them."))
    for name, values in code["deps_changed"].items():
        notes.append(f"{name} differs ({values['before']} → {values['after']}); dependency changes can change "
                     "agent behaviour.")
    for key, values in pair["drift"].items():
        notes.append(f"{key} differs ({values['before']} → {values['after']}), so a change here may come "
                     "from that, not only the change under test.")
    for side in ("before", "after"):
        if pair[f"only_{side}"]:
            notes.append(f"Left out, only in {side}: " + ", ".join(pair[f"only_{side}"]))
        if pair["unassigned_missing"][side]:
            notes.append(f"{pair['unassigned_missing'][side]} missing trials in {side} have no known task "
                         "and are left out.")
    if not pair["common_tasks"]:
        notes.append("No tasks in common; nothing to compare.")
    return notes


def _fmt(metric: str, value: float | None, change: bool = False) -> str:
    if value is None:
        return "unknown" if metric == "mean_cost_usd" else "—"
    sign = ("+" if value > 0 else "-" if value < 0 else "") if change else ""
    if metric in ("pass_rate", "mean_score"):
        return f"{sign}{abs(value) * 100:.1f}{' pts' if change else '%'}"
    if metric == "mean_agent_seconds":
        return f"{sign}{abs(value):.0f}s"
    return f"{sign}${abs(value):.4f}"


LABELS = {"pass_rate": "Pass rate", "mean_score": "Mean score",
          "mean_agent_seconds": "Agent runtime / trial", "mean_cost_usd": "Cost / trial"}


def _pts(value: float) -> str:
    return f"{value * 100:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")


def _p(test: dict) -> str:
    text = f"p = {test['p']:.3g}"
    return text + (f" (Holm-adjusted {test['p_holm']:.3g})" if "p_holm" in test else "")


def _change(test: dict) -> str:
    if test["low"] is None:
        return f"{_pts(test['estimate'])} pts (CI not estimable: {test['reason']})"
    dagger = "†" if test["approximate"] else ""
    return f"{_pts(test['estimate'])} pts (95% CI {_pts(test['low'])} to {_pts(test['high'])} pts{dagger})"


def _significance_lines(sig: dict) -> list[str]:
    lines = []
    test = sig["pass_rate"]
    if test:
        if test["method"] == "exact_mcnemar":
            how = (f"exact McNemar {_p(test)} on {test['better'] + test['worse']} discordant tasks "
                   f"({test['better']} to pass, {test['worse']} to not-pass)")
        else:
            how = (f"exact sign test {_p(test)} on {test['better'] + test['worse']} tasks whose pass rate "
                   f"changed ({test['better']} up, {test['worse']} down)")
        lines.append(f"- Pass rate: {_change(test)}, {how}: **{test['verdict']}**.")
    test = sig["mean_score"]
    if test:
        lines.append(f"- Mean score: {_change(test)}, exact sign test {_p(test)} on "
                     f"{test['better'] + test['worse']} tasks whose score changed ({test['better']} up, "
                     f"{test['worse']} down): **{test['verdict']}**.")
    if any(t and t["approximate"] and t["low"] is not None for t in (sig["pass_rate"], sig["mean_score"])):
        lines.append(f"- †: few tasks (under {FEW_TASKS}), so the bootstrap interval is approximate.")
    sens = sig["sensitivity"]
    if sens["n_tasks"]:
        one_way = sens["min_one_way_flips"]
        if sens["n_tasks"] < one_way:
            lines.append(f"- Sensitivity: only {sens['n_tasks']} task{'' if sens['n_tasks'] == 1 else 's'}, and "
                         f"any significant pass-rate change needs at least {one_way} tasks flipping the same "
                         "way, so no result on this task set can reach p < 0.05.")
            return lines
        line = f"- Sensitivity: {sens['n_tasks']} tasks, so one task is {sens['points_per_task']:.1f} pts. "
        if sens["discordant"] is not None:
            needed = sens["min_net_flips_at_observed"]
            line += (f"With {sens['discordant']} discordant tasks, " +
                     (f"a net of at least {needed} flips ({needed * sens['points_per_task']:.1f} pts) would be "
                      "needed for p < 0.05. " if needed is not None else "no split of them would reach p < 0.05. "))
        line += (f"Any significant pass-rate change needs at least {one_way} tasks flipping the same way "
                 f"with none flipping back ({one_way * sens['points_per_task']:.1f} pts).")
        lines.append(line)
    return lines or ["- No tasks graded on both sides; nothing to test."]


def render_markdown(comparison: dict) -> str:
    lines = ["# FAB run comparison", "",
             f"Before: `{comparison['inputs']['before']}`  ", f"After: `{comparison['inputs']['after']}`"]
    if not comparison["stats"]["corrected_for_multiple_comparisons"]:
        lines += ["", f"> **Note:** {len(comparison['pairs'])} pairs are tested; p-values are not corrected "
                  "for multiple comparisons. Pass --holm to apply Holm's correction."]
    for pair in comparison["pairs"]:
        title = pair["before"]["label"] if pair["before"]["label"] == pair["after"]["label"] \
            else f"{pair['before']['label']} → {pair['after']['label']}"
        lines += ["", f"## {title}", "", f"Compared on {len(pair['common_tasks'])} common task{'' if len(pair['common_tasks']) == 1 else 's'}.", ""]
        lines += [f"> **Warning:** {note}" for note in warnings(pair)]
        summary = code_summary(pair["code"])
        if summary:
            lines += ["", summary]
        lines += ["", "| Metric | Before | After | Change |", "|---|---|---|---|"]
        for metric, label in LABELS.items():
            values = pair["summary"][metric]
            cells = [_fmt(metric, values["before"]), _fmt(metric, values["after"]),
                     _fmt(metric, values["change"], change=True)]
            if metric == "mean_cost_usd":
                for index, side in enumerate(("before", "after")):
                    priced = values[f"{side}_priced"]
                    if values[side] is not None and priced["priced"] != priced["trials"]:
                        cells[index] += f" ({priced['priced']}/{priced['trials']} priced)"
                if values["change"] is not None:
                    cells[2] += f" ({values['tasks_priced_both']} tasks priced on both sides)"
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "**Is the change real?**", "", *_significance_lines(pair["significance"])]
        for key, heading in (("pass_to_fail", "Pass → fail"), ("fail_to_pass", "Fail → pass"),
                             ("pass_to_errored", "Pass → errored (crash)"),
                             ("errored_to_pass", "Errored → pass (crash fixed)"),
                             ("fail_to_errored", "Fail → errored (now crashes)"),
                             ("errored_to_fail", "Errored → fail (no longer crashes, still wrong)")):
            if pair["flips"][key]:
                lines += ["", f"**{heading}** ({len(pair['flips'][key])}): " + ", ".join(pair["flips"][key])]
        if pair["moved"]:
            lines += ["", "**Pass fraction moved** (largest first):", "",
                      "| Task | Before | After | Change |", "|---|---|---|---|"]
            lines += [f"| {m['task']} | {m['before']:.0%} | {m['after']:.0%} | {m['change'] * 100:+.0f} pts |"
                      for m in pair["moved"]]
        if pair["call_limit_changed"]:
            lines += ["", "**Hit the model-call limit, changed** (a pass-rate change here may be the budget):", "",
                      "| Task | Before | After |", "|---|---|---|"]
            lines += [f"| {c['task']} | {c['before']} | {c['after']} |" for c in pair["call_limit_changed"]]
        if not any(pair["flips"].values()) and not pair["moved"] and pair["common_tasks"]:
            lines += ["", "No task changed outcome."]
    lines += ["", "## Definitions", "", *(f"- **{name}**: {text}" for name, text in DEFINITIONS.items())]
    return "\n".join(lines) + "\n"


def write_comparison(before: Path, after: Path, output: Path, pairs: list[str] | None = None, *,
                     seed: int = 0, holm: bool = False) -> tuple[Path, Path]:
    comparison = build_comparison(before, after, pairs, seed=seed, holm=holm)
    output.mkdir(parents=True, exist_ok=True)
    markdown, data = output / "compare.md", output / "compare.json"
    markdown.write_text(render_markdown(comparison), encoding="utf-8")
    data.write_text(json.dumps(comparison, indent=2) + "\n")
    return markdown, data
