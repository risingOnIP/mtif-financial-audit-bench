"""Workstream 1: the terminus-2 harness runs the same tasks with the same audit notes."""

import asyncio

import pytest
from harbor.agents.factory import AgentFactory
from harbor.models.agent.context import AgentContext
from harbor.agents.terminus_2 import Terminus2
from harbor.models.trial.config import AgentConfig

from financial_audit_bench.benchmark import harnesses, terminus
from financial_audit_bench.benchmark.agent import load_prompt
from financial_audit_bench.benchmark.build import (
    INSTALL_TMUX,
    INSTALL_TMUX_PINNED,
    SNAPSHOT_SOURCES,
    add_tmux,
    pin_apt_snapshot,
)
from financial_audit_bench.benchmark.setups import Setup


def test_terminus_2_config_maps_the_setup():
    setup = Setup(harness="terminus-2", model="deepseek/deepseek-v4.1-flash", reasoning_effort="high",
                  temperature=0.5, max_model_calls=30)
    assert harnesses.agent_config(setup) == {
        "import_path": "financial_audit_bench.benchmark.terminus:AuditTerminus2",
        # Bare model names route through OpenRouter, as they do for FAB's agent.
        "model_name": "openrouter/deepseek/deepseek-v4.1-flash",
        "kwargs": {"max_turns": 30, "reasoning_effort": "high", "temperature": 0.5,
                   "record_terminal_session": False, "suppress_max_turns_warning": True},
    }


def test_harness_kwargs_override_terminus_2_defaults():
    setup = Setup(harness="terminus-2", model="claude-opus-5-5",
                  harness_kwargs={"record_terminal_session": True, "parser_name": "xml"})
    kwargs = harnesses.agent_config(setup)["kwargs"]
    assert kwargs["record_terminal_session"] is True
    assert kwargs["parser_name"] == "xml"
    assert "temperature" not in kwargs


def test_harbor_builds_the_terminus_2_agent_from_the_config(tmp_path):
    config = harnesses.agent_config(Setup(harness="terminus-2", model="claude-opus-5-5"))
    agent = AgentFactory.create_agent_from_config(AgentConfig.model_validate(config), logs_dir=tmp_path)
    assert isinstance(agent, terminus.AuditTerminus2)
    assert agent.name() == "terminus-2"


def test_both_harnesses_get_the_same_audit_notes():
    system, notes = load_prompt("system"), load_prompt("audit_notes")
    for section in ("role", "notes", "tools"):
        assert load_prompt(section) in system
        assert load_prompt(section) in notes
    # FAB's completion signal belongs to FAB's harness; Terminus-2 has its own.
    assert "TASK_FINISHED" not in notes


# SHA-256 of FAB's agent system prompt as released upstream (modus-audit main 80cd97c, where
# prompts.txt had a single "system" section). Published FAB results used this exact prompt.
RELEASED_SYSTEM_PROMPT_SHA256 = "2f7d7bb899dcd553cb5a825a15af1426a9387bea61b90b96e03fc08fcdba2266"


def test_fab_system_prompt_is_byte_identical_to_the_released_one():
    """Splitting prompts.txt into shared sections must not change what FAB's agent sees, or its
    results stop being comparable with the published ones. Update the hash only for an intended
    prompt change, and say so in the PR."""
    import hashlib

    assert hashlib.sha256(load_prompt("system").encode()).hexdigest() == RELEASED_SYSTEM_PROMPT_SHA256


def test_audit_terminus_2_prepends_the_audit_notes(monkeypatch):
    seen = {}

    async def fake_run(self, instruction, environment, context):
        seen["instruction"] = instruction

    monkeypatch.setattr(Terminus2, "run", fake_run)
    agent = object.__new__(terminus.AuditTerminus2)
    agent._n_episodes, agent._max_episodes = 1, 10
    asyncio.run(agent.run("Complete the cash workpaper.", None, None))
    assert seen["instruction"].startswith(load_prompt("audit_notes"))
    assert seen["instruction"].endswith("# Task\n\nComplete the cash workpaper.")


@pytest.mark.parametrize("episodes,outcome,reason", [
    (3, None, "completed"),
    (10, None, "max_turns"),
    (2, RuntimeError("model call failed"), "error"),
    (2, asyncio.CancelledError(), "cancelled"),
])
def test_audit_terminus_2_records_why_it_stopped(monkeypatch, episodes, outcome, reason):
    async def fake_run(self, instruction, environment, context):
        self._n_episodes = episodes
        context.metadata = {"n_episodes": episodes}  # Terminus-2 replaces metadata at the end
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(Terminus2, "run", fake_run)
    agent = object.__new__(terminus.AuditTerminus2)
    agent._n_episodes, agent._max_episodes = 0, 10
    context = AgentContext()
    if outcome is None:
        asyncio.run(agent.run("task", None, context))
    else:
        with pytest.raises(type(outcome)):
            asyncio.run(agent.run("task", None, context))
    assert context.metadata == {"n_episodes": episodes, "termination_reason": reason}


def test_tmux_is_installed_after_the_snapshot_pin_at_the_snapshot_version(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM python:3.12-slim\nARG LIBREOFFICE_CALC_VERSION=1\nRUN apt-get update\n")
    pin_apt_snapshot(dockerfile)
    assert add_tmux(dockerfile) == "tmux=3.5a-3"
    assert add_tmux(dockerfile) == "tmux=3.5a-3"  # idempotent
    lines = dockerfile.read_text().splitlines()
    assert lines[2] == SNAPSHOT_SOURCES
    assert lines[3] == INSTALL_TMUX_PINNED and "tmux=3.5a-3" in INSTALL_TMUX_PINNED
    assert lines.count(INSTALL_TMUX_PINNED) == 1


def test_tmux_is_installed_in_the_final_stage_without_a_pin(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM python:3.12 AS build\nRUN true\nFROM python:3.12-slim\nWORKDIR /workspace\n")
    assert add_tmux(dockerfile) == "tmux"  # no snapshot, so no version to pin
    assert dockerfile.read_text().splitlines()[3] == INSTALL_TMUX
