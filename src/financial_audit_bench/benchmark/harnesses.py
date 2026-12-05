"""Shared contract: how a harness name becomes a Harbor agent config.

A harness builder takes a ``Setup`` and returns the dict that goes into
Harbor's ``JobConfig.agents`` list (``{"name": ...}`` for a built-in Harbor
agent, or ``{"import_path": ...}`` for one of ours). Everything else about a
run (tasks, grading, job layout) is shared, so harnesses compare fairly.

To add another Harbor agent, see docs/adding-a-harbor-agent.md. Keep the
builder signature ``Setup -> dict``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from financial_audit_bench.benchmark.setups import Setup
from financial_audit_bench.llms import routed_litellm_model

AgentConfig = dict[str, Any]
HarnessBuilder = Callable[[Setup], AgentConfig]

HARNESSES: dict[str, HarnessBuilder] = {}


def register_harness(name: str) -> Callable[[HarnessBuilder], HarnessBuilder]:
    def decorator(builder: HarnessBuilder) -> HarnessBuilder:
        if name in HARNESSES:
            raise ValueError(f"Harness already registered: {name}")
        HARNESSES[name] = builder
        return builder
    return decorator


def require_harness(name: str) -> HarnessBuilder:
    try:
        return HARNESSES[name]
    except KeyError:
        raise ValueError(f"Unknown harness {name!r}; choose from: {', '.join(sorted(HARNESSES))}") from None


def agent_config(setup: Setup) -> AgentConfig:
    """Harbor agent config for ``setup``."""
    return require_harness(setup.harness)(setup)


@register_harness("fab")
def fab_agent(setup: Setup) -> AgentConfig:
    """FAB's built-in audit agent (benchmark/agent.py + prompts.txt)."""
    return {
        "import_path": "financial_audit_bench.benchmark.agent:AuditAgent",
        "model_name": setup.model,
        "kwargs": {"max_model_calls": setup.max_model_calls,
                   "model_kwargs": setup.model_kwargs, **setup.harness_kwargs},
    }


@register_harness("terminus-2")
def terminus_2_agent(setup: Setup) -> AgentConfig:
    """Harbor's general-purpose Terminus-2 agent, given FAB's audit notes (benchmark/terminus.py).

    tmux is baked into every task image (build.add_tmux) because the sandbox has no
    network for Terminus-2 to install it. Terminal recording is off by default for the
    same reason (it would try to install asciinema); harness_kwargs can override any
    Terminus-2 option, e.g. ``{ record_terminal_session = true }``.
    """
    kwargs: dict[str, Any] = {"max_turns": setup.max_model_calls,
                              "reasoning_effort": setup.reasoning_effort,
                              "record_terminal_session": False,
                              "suppress_max_turns_warning": True}
    if setup.temperature is not None:
        kwargs["temperature"] = setup.temperature
    return {
        "import_path": "financial_audit_bench.benchmark.terminus:AuditTerminus2",
        "model_name": routed_litellm_model(setup.model),
        "kwargs": {**kwargs, **setup.harness_kwargs},
    }
