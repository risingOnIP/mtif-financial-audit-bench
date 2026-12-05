# Adding a Harbor agent as a FAB harness

FAB runs every harness on the same tasks, the same task image and the same grader. A
harness only decides which agent drives the model. Harbor ships about 40 agents
(`harbor.models.agent.name.AgentName`); this guide adds one of them, using
`terminus-2` as the worked example.

## 1. Register a builder

In `src/financial_audit_bench/benchmark/harnesses.py`, add a function that turns a
`Setup` into a Harbor agent config, and register it under the name people will pass to
`--harness` or put in a setup file:

```python
@register_harness("my-agent")
def my_agent(setup: Setup) -> AgentConfig:
    return {
        "import_path": "financial_audit_bench.benchmark.my_agent:AuditMyAgent",  # or {"name": "<AgentName>"}
        "model_name": routed_litellm_model(setup.model),
        "kwargs": {"max_turns": setup.max_model_calls, **setup.harness_kwargs},
    }
```

- Keep the signature `Setup -> dict`; Workstreams 2 and 3 depend on it.
- Map the shared `Setup` fields (`max_model_calls`, `reasoning_effort`, `temperature`)
  onto the agent's own option names. Look them up in the agent's `__init__` in
  `.venv/lib/python3.13/site-packages/harbor/agents/`.
- Pass `setup.harness_kwargs` last, so a setup file can override any default.
- Use `routed_litellm_model` so bare model names go through OpenRouter, as they do for
  FAB's agent.

## 2. Give it the same audit notes

FAB's agent gets its auditor instructions from `benchmark/prompts.txt`. Another agent
only sees the task instruction unless you pass the notes too, which would make the
comparison unfair. Subclass the agent and prepend them, as `benchmark/terminus.py` does:

```python
from financial_audit_bench.benchmark.terminus import audit_instruction

class AuditMyAgent(MyHarborAgent):
    async def run(self, instruction, environment, context):
        await super().run(audit_instruction(instruction), environment, context)
```

The audit notes come from the `audit_notes` section of `prompts.txt`. It is built from
the same `role`, `notes` and `tools` sections as FAB's own system prompt, so edit those
sections, not a copy, when the guidance changes.

## 3. Make sure it can run in the sandbox

Task containers have **no network at run time**. Agents that install tools when they
start (Terminus-2 installs tmux and asciinema) will fail or stall there.

- Install what the agent needs when the image is built, in `benchmark/build.py`
  (see `add_tmux`), pinned to the dataset's Debian snapshot where there is one. The prepared
  tasks' `.fab-harbor.json` lists the additions under `image_additions`. Every harness then
  gets the same image.
- Turn off optional features that download things (for Terminus-2,
  `record_terminal_session = False`).
- Agents that install themselves into the container (Harbor's "installed" agents, such
  as Claude Code or Codex) need their install moved into the image the same way.

## 4. Test it

Add tests like those in `tests/test_terminus_harness.py`: the config the builder
returns, that `AgentFactory.create_agent_from_config` builds your class, and that the
audit notes reach the agent. Then run one task end to end:

```bash
uv run fab run --harness my-agent --model claude-opus-5-5 --limit 1 --grade
```

Grading needs LibreOffice (`soffice`) on your PATH.

## Example setup file entry

```toml
[[setup]]
harness = "terminus-2"
model = "openrouter/deepseek/deepseek-v4.1-flash"
harness_kwargs = { record_terminal_session = true }
```
