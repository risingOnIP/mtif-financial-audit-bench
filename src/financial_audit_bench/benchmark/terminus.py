"""Harbor's Terminus-2 agent, given the same audit notes as FAB's own agent.

FAB's agent reads its auditor instructions from prompts.txt as a system prompt.
Terminus-2 has its own fixed prompt and only sees the task instruction, so this
subclass puts the shared audit notes in front of the instruction. Both harnesses
then get the same task and the same audit guidance.

It also records why the agent stopped (``termination_reason``), as FAB's agent does,
so ``fab report`` and ``fab compare`` can flag runs that ran out of turns.
"""

from __future__ import annotations

import asyncio

from harbor.agents.terminus_2 import Terminus2

from financial_audit_bench.benchmark.agent import load_prompt


def audit_instruction(instruction: str) -> str:
    """The task instruction preceded by FAB's shared audit notes."""
    return f"{load_prompt('audit_notes')}\n\n# Task\n\n{instruction}"


class AuditTerminus2(Terminus2):
    async def run(self, instruction, environment, context) -> None:
        reason = "error"
        try:
            await super().run(audit_instruction(instruction), environment, context)
            # Terminus-2 returns early once the task is confirmed complete; using every turn
            # means it ran out of budget (a completion on the very last turn counts as max_turns).
            reason = "max_turns" if self._n_episodes >= self._max_episodes else "completed"
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        finally:
            if context is not None:
                context.metadata = {**(context.metadata or {}), "termination_reason": reason}
