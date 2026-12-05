"""Confidence intervals and paired tests for FAB results. Standard library only; no I/O.

Tasks, not trials, are the unit of resampling: attempts on the same task share its difficulty,
so they are not independent draws.
"""
from __future__ import annotations

import math
import random
from statistics import fmean
from typing import Callable, Sequence

Z_95 = 1.959963984540054
ALPHA = 0.05
DEFAULT_REPS = 10_000
# Below this many tasks a bootstrap interval is flagged as approximate.
FEW_TASKS = 10


def wilson_interval(passes: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion; None when n is 0."""
    if n == 0:
        return None
    p = passes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Two-sided exact binomial test of k successes in n trials at p = 0.5 (exact McNemar on the
    n discordant pairs, k of them in one direction)."""
    if n == 0:
        return 1.0
    tail = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(tail + 1)) / 2 ** n)


def min_significant_net_flips(discordant: int, alpha: float = ALPHA) -> int | None:
    """Smallest net flip count |b - c| with b + c = discordant that gives exact p < alpha,
    or None if even all discordant tasks flipping one way would not."""
    for net in range(discordant % 2, discordant + 1, 2):
        if exact_binomial_two_sided((discordant - net) // 2, discordant) < alpha:
            return net
    return None


def min_one_way_flips(alpha: float = ALPHA) -> int:
    """Fewest tasks that must all flip the same way, with no flips back, to reach p < alpha."""
    n = 1
    while exact_binomial_two_sided(0, n) >= alpha:
        n += 1
    return n


def _percentile_interval(samples: list[float], alpha: float) -> tuple[float, float]:
    samples = sorted(samples)
    low = samples[int(math.floor(alpha / 2 * len(samples)))]
    high = samples[min(len(samples) - 1, int(math.ceil((1 - alpha / 2) * len(samples))) - 1)]
    return low, high


def task_bootstrap(per_task_values: Sequence[float], stat: Callable[[Sequence[float]], float] = fmean,
                   reps: int = DEFAULT_REPS, seed: int = 0,
                   alpha: float = ALPHA) -> tuple[float, float] | None:
    """Percentile CI for stat over tasks, resampling tasks with replacement."""
    if not per_task_values:
        return None
    rng = random.Random(seed)
    values = list(per_task_values)
    return _percentile_interval([stat(rng.choices(values, k=len(values))) for _ in range(reps)], alpha)


def paired_task_bootstrap(before_values: Sequence[float], after_values: Sequence[float],
                          reps: int = DEFAULT_REPS, seed: int = 0, alpha: float = ALPHA) -> dict | None:
    """Percentile CI for the mean per-task change (after - before), resampling tasks so each task's
    before and after stay paired. Intervals only: take p-values from sign_test, which is exact."""
    if len(before_values) != len(after_values):
        raise ValueError("before and after must list the same tasks")
    if not before_values:
        return None
    diffs = [after - before for before, after in zip(before_values, after_values, strict=True)]
    rng = random.Random(seed)
    low, high = _percentile_interval([fmean(rng.choices(diffs, k=len(diffs))) for _ in range(reps)], alpha)
    return {"estimate": fmean(diffs), "low": low, "high": high}


def sign_test(before_values: Sequence[float], after_values: Sequence[float]) -> dict:
    """Exact two-sided sign test on the per-task direction of change; ties are dropped. With one
    pass/fail attempt per task this is the exact McNemar test."""
    better = sum(a > b for b, a in zip(before_values, after_values, strict=True))
    worse = sum(a < b for b, a in zip(before_values, after_values, strict=True))
    return {"better": better, "worse": worse, "ties": len(before_values) - better - worse,
            "p": exact_binomial_two_sided(better, better + worse)}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted
