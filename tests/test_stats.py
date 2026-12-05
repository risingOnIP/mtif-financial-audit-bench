import pytest

from financial_audit_bench.benchmark.stats import (
    exact_binomial_two_sided,
    holm_adjust,
    min_one_way_flips,
    min_significant_net_flips,
    paired_task_bootstrap,
    sign_test,
    task_bootstrap,
    wilson_interval,
)


@pytest.mark.parametrize("passes,n,low,high", [
    # Hand-checked: 0/10 has high = z²/n / (1 + z²/n) = 0.384146 / 1.384146.
    (0, 10, 0.0, 0.277532),
    (5, 10, 0.236593, 0.763407),
    (10, 10, 0.722468, 1.0),
    # 18/45: center 0.40787, half-width 0.13762.
    (18, 45, 0.270249, 0.545481),
])
def test_wilson_interval_matches_known_values(passes, n, low, high):
    assert wilson_interval(passes, n) == pytest.approx((low, high), abs=1e-6)


def test_wilson_interval_is_none_without_data():
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize("k,n,p", [
    (0, 0, 1.0),
    (0, 5, 2 / 32),
    (0, 6, 2 / 64),
    (1, 10, 2 * 11 / 1024),
    (5, 10, 1.0),
    (7, 10, 2 * (1 + 10 + 45 + 120) / 1024),  # symmetric: same as k = 3
])
def test_exact_binomial_two_sided(k, n, p):
    assert exact_binomial_two_sided(k, n) == pytest.approx(p)


def test_sensitivity_counts():
    assert min_one_way_flips() == 6  # 5 one-way flips give p = 0.0625
    assert min_significant_net_flips(5) is None
    assert min_significant_net_flips(6) == 6
    assert min_significant_net_flips(10) == 8  # net 8 is 9 vs 1 (p 0.0215); net 6 is 8 vs 2 (p 0.109)
    assert exact_binomial_two_sided(1, 10) < 0.05 <= exact_binomial_two_sided(2, 10)


def test_task_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
    first = task_bootstrap(values, seed=0)
    assert first == task_bootstrap(values, seed=0)
    low, high = first
    assert low < 0.6 < high
    assert task_bootstrap([], seed=0) is None
    assert task_bootstrap([1, 1, 1], seed=0) == (1.0, 1.0)


def test_paired_bootstrap_gives_intervals_only():
    before = [0.0] * 20
    clear = paired_task_bootstrap(before, [1.0] * 15 + [0.0] * 5, seed=0)
    assert clear["estimate"] == 0.75 and clear["low"] > 0 and "p" not in clear
    assert paired_task_bootstrap(before, before, seed=0) == {"estimate": 0.0, "low": 0.0, "high": 0.0}
    assert paired_task_bootstrap(before, [1.0] * 15 + [0.0] * 5, seed=0) == clear
    with pytest.raises(ValueError):
        paired_task_bootstrap([0.0], [0.0, 1.0])


def test_holm_adjust():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []


def test_sign_test_is_exact_and_drops_ties():
    assert sign_test([0, 0, 0], [1, 1, 1]) == {"better": 3, "worse": 0, "ties": 0, "p": 0.25}
    assert sign_test([0.2, 0.5, 0.5, 0.0], [0.4, 0.5, 0.1, 0.0]) == {"better": 1, "worse": 1, "ties": 2, "p": 1.0}
    # With one pass/fail attempt per task the sign test is the exact McNemar test.
    before, after = [0] * 7 + [1], [1] * 7 + [0]
    assert sign_test(before, after)["p"] == pytest.approx(2 * 9 / 256)
