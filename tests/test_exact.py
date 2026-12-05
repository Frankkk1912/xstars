"""Exact P values of the rank tests (1.5.1), checked by listing every arrangement.

Prism's own exact values are checked in validation/stats (tests/test_validation.py).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xstars.config import PrismConfig, StatsMethod
from xstars.exact import (
    friedman_exact_p,
    kruskal_exact_p,
    mann_whitney_exact_p,
    wilcoxon_exact_p,
)
from xstars.stats_engine import StatsEngine

RNG = np.random.default_rng(20261205)


def _brute_kruskal(groups):
    values = np.concatenate(groups)
    sizes = [len(g) for g in groups]
    observed = stats.kruskal(*groups).statistic
    hits = total = 0

    def assign(left, index, chosen):
        nonlocal hits, total
        if index == len(sizes) - 1:
            parts = [*chosen, left]
            total += 1
            hits += stats.kruskal(*[values[p] for p in parts]).statistic >= observed - 1e-9
            return
        for subset in itertools.combinations(left, sizes[index]):
            rest = [i for i in left if i not in subset]
            assign(rest, index + 1, [*chosen, list(subset)])

    assign(list(range(len(values))), 0, [])
    return hits / total


def _brute_friedman(matrix):
    ranks = np.apply_along_axis(stats.rankdata, 1, matrix)
    n, k = ranks.shape
    observed = (ranks.sum(axis=0) ** 2).sum()
    hits = total = 0
    for orders in itertools.product(list(itertools.permutations(range(k))), repeat=n):
        sums = sum(ranks[i, list(order)] for i, order in enumerate(orders))
        total += 1
        hits += (sums**2).sum() >= observed - 1e-9
    return hits / total


def _brute_mann_whitney(a, b):
    ranks = stats.rankdata(np.concatenate([a, b]))
    m = len(a)
    mean = m * (len(ranks) + 1) / 2
    observed = abs(ranks[:m].sum() - mean)
    sums = [ranks[list(c)].sum() for c in itertools.combinations(range(len(ranks)), m)]
    return np.mean([abs(s - mean) >= observed - 1e-9 for s in sums])


def _brute_wilcoxon(d, pratt=False):
    d = np.asarray(d, dtype=float)
    if pratt:
        ranks = stats.rankdata(np.abs(d))[d != 0]
    else:
        ranks = stats.rankdata(np.abs(d[d != 0]))
    d = d[d != 0]
    half = ranks.sum() / 2
    observed = abs(ranks[d > 0].sum() - half)
    sums = [ranks[np.array(s, dtype=bool)].sum()
            for s in itertools.product([0, 1], repeat=len(d))]
    return np.mean([abs(s - half) >= observed - 1e-9 for s in sums])


@pytest.mark.parametrize("sizes", [[3, 3, 4], [2, 3, 3, 2], [2, 2, 2, 2], [1, 2, 2, 3]])
@pytest.mark.parametrize("decimals", [0, 2], ids=["ties", "no ties"])
def test_kruskal_wallis_counts_every_arrangement(sizes, decimals):
    groups = [np.round(RNG.normal(0, 1, s), decimals) for s in sizes]
    assert kruskal_exact_p(groups) == pytest.approx(_brute_kruskal(groups), abs=1e-12)


@pytest.mark.parametrize("shape", [(4, 3), (5, 3), (3, 4)])
@pytest.mark.parametrize("decimals", [0, 2], ids=["ties", "no ties"])
def test_friedman_counts_every_arrangement(shape, decimals):
    matrix = np.round(RNG.normal(0, 1, shape), decimals)
    assert friedman_exact_p(matrix) == pytest.approx(_brute_friedman(matrix), abs=1e-12)


@pytest.mark.parametrize("decimals", [0, 2], ids=["ties", "no ties"])
def test_mann_whitney_counts_every_split(decimals):
    for _ in range(3):
        a = np.round(RNG.normal(0, 1, 6), decimals)
        b = np.round(RNG.normal(0.5, 1, 7), decimals)
        assert mann_whitney_exact_p(a, b) == pytest.approx(_brute_mann_whitney(a, b), abs=1e-12)
        assert mann_whitney_exact_p(b, a) == pytest.approx(mann_whitney_exact_p(a, b), abs=1e-15)


@pytest.mark.parametrize("pratt", [False, True], ids=["wilcox", "pratt"])
def test_wilcoxon_counts_every_sign_pattern(pratt):
    for _ in range(3):
        d = np.round(RNG.normal(0.4, 1, 10))  # ties and zero differences
        expected = _brute_wilcoxon(d, pratt)
        assert wilcoxon_exact_p(d, "pratt" if pratt else "wilcox") == pytest.approx(expected, abs=1e-12)


def test_ties_change_the_p_value_scipy_reports():
    # SciPy switches to the normal approximation once there are ties
    a, b = [1, 2, 2, 3, 5, 6], [2, 4, 4, 6, 7, 7, 8]
    assert mann_whitney_exact_p(a, b) == pytest.approx(0.0780885780885781, abs=1e-15)  # R wilcox.exact
    assert stats.mannwhitneyu(a, b).pvalue == pytest.approx(0.0834, abs=1e-4)


@pytest.mark.parametrize(
    ("sizes", "exact"),
    [
        # what Prism 11.2 did with these group sizes (validation/stats, k1-k32)
        ((7, 7, 8), True),  # 1.1e9 arrangements, 22 values
        ((2, 4, 7, 7), True),  # 1,995,364,800
        ((1, 2, 3, 3, 3, 4), False),  # 2,018,016,000
        ((2, 4, 4, 12), False),  # 2,036,934,900
        ((5, 5, 5, 5), False),  # 1.2e10
        ((2, 2, 19), False),  # 23 values, 53,130 arrangements
        ((2, 2, 2, 17), False),  # 23 values
        ((1, 1, 2, 2, 16), True),  # 22 values
    ],
)
def test_kruskal_wallis_is_exact_where_prism_is(sizes, exact):
    groups = [RNG.normal(size=n) for n in sizes]
    assert (kruskal_exact_p(groups) is not None) is exact


def test_too_many_arrangements_fall_back_to_the_approximation():
    assert friedman_exact_p(RNG.normal(size=(12, 3))) is None  # 6^12 = 2.2e9
    assert friedman_exact_p(RNG.normal(size=(11, 3))) is not None  # 6^11 = 3.6e8
    assert friedman_exact_p(RNG.normal(size=(2, 8))) is None  # 8!^2 = 1.6e9
    assert friedman_exact_p(RNG.normal(size=(7, 4))) is None  # 24^7 = 4.6e9
    assert friedman_exact_p(RNG.normal(size=(6, 4))) is not None  # 24^6 = 1.9e8
    assert mann_whitney_exact_p(RNG.normal(size=101), RNG.normal(size=101)) is None
    assert mann_whitney_exact_p(RNG.normal(size=100), RNG.normal(size=150)) is not None
    assert wilcoxon_exact_p(RNG.normal(size=200)) is None
    assert wilcoxon_exact_p(RNG.normal(size=199)) is not None


def test_engine_says_whether_the_p_value_is_exact():
    small = pd.DataFrame({g: RNG.normal(m, 1, 6) for g, m in (("A", 0), ("B", 1), ("C", 2))})
    result = StatsEngine(PrismConfig(stats_method=StatsMethod.NONPARAMETRIC)).analyze(small)
    assert result.p_exact is True
    assert ["P value", "Exact"] in result.summary
    assert result.omnibus_p == pytest.approx(kruskal_exact_p([small[g] for g in small]), abs=1e-15)

    large = pd.DataFrame({g: RNG.normal(m, 1, 9) for g, m in (("A", 0), ("B", 1), ("C", 2))})
    result = StatsEngine(PrismConfig(stats_method=StatsMethod.NONPARAMETRIC)).analyze(large)
    assert result.p_exact is False
    assert ["P value", "Approximate (chi-square distribution)"] in result.summary
    assert result.omnibus_p == pytest.approx(stats.kruskal(*large.to_numpy().T).pvalue, abs=1e-15)

    result = StatsEngine(PrismConfig()).analyze(small)
    assert result.p_exact is None
    assert not any(row[0] == "P value" for row in result.summary)
