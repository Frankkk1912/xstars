"""Exact P values for the rank tests, computed the way GraphPad Prism does.

Each test ranks the data (tied values share the average rank) and counts,
over every rearrangement the null hypothesis makes equally likely, how many
give a statistic at least as far from its expected value as the one observed.
Ties do not prevent the exact calculation. When the rearrangements are too
many, each function returns None and the caller uses the usual approximation,
as Prism does:

- Mann-Whitney: exact while the smaller group has at most 100 values.
- Wilcoxon matched pairs: exact below 200 pairs.
- Friedman: exact while (k!)^n, k conditions and n subjects, is at most 10^9.
- Kruskal-Wallis: exact while there are at most 22 values in all and
  N! / (n1! ... nk!) is at most 2 x 10^9.

The first three limits are in the Prism 11 Statistics Guide. GraphPad does
not publish the Kruskal-Wallis one; it was measured in Prism 11.2
(validation/stats/README.md lists the data sets). With 23 values Prism uses
the approximation even for 53,130 arrangements; with 22 or fewer it computed
1,995,364,800 exactly and approximated 2,018,016,000.

Ranks are doubled so that average ranks stay whole numbers and every
comparison of statistics is exact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import permutations

import numpy as np
from scipy import stats

__all__ = [
    "FRIEDMAN_MAX_ARRANGEMENTS",
    "KRUSKAL_MAX_ARRANGEMENTS",
    "KRUSKAL_MAX_VALUES",
    "friedman_exact_p",
    "kruskal_exact_p",
    "mann_whitney_exact_p",
    "wilcoxon_exact_p",
]

KRUSKAL_MAX_VALUES = 22
KRUSKAL_MAX_ARRANGEMENTS = 2 * 10**9
FRIEDMAN_MAX_ARRANGEMENTS = 10**9
MANN_WHITNEY_MAX_SMALLER = 100
WILCOXON_MAX_PAIRS = 199
# Work allowed for one Mann-Whitney table (values x smaller group x rank sums);
# far above any laboratory data set, it keeps a huge one from stalling Excel.
_MANN_WHITNEY_WORK = 4 * 10**9


def _doubled_ranks(values: np.ndarray) -> np.ndarray:
    return np.rint(2.0 * stats.rankdata(values)).astype(np.int64)


def mann_whitney_exact_p(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Two-sided exact P of the Mann-Whitney test, or None when too large.

    Counts the ways to split all values into groups of the sizes used whose
    rank sums are at least as far from their mean as the observed split.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    if m == 0 or m > MANN_WHITNEY_MAX_SMALLER:
        return None
    ranks = _doubled_ranks(np.concatenate([a, b]))
    big = int(np.sort(ranks)[-m:].sum())
    if (m + n) * m * big > _MANN_WHITNEY_WORK:
        return None
    # counts[c, s]: ways to choose c values with doubled rank sum s
    counts = np.zeros((m + 1, big + 1))
    counts[0, 0] = 1.0
    for seen, rank in enumerate(ranks, start=1):
        for c in range(min(seen, m), 0, -1):
            counts[c, rank:] += counts[c - 1, : big + 1 - rank]
    table = counts[m]
    if not np.all(np.isfinite(table)):
        return None
    total = int(ranks.sum())
    observed = int(ranks[:m].sum())
    sums = np.arange(big + 1, dtype=np.int64)
    # |rank sum - its mean|, scaled by N to stay whole
    distance = np.abs((m + n) * sums - m * total)
    limit = abs((m + n) * observed - m * total)
    return float(min(1.0, table[distance >= limit].sum() / table.sum()))


def wilcoxon_exact_p(
    differences: Sequence[float], zero_method: str = "wilcox"
) -> float | None:
    """Two-sided exact P of the Wilcoxon matched-pairs test, or None.

    ``zero_method`` "wilcox" leaves out pairs whose difference is zero;
    "pratt" ranks them with the others and then leaves their ranks out.
    Returns None for 200 pairs or more, or when no difference is non-zero.
    """
    d = np.asarray(differences, dtype=float)
    if len(d) > WILCOXON_MAX_PAIRS:
        return None
    nonzero = d != 0
    if not nonzero.any():
        return None
    if zero_method == "wilcox":
        d = d[nonzero]
        ranks = _doubled_ranks(np.abs(d))
    elif zero_method == "pratt":
        ranks = _doubled_ranks(np.abs(d))[nonzero]
        d = d[nonzero]
    else:
        raise ValueError(f"Unknown zero_method: {zero_method}")
    total = int(ranks.sum())
    # counts[s]: sign patterns whose positive ranks sum to s
    counts = np.zeros(total + 1)
    counts[0] = 1.0
    for rank in ranks:
        counts[rank:] = counts[rank:] + counts[: total + 1 - rank].copy()
    observed = int(ranks[d > 0].sum())
    sums = np.arange(total + 1, dtype=np.int64)
    distance = np.abs(2 * sums - total)
    limit = abs(2 * observed - total)
    return float(min(1.0, counts[distance >= limit].sum() / counts.sum()))


def _multinomial(sizes: Sequence[int]) -> int:
    result, seen = 1, 0
    for size in sizes:
        seen += size
        result *= math.comb(seen, size)
    return result


def _aggregate(states: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge identical rows of ``states``, adding their weights."""
    unique, inverse = np.unique(states, axis=0, return_inverse=True)
    return unique, np.bincount(inverse.ravel(), weights=weights, minlength=len(unique))


def _merge_rows(
    states: np.ndarray, weights: np.ndarray, code_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Merge identical rows of ``states``, adding their weights."""
    k = states.shape[1]
    if code_bits * k <= 62:
        keys = np.zeros(len(states), dtype=np.int64)
        for g in range(k):
            keys |= states[:, g] << (g * code_bits)
    else:
        keys = np.ascontiguousarray(states).view(np.dtype((np.void, 8 * k))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return states[first], np.bincount(inverse.ravel(), weights=weights, minlength=len(first))


def kruskal_exact_p(arrays: Sequence[Sequence[float]]) -> float | None:
    """Exact P of the Kruskal-Wallis test, or None where Prism approximates.

    Counts the assignments of the ranks to groups of the sizes used whose
    statistic is at least the observed one. With the tie pattern fixed, H
    rises with sum(R_i^2 / n_i), which is what is compared.
    """
    groups = [np.asarray(a, dtype=float) for a in arrays]
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    k = len(groups)
    if (k < 2 or sizes.min() == 0 or sizes.sum() > KRUSKAL_MAX_VALUES
            or _multinomial(sizes.tolist()) > KRUSKAL_MAX_ARRANGEMENTS):
        return None
    ranks = _doubled_ranks(np.concatenate(groups))
    lcm = math.lcm(*sizes.tolist())
    scale = lcm // sizes
    bounds = np.cumsum([0, *sizes.tolist()])
    observed_sums = np.array(
        [ranks[bounds[i]:bounds[i + 1]].sum() for i in range(k)], dtype=np.int64
    )
    observed = int((observed_sums**2 * scale).sum())

    # A state holds, for each group, its count and rank sum packed into one
    # code. Groups of the same size can be swapped without changing the
    # statistic or what can follow, so their codes are kept sorted and states
    # that differ only by such a swap are merged.
    count_bits = int(sizes.max()).bit_length()
    code_bits = count_bits + int(ranks.sum()).bit_length()
    count_mask = (1 << count_bits) - 1
    same_size = [np.flatnonzero(sizes == size) for size in np.unique(sizes)]
    same_size = [columns for columns in same_size if len(columns) > 1]
    states = np.zeros((1, k), dtype=np.int64)
    weights = np.ones(1)
    for rank in np.sort(ranks):
        step = 1 + (int(rank) << count_bits)
        parts, part_weights = [], []
        counts = states & count_mask
        for g in range(k):
            room = counts[:, g] < sizes[g]
            moved = states[room]
            moved[:, g] += step
            parts.append(moved)
            part_weights.append(weights[room])
        states = np.concatenate(parts)
        for columns in same_size:
            states[:, columns] = np.sort(states[:, columns], axis=1)
        states, weights = _merge_rows(states, np.concatenate(part_weights), code_bits)

    sums = states >> count_bits
    statistic = (sums**2 * scale).sum(axis=1)
    return float(min(1.0, weights[statistic >= observed].sum() / weights.sum()))


def friedman_exact_p(matrix: np.ndarray) -> float | None:
    """Exact P of the Friedman test, or None when too many arrangements.

    ``matrix`` has one row per subject and one column per condition. Each
    row's ranks are shuffled among the columns independently; arrangements
    whose column rank sums spread at least as much as the observed ones are
    counted.
    """
    data = np.asarray(matrix, dtype=float)
    n, k = data.shape
    if n == 0 or k < 2 or math.factorial(k) ** n > FRIEDMAN_MAX_ARRANGEMENTS:
        return None
    ranks = np.vstack([_doubled_ranks(row) for row in data])
    observed = int((ranks.sum(axis=0) ** 2).sum())
    if n == 1:
        return 1.0

    # A state is the column rank sums. The columns can be swapped without
    # changing the statistic or what can follow, so the sums are kept sorted
    # and states that differ only by such a swap are merged.
    code_bits = int(ranks.sum()).bit_length()
    states = np.zeros((1, k), dtype=np.int64)
    weights = np.ones(1)
    for row in ranks:
        orders = np.array(list(permutations(row)), dtype=np.int64)
        moves, move_weights = _aggregate(orders, np.ones(len(orders)))
        combined = np.sort((states[:, None, :] + moves[None, :, :]).reshape(-1, k), axis=1)
        combined_weights = (weights[:, None] * move_weights[None, :]).ravel()
        states, weights = _merge_rows(combined, combined_weights, code_bits)

    statistic = (states**2).sum(axis=1)
    return float(min(1.0, weights[statistic >= observed].sum() / weights.sum()))
