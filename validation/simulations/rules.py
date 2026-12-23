"""XSTARS's test rules on many simulated tables at once.

``StatsEngine`` analyses one table; the simulations need 100,000 per setting.
The functions here make the same decisions (P < 0.05 or not) on arrays of
tables, comparing each statistic with its critical value. The critical values
of Dunnett's and Dunnett's T3 test come from XSTARS's own P-value functions.
``check.py`` runs both on the same random tables and counts disagreements.

A design is a list of groups, each an array of shape (tables, values).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from xstars.exact import mann_whitney_exact_p
from xstars.stats_engine import _dunnett_p, _max_modulus_p

ALPHA = 0.05
Groups = list[np.ndarray]


def _moments(groups: Groups) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Means and variances (tables × groups) and the group sizes."""
    return (np.stack([g.mean(axis=1) for g in groups], axis=1),
            np.stack([g.var(axis=1, ddof=1) for g in groups], axis=1),
            np.array([g.shape[1] for g in groups]))


def pairs(k: int, control: bool) -> list[tuple[int, int]]:
    """The comparisons: each group with the first one, or all pairs."""
    return [(0, j) for j in range(1, k)] if control else list(combinations(range(k), 2))


# --- critical values -------------------------------------------------------

@lru_cache(maxsize=None)
def _tukey_q(k: int, df: float) -> float:
    return float(stats.studentized_range.isf(ALPHA, k, df))


@lru_cache(maxsize=None)
def _games_howell_log_q(k: int) -> CubicSpline:
    """log q against 1/df, as Welch's df is not a whole number (within 1 part in 10^6)."""
    inverse = np.linspace(1 / 200, 1.0, 25)
    return CubicSpline(inverse, np.log([_tukey_q(k, float(1 / x)) for x in inverse]))


@lru_cache(maxsize=None)
def _dunnett_t(sizes: tuple[int, ...]) -> float:
    weights = [np.sqrt(n / (n + sizes[0])) for n in sizes[1:]]
    df = sum(sizes) - len(sizes)
    return float(brentq(lambda t: _dunnett_p(t, weights, df) - ALPHA, 1.5, 15))


@lru_cache(maxsize=None)
def _t3_t(comparisons: int, df: int) -> float:
    return float(brentq(lambda t: _max_modulus_p(t, comparisons, df) - ALPHA, 1.5, 200))


# --- two groups ------------------------------------------------------------

def student(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return stats.ttest_ind(a, b, axis=1).pvalue < ALPHA


def welch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue < ALPHA


def paired_t(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return stats.ttest_rel(a, b, axis=1).pvalue < ALPHA


@lru_cache(maxsize=None)
def _mann_whitney_p(n: int, m: int) -> np.ndarray:
    """Exact P for every rank sum of the first group (no ties)."""
    p = np.ones(n * (n + 1) // 2 + n * m + 1)
    low = n * (n + 1) // 2
    for u in range(n * m + 1):
        ranks = np.arange(1, n + 1)  # raise ranks from the top until U = u
        left = u
        for i in range(n - 1, -1, -1):
            step = min(left, m)
            ranks[i] += step
            left -= step
        rest = np.setdiff1d(np.arange(1, n + m + 1), ranks)
        p[low + u] = mann_whitney_exact_p(ranks.astype(float), rest.astype(float))
    return p


def mann_whitney(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ranks = np.argsort(np.argsort(np.hstack([a, b]), axis=1), axis=1) + 1
    n = a.shape[1]
    return _mann_whitney_p(n, b.shape[1])[ranks[:, :n].sum(axis=1)] < ALPHA


# --- three or more groups: overall test ------------------------------------

def anova(groups: Groups) -> np.ndarray:
    return stats.f_oneway(*groups, axis=1).pvalue < ALPHA


def welch_anova(groups: Groups) -> np.ndarray:
    m, v, n = _moments(groups)
    k = len(groups)
    w = n / v
    total = w.sum(axis=1, keepdims=True)
    centre = (w * m).sum(axis=1, keepdims=True) / total
    between = (w * (m - centre) ** 2).sum(axis=1) / (k - 1)
    lam = ((1 - w / total) ** 2 / (n - 1)).sum(axis=1)
    f = between / (1 + 2 * (k - 2) / (k**2 - 1) * lam)
    return stats.f.sf(f, k - 1, (k**2 - 1) / (3 * lam)) < ALPHA


def rm_anova(x: np.ndarray) -> np.ndarray:
    """Repeated measures with Geisser-Greenhouse; x is tables × rows × groups."""
    _, n, k = x.shape
    grand = x.mean(axis=(1, 2), keepdims=True)
    cond = n * ((x.mean(axis=1, keepdims=True) - grand) ** 2).sum(axis=(1, 2))
    subj = k * ((x.mean(axis=2, keepdims=True) - grand) ** 2).sum(axis=(1, 2))
    err = ((x - grand) ** 2).sum(axis=(1, 2)) - cond - subj
    f = (cond / (k - 1)) / (err / ((k - 1) * (n - 1)))
    d = x - x.mean(axis=1, keepdims=True)
    centre = np.eye(k) - 1 / k
    s = centre @ (np.swapaxes(d, 1, 2) @ d / (n - 1)) @ centre
    eps = np.trace(s, axis1=1, axis2=2) ** 2 / ((k - 1) * (s * s).sum(axis=(1, 2)))
    eps = np.clip(eps, 1 / (k - 1), 1)
    return stats.f.sf(f, eps * (k - 1), eps * (k - 1) * (n - 1)) < ALPHA


# --- three or more groups: comparisons, one column per pair ----------------

def pooled(groups: Groups, control: bool) -> np.ndarray:
    """Tukey for all pairs, Dunnett against the first group."""
    m, v, n = _moments(groups)
    df = int(n.sum()) - len(groups)
    mse = ((n - 1) * v).sum(axis=1) / df
    critical = (_dunnett_t(tuple(int(x) for x in n)) if control
                else _tukey_q(len(groups), df) / np.sqrt(2))
    return np.stack([np.abs(m[:, i] - m[:, j]) / np.sqrt(mse * (1 / n[i] + 1 / n[j])) > critical
                     for i, j in pairs(len(groups), control)], axis=1)


def unpooled(groups: Groups, control: bool) -> np.ndarray:
    """Games-Howell for all pairs, Dunnett T3 against the first group."""
    m, v, n = _moments(groups)
    e = v / n
    out = []
    for i, j in pairs(len(groups), control):
        se2 = e[:, i] + e[:, j]
        t = np.abs(m[:, i] - m[:, j]) / np.sqrt(se2)
        df = se2**2 / (e[:, i] ** 2 / (n[i] - 1) + e[:, j] ** 2 / (n[j] - 1))
        if control:
            whole = np.floor(df + 0.5).astype(int)
            table = {d: _t3_t(len(groups) - 1, int(d)) for d in np.unique(whole)}
            critical = np.vectorize(table.get, otypes=[float])(whole)
        else:
            critical = np.exp(_games_howell_log_q(len(groups))(1 / df)) / np.sqrt(2)
        out.append(t > critical)
    return np.stack(out, axis=1)


def dunn(groups: Groups, control: bool) -> np.ndarray:
    """Dunn's test, Bonferroni over the comparisons made (no ties)."""
    n = np.array([g.shape[1] for g in groups])
    total = int(n.sum())
    ranks = np.argsort(np.argsort(np.hstack(groups), axis=1), axis=1) + 1.0
    m = np.stack([r.mean(axis=1) for r in np.split(ranks, np.cumsum(n)[:-1], axis=1)], axis=1)
    todo = pairs(len(groups), control)
    critical = stats.norm.isf(ALPHA / 2 / len(todo))
    return np.stack([np.abs(m[:, i] - m[:, j])
                     / np.sqrt(total * (total + 1) / 12 * (1 / n[i] + 1 / n[j])) > critical
                     for i, j in todo], axis=1)


def paired_holm(x: np.ndarray) -> np.ndarray:
    """Paired t-tests of each group with the first, Holm; x is tables × rows × groups."""
    p = np.stack([stats.ttest_rel(x[:, :, 0], x[:, :, j], axis=1).pvalue
                  for j in range(1, x.shape[2])], axis=1)
    order = np.argsort(p, axis=1)
    steps = np.take_along_axis(p, order, axis=1) * np.arange(p.shape[1], 0, -1)
    adjusted = np.empty_like(p)
    np.put_along_axis(adjusted, order, np.maximum.accumulate(steps, axis=1), axis=1)
    return adjusted < ALPHA


# --- choosing the test from the data ---------------------------------------

@lru_cache(maxsize=None)
def _shapiro_weights(n: int) -> np.ndarray:
    """Royston (1995), as in SciPy."""
    if n == 3:
        return np.array([-np.sqrt(0.5), 0, np.sqrt(0.5)])
    m = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    c = m / np.sqrt(m @ m)
    u = 1 / np.sqrt(n)
    a = c.copy()
    last = np.polyval([-2.706056, 4.434685, -2.071190, -0.147981, 0.221157, c[-1]], u)
    if n <= 5:
        a[1:-1] = m[1:-1] / np.sqrt((m @ m - 2 * m[-1] ** 2) / (1 - 2 * last**2))
    else:
        second = np.polyval([-3.582633, 5.682633, -1.752461, -0.293762, 0.042981, c[-2]], u)
        phi = (m @ m - 2 * m[-1] ** 2 - 2 * m[-2] ** 2) / (1 - 2 * last**2 - 2 * second**2)
        a[2:-2] = m[2:-2] / np.sqrt(phi)
        a[-2], a[1] = second, -second
    a[-1], a[0] = last, -last
    return a


def shapiro_p(x: np.ndarray) -> np.ndarray:
    """Shapiro-Wilk P for each row, 3 to 11 values."""
    n = x.shape[1]
    if not 3 <= n <= 11:
        raise ValueError("3 to 11 values per group")
    s = np.sort(x, axis=1)
    w = (s @ _shapiro_weights(n)) ** 2 / ((s - s.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    w = np.minimum(w, 1.0)
    if n == 3:
        return np.clip(6 / np.pi * (np.arcsin(np.sqrt(w)) - np.arcsin(np.sqrt(0.75))), 0, 1)
    gamma = 0.459 * n - 2.273
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log1p(-w)
        z = -np.log(gamma - y)
    mean = np.polyval([-0.0006714, 0.025054, -0.39978, 0.5440], n)
    sd = np.exp(np.polyval([-0.0020322, 0.062767, -0.77857, 1.3822], n))
    return np.where(y >= gamma, 0.0, stats.norm.sf((z - mean) / sd))


def looks_normal(groups: Groups) -> np.ndarray:
    return np.all([shapiro_p(g) >= ALPHA for g in groups], axis=0)


def looks_equal(groups: Groups) -> np.ndarray:
    """Brown-Forsythe (Levene's test about the medians) not significant."""
    spread = [np.abs(g - np.median(g, axis=1, keepdims=True)) for g in groups]
    return stats.f_oneway(*spread, axis=1).pvalue >= ALPHA


def choose(normal: np.ndarray, equal: np.ndarray,
           classic: np.ndarray, robust: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """The common recipe: ranks when a group fails Shapiro-Wilk, Welch when
    the variances differ, the classic test otherwise."""
    if classic.ndim == 2:
        normal, equal = normal[:, None], equal[:, None]
    return np.where(normal, np.where(equal, classic, robust), ranks)

