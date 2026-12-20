"""Compact letter display: a, b, ab over groups, from pairwise P values.

Groups that share a letter are not significantly different. The letters
come from the comparisons that were already made (no new test), with the
insert-absorb algorithm of Piepho (2004, J. Comput. Graph. Stat. 13:456),
as in R's ``multcompView::multcompLetters``. Groups are ranked by mean,
largest first, so the largest mean gets "a".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from string import ascii_lowercase

__all__ = ["compact_letters", "letter_names", "means_order"]


def letter_names(count: int, uppercase: bool = False) -> list[str]:
    """a, b, ..., z, then aa, ab, ... (A, B, ... with *uppercase*)."""
    alphabet = ascii_lowercase.upper() if uppercase else ascii_lowercase
    names: list[str] = []
    width = 1
    while len(names) < count:
        names.extend(_words(alphabet, width))
        width += 1
    return names[:count]


def _words(alphabet: str, width: int) -> Iterable[str]:
    if width == 1:
        yield from alphabet
        return
    for head in alphabet:
        for tail in _words(alphabet, width - 1):
            yield head + tail


def compact_letters(
    order: Sequence[str],
    differ: Iterable[tuple[str, str]],
    uppercase: bool = False,
) -> dict[str, str]:
    """Letters for the groups in *order* (largest mean first).

    *differ* lists the pairs that are significantly different. Every other
    pair shares at least one letter; no different pair shares one.
    """
    index = {name: i for i, name in enumerate(order)}
    if len(index) != len(order):
        raise ValueError("Group names must be unique.")
    pairs = []
    for a, b in differ:
        if a not in index or b not in index:
            raise ValueError("A comparison refers to a group that has no mean.")
        if a != b:
            pairs.append((index[a], index[b]))

    n = len(order)
    columns: list[set[int]] = [set(range(n))] if n else []
    for i, j in pairs:
        columns = _insert(columns, i, j)
    # The column holding the earliest group (largest mean) is "a", and so on.
    columns.sort(key=lambda column: sorted(column))
    names = letter_names(len(columns), uppercase)
    return {
        name: "".join(letter for letter, column in zip(names, columns) if i in column)
        for i, name in enumerate(order)
    }


def _insert(columns: list[set[int]], i: int, j: int) -> list[set[int]]:
    """Split every column holding both *i* and *j*, then absorb."""
    out: list[set[int]] = []
    split: list[set[int]] = []
    for column in columns:
        if i in column and j in column:
            split.append(column - {i})
            split.append(column - {j})
        else:
            out.append(column)
    # Absorb: a new column inside another column adds nothing.
    for column in split:
        if any(column <= other for other in out):
            continue
        out.append(column)
    return out


def means_order(means: Mapping[str, float]) -> list[str]:
    """Group names by mean, largest first; ties keep the plotting order."""
    names = list(means)
    return sorted(names, key=lambda name: (-means[name], names.index(name)))
