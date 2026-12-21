"""Compare XSTARS's letters with multcompView's on every pattern.

    PYTHONPATH=. python validation/letters/compare.py validation/letters/patterns.csv validation/letters/r_ref.csv

Three checks per pattern. The letters must be valid: two groups share a
letter exactly when they do not differ. They must group the same way as
multcompView: the same sets of groups under one letter. And each group
must get the same letters as from multcompView, with the groups listed by
mean, largest first.

The last check is skipped where three or more letters start at the same
group: multcompView then leaves those letters partly unsorted, while
XSTARS always sorts them by the groups they cover. This happens only in
random patterns, never in the patterns from Tukey's test.
"""
import csv
import itertools
import sys
from collections import defaultdict

from xstars.letters import compact_letters

patterns, reference = sys.argv[1], sys.argv[2]
expected: dict[str, dict[str, str]] = defaultdict(dict)
with open(reference, encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        expected[row["pattern"]][row["group"]] = row["letters"]


def sets(letters: dict[str, str]) -> dict[frozenset[str], str]:
    by_letter: dict[str, set[str]] = defaultdict(set)
    for group, text in letters.items():
        for letter in text:
            by_letter[letter].add(group)
    return {frozenset(members): letter for letter, members in by_letter.items()}


def names_comparable(order: list[str], letters: dict[str, str]) -> bool:
    starts = [min(order.index(g) for g in members) for members in sets(letters)]
    return max(starts.count(i) for i in set(starts)) < 3


checked = failed = unnamed = 0
with open(patterns, encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        order = [f"g{i + 1}" for i in range(int(row["groups"]))]
        differ = {frozenset(p.split("-")) for p in row["differ"].split(";") if p}
        ours = compact_letters(order, [tuple(sorted(p)) for p in differ])
        valid = all(
            bool(set(ours[a]) & set(ours[b])) != (frozenset((a, b)) in differ)
            for a, b in itertools.combinations(order, 2)
        ) and all(ours[g] for g in order)
        theirs = expected[row["pattern"]]
        same = set(sets(ours)) == set(sets(theirs))
        if names_comparable(order, ours):
            same = same and ours == theirs
        else:
            unnamed += 1
        checked += 1
        if not (valid and same):
            failed += 1
            print(f"FAIL {row['pattern']}: XSTARS {ours}  R {expected[row['pattern']]}")
print(f"{checked} patterns checked ({unnamed} without the letter names), {failed} failed")
sys.exit(1 if failed else 0)
