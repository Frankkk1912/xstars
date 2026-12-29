"""Write the survival validation tables. No results are invented here."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

# Each row: dataset, time, event, group. Long-table layout.
DATASETS: dict[str, list[tuple[float, int, str]]] = {
    "two_ties": [
        (6, 1, "Drug"), (7, 0, "Drug"), (10, 1, "Drug"), (15, 1, "Drug"),
        (19, 0, "Drug"), (25, 1, "Drug"),
        (4, 1, "Control"), (5, 1, "Control"), (9, 0, "Control"), (12, 1, "Control"),
        (13, 1, "Control"), (18, 0, "Control"),
    ],
    "three": [
        (6, 1, "A"), (7, 0, "A"), (10, 1, "A"), (15, 1, "A"), (19, 0, "A"), (25, 1, "A"),
        (4, 1, "B"), (5, 1, "B"), (9, 0, "B"), (12, 1, "B"), (13, 1, "B"), (18, 0, "B"),
        (8, 1, "C"), (11, 0, "C"), (14, 1, "C"), (16, 1, "C"), (21, 0, "C"), (22, 1, "C"),
    ],
    "three_sig": (
        [(t, 1, "A") for t in (30, 32, 35, 40, 42, 45)]
        + [(t, 1, "B") for t in (8, 9, 10, 11, 12, 14)]
        + [(t, 1, "C") for t in (18, 20, 21, 22, 24, 25)]
    ),
    "median_undef": [
        (10, 0, "A"), (12, 0, "A"), (14, 1, "A"), (16, 0, "A"),
        (4, 1, "B"), (5, 1, "B"), (6, 1, "B"), (8, 0, "B"),
    ],
    "plateau": [
        (9, 1, "A"), (9, 1, "A"), (17, 1, "A"), (20, 0, "A"),
        (5, 1, "B"), (8, 1, "B"), (11, 0, "B"), (14, 1, "B"),
    ],
    "tied_hr": [
        (5, 1, "Drug"), (5, 1, "Drug"), (8, 0, "Drug"), (12, 1, "Drug"),
        (12, 1, "Drug"), (16, 0, "Drug"),
        (3, 1, "Control"), (3, 1, "Control"), (7, 1, "Control"), (9, 0, "Control"),
        (11, 1, "Control"), (14, 1, "Control"),
    ],
}


def write(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "time", "event", "group"])
        for name, rows in DATASETS.items():
            for time, event, group in rows:
                writer.writerow([name, time, event, group])


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "validation/survival/data.csv")
    write(out)
