"""Compare XSTARS with GraphPad Prism on the validation data sets.

    uv run python validation/stats/compare_prism.py validation/stats/data.csv \
        validation/stats/prism/raw validation/stats/prism_comparison.csv

prism/raw holds the Prism results of each analysis in prism/analyses.csv,
copied from Prism as text: "<sheet>.main.tsv" (the ANOVA, Welch,
Kruskal-Wallis or Friedman table) and "<sheet>.comparisons.tsv" (the
multiple comparisons table).
"""
import csv
import sys
from pathlib import Path

import pandas as pd

from xstars.config import ComparisonMode as C
from xstars.config import PostHoc as P
from xstars.config import PrismConfig
from xstars.config import StatsMethod as M
from xstars.stats_engine import StatsEngine

# Prism analysis -> XSTARS settings, Prism's overall-test section and statistic
ANALYSES = {
    "Welch Games-Howell": ({"comparisons": C.ALL_PAIRS}, "Welch's ANOVA test", "W (DFn, DFd)"),
    "Welch Dunnett T3": ({}, "Welch's ANOVA test", "W (DFn, DFd)"),
    "ANOVA Tukey": ({"stats_method": M.EQUAL_VARIANCE, "comparisons": C.ALL_PAIRS}, "ANOVA summary", "F"),
    "ANOVA Dunnett": ({"stats_method": M.EQUAL_VARIANCE}, "ANOVA summary", "F"),
    "ANOVA Bonferroni": ({"stats_method": M.EQUAL_VARIANCE, "comparisons": C.ALL_PAIRS, "posthoc": P.BONFERRONI},
                         "ANOVA summary", "F"),
    "ANOVA Holm-Sidak ctrl": ({"stats_method": M.EQUAL_VARIANCE, "posthoc": P.HOLM_SIDAK}, "ANOVA summary", "F"),
    "KW Dunn": ({"stats_method": M.NONPARAMETRIC, "comparisons": C.ALL_PAIRS},
                "Kruskal-Wallis test", "Kruskal-Wallis statistic"),
    "KW Dunn ctrl": ({"stats_method": M.NONPARAMETRIC}, "Kruskal-Wallis test", "Kruskal-Wallis statistic"),
    "RM Bonferroni": ({"paired": True, "comparisons": C.ALL_PAIRS, "posthoc": P.BONFERRONI},
                      "Repeated measures ANOVA summary", "F"),
    "RM Bonferroni ctrl": ({"paired": True, "posthoc": P.BONFERRONI}, "Repeated measures ANOVA summary", "F"),
    "Friedman Dunn": ({"paired": True, "stats_method": M.NONPARAMETRIC, "comparisons": C.ALL_PAIRS},
                      "Friedman test", "Friedman statistic"),
    "Friedman Dunn ctrl": ({"paired": True, "stats_method": M.NONPARAMETRIC}, "Friedman test", "Friedman statistic"),
}
# Allowed absolute difference in adjusted p, 1e-9 unless listed. Games-Howell
# integrates the studentized range numerically.
P_TOL = {"Games-Howell": 1e-8}
STAT_RTOL = 1e-8  # Prism shows 10 significant digits


def read_tsv(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [row for row in csv.reader(handle, delimiter="\t")]


def section(rows: list[list[str]], title: str) -> dict[str, str]:
    """Rows below a section title, up to the next empty row, as label -> value."""
    found = {}
    for i, row in enumerate(rows):
        if row and row[0] == title:
            for line in rows[i + 1:]:
                if not line or not line[0].strip():
                    break
                found[line[0].strip()] = line[1] if len(line) > 1 else ""
            return found
    raise KeyError(title)


def comparisons(rows: list[list[str]]) -> tuple[str, dict[frozenset, str]]:
    """Prism's test name and its adjusted P value for each pair of groups."""
    for i, row in enumerate(rows):
        if row and row[0].endswith("multiple comparisons test"):
            column = row.index("Adjusted P Value")
            values = {}
            for line in rows[i + 1:]:
                if not line or not line[0].strip():
                    break
                a, b = line[0].strip().split(" vs. ")
                values[frozenset((a, b))] = line[column]
            return row[0].removesuffix(" multiple comparisons test").removesuffix("'s"), values
    raise KeyError("multiple comparisons test")


def number(text: str) -> float:
    return float(text.split(" (")[0])


def main() -> None:
    data = pd.read_csv(sys.argv[1])
    raw = Path(sys.argv[2])
    rows = []

    def add(ds, analysis, quantity, pair, mine, theirs, ok, note=""):
        diff = abs(mine - theirs) if theirs is not None else None
        rows.append((ds, analysis, quantity, pair, mine, theirs, diff, ok, note))

    for main_file in sorted(raw.glob("*.main.tsv")):
        sheet = main_file.name.removesuffix(".main.tsv")
        ds, analysis = sheet.split(" ", 1)
        settings, title, stat_label = ANALYSES[analysis]
        x = data[data.dataset == ds]
        groups = list(dict.fromkeys(x.group))
        wide = pd.DataFrame({g: pd.Series(x.value[x.group == g].to_numpy()) for g in groups})
        result = StatsEngine(PrismConfig(**settings)).analyze(wide)
        test, prism_p = comparisons(read_tsv(raw / f"{sheet}.comparisons.tsv"))
        vs_control = analysis.endswith(("ctrl", "Dunnett", "T3"))
        assert result.control_group == (groups[0] if vs_control else None), (sheet, result.control_group)
        assert len(result.pairs) == len(prism_p), (sheet, len(result.pairs), len(prism_p))

        overall = section(read_tsv(main_file), title)
        exact = overall.get("Exact or approximate P value?") == "Exact"
        stat = number(overall[stat_label])
        add(ds, analysis, stat_label.split(" (")[0], "", result.omnibus_statistic, stat,
            abs(result.omnibus_statistic - stat) <= STAT_RTOL * abs(stat))
        p = float(overall["P value"])
        if exact:
            add(ds, analysis, "overall P", "", result.omnibus_p, p, None,
                "Prism: exact P; XSTARS: chi-square approximation")
        else:
            add(ds, analysis, "overall P", "", result.omnibus_p, p, abs(result.omnibus_p - p) <= 1e-12)
        if "Geisser-Greenhouse's epsilon" in overall:
            eps = float(overall["Geisser-Greenhouse's epsilon"])
            add(ds, analysis, "GG epsilon", "", result.sphericity_epsilon, eps,
                abs(result.sphericity_epsilon - eps) <= STAT_RTOL * eps)
        if title == "ANOVA summary":
            bf = float(section(read_tsv(main_file), "Brown-Forsythe test")["P value"])
            add(ds, analysis, "Brown-Forsythe P", "", result.variance_p, bf, abs(result.variance_p - bf) <= 1e-12)

        tol = P_TOL.get(test, 1e-9)
        for pair in result.pairs:
            text = prism_p[frozenset((pair.group_a, pair.group_b))]
            label = f"{pair.group_a} vs {pair.group_b}"
            if text.startswith(">"):
                add(ds, analysis, f"{test} P", label, pair.p_value, float(text[1:]),
                    pair.p_value >= float(text[1:]) - 1e-12, "Prism: >" + text[1:])
            elif text.startswith("<"):
                add(ds, analysis, f"{test} P", label, pair.p_value, float(text[1:]),
                    pair.p_value < float(text[1:]), "Prism: <" + text[1:])
            else:
                add(ds, analysis, f"{test} P", label, pair.p_value, float(text),
                    abs(pair.p_value - float(text)) <= tol)

    out = pd.DataFrame(rows, columns=["dataset", "analysis", "quantity", "comparison", "xstars", "prism",
                                      "abs_diff", "ok", "note"])
    out.to_csv(sys.argv[3], index=False)
    checked = out[out.ok.notna()]
    summary = checked.groupby("quantity", sort=False).agg(
        n=("ok", "size"), all_ok=("ok", "all"), max_abs_diff=("abs_diff", "max"))
    print(summary.to_string())
    print("TOTAL", len(checked), "checks,", int((~checked.ok.astype(bool)).sum()), "failed;",
          int(out.ok.isna().sum()), "not compared")
    bad = checked[~checked.ok.astype(bool)]
    if len(bad):
        print(bad.to_string())
    print(out[out.ok.isna()][["dataset", "analysis", "xstars", "prism", "note"]].to_string())
    if len(bad):
        sys.exit(1)


if __name__ == "__main__":
    main()
