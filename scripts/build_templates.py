"""Build XSTARS_Templates.xlsx, the example workbook users start from.

Every sheet is a worked example: a data block, the button to click and what
XSTARS does with it. The "Start Here" sheet is the workbook's README.

    pip install openpyxl
    python scripts/build_templates.py            # writes XSTARS_Templates.xlsx

The statistics each example promises are checked against the engine in
tests/test_templates.py, so keep EXPECTED in step with the text.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "XSTARS_Templates.xlsx"
VERSION = "1.8.1"
# 1.8 features stay marked as 1.8.0; a later patch bump keeps that label.
NEW_IN = "1.8.0"
REPO_URL = "https://github.com/Frankkk1912/xstars"
# Columns from one example to the next, so results do not run into each other.
BLOCK_COLUMNS = 9
FONT_SIZE = 12
ROW_HEIGHT = 20


@dataclass
class Block:
    """One example: a title, the steps, then a table with a header row."""

    title: str
    steps: list[str]
    header: list[str]
    rows: list[list]
    column: int = 0  # first column (1 = A), set by build()
    new: bool = False
    preset: str | None = None  # the preset ``expected`` runs with, as xstars.api names it
    # (settings, method) XSTARS should report for the table as it stands,
    # with the config fields given; see tests/test_templates.py
    expected: list[tuple[dict, str]] = field(default_factory=list)
    # Data Check finding kinds the text promises (None = not a Data Check example)
    findings: list[str] | None = None


@dataclass
class Sheet:
    name: str
    intro: str
    blocks: list[Block]
    new: bool = False
    link: tuple[str, str] | None = None  # (text, address) to read more, on row 3


def _columns(table: dict[str, list]) -> tuple[list[str], list[list]]:
    """A column-wise table as a header and rows (short columns padded)."""
    header = list(table)
    length = max(len(v) for v in table.values())
    rows = [[table[h][i] if i < len(table[h]) else None for h in header]
            for i in range(length)]
    return header, rows


# Shared data
CONTROL = [10.2, 9.8, 11.1, 10.5, 9.6, 10.9, 11.3, 10.0]
TREATMENT_A = [13.5, 14.2, 12.8, 14.6, 13.1, 15.0, 13.9, 14.4]
TREATMENT_B = [11.6, 12.3, 12.9, 11.6, 10.8, 14.9, 11.8, 12.4]

WB_LABELED = [
    ["Target-A", 12000, 28000, 6500],
    ["Target-A", 15000, 31000, 7200],
    ["Target-A", 11500, 26500, 5800],
    ["Target-B", 8000, 12000, 4000],
    ["Target-B", 9200, 13500, 3800],
    ["Target-B", 7800, 11000, 4200],
    ["GAPDH", 45000, 44000, 43000],
    ["GAPDH", 47000, 46000, 45000],
    ["GAPDH", 43000, 43500, 42500],
]
QPCR_LABELED = [
    ["IL-6", 25.0, 20.5, 23.8],
    ["IL-6", 25.5, 21.0, 24.2],
    ["IL-6", 25.2, 20.8, 24.0],
    ["TNF-a", 28.0, 24.0, 27.5],
    ["TNF-a", 28.4, 24.5, 27.8],
    ["TNF-a", 27.7, 24.2, 27.2],
    ["GAPDH", 18.0, 18.1, 18.0],
    ["GAPDH", 18.2, 17.9, 18.3],
    ["GAPDH", 17.8, 18.0, 17.9],
]
LETTERS_ROWS = [
    [12.9, 16.0, 12.6, 18.5, 14.1],
    [13.2, 15.0, 16.2, 18.9, 13.7],
    [12.2, 13.4, 14.1, 18.9, 12.7],
    [13.1, 15.6, 16.5, 18.6, 14.4],
    [11.2, 13.7, 15.0, 18.9, 11.8],
]
# Day × dose, 4 wells per cell (synthetic)
TWO_WAY_ROWS = [
    ["Day 1", 0.95, 0.91, 1.38],
    ["Day 1", 0.87, 1.29, 1.41],
    ["Day 1", 0.96, 1.12, 1.49],
    ["Day 1", 1.34, 0.94, 1.43],
    ["Day 3", 1.11, 1.47, 2.33],
    ["Day 3", 1.11, 1.63, 2.14],
    ["Day 3", 1.05, 1.55, 2.2],
    ["Day 3", 1.05, 1.41, 2.22],
    ["Day 7", 1.12, 2.09, 2.9],
    ["Day 7", 1.18, 2.02, 2.98],
    ["Day 7", 1.08, 2.11, 2.88],
    ["Day 7", 1.21, 2.19, 2.9],
]
TWO_COLUMN_ROWS = [
    ["Liver", 3.97, 2.76],
    ["Liver", 4.26, 1.86],
    ["Liver", 4.1, 2.17],
    ["Liver", 4.32, 2.13],
    ["Liver", 3.88, 2.6],
    ["Kidney", 2.6, 2.58],
    ["Kidney", 3.04, 2.85],
    ["Kidney", 3.16, 3.0],
    ["Kidney", 3.5, 2.54],
    ["Kidney", 4.1, 3.18],
    ["Heart", 2.37, 1.53],
    ["Heart", 2.46, 1.03],
    ["Heart", 2.72, 1.37],
    ["Heart", 2.44, 1.37],
    ["Heart", 2.42, 1.71],
]
# Three membranes that transferred very differently (synthetic)
WB_PAIRED = [
    ["Target", 12400, 20900, 8900, 18800],
    ["Target", 13100, 22000, 8100, 19700],
    ["Target", 11000, 19900, 7000, 17000],
    ["GAPDH", 41200, 40100, 42600, 41800],
    ["GAPDH", 23800, 24500, 23100, 24900],
    ["GAPDH", 52400, 50900, 53800, 51600],
]
# Long tables for Transform Data (1.8, synthetic)
LONG_TWO_FACTOR = (
    ["Day", "Genotype", "Value"],
    [["Day 1", "WT", 1.02], ["Day 1", "WT", 0.95], ["Day 1", "WT", 1.08],
     ["Day 1", "KO", 0.71], ["Day 1", "KO", 0.78], ["Day 1", "KO", 0.66],
     ["Day 3", "WT", 1.86], ["Day 3", "WT", 1.95], ["Day 3", "WT", 1.79],
     ["Day 3", "KO", 1.12], ["Day 3", "KO", 1.05], ["Day 3", "KO", 1.21]],
)
LONG_PAIRED = [
    ["M1", "Pre", 24.1], ["M2", "Pre", 22.8], ["M3", "Pre", 25.3], ["M4", "Pre", 23.6],
    ["M1", "Post", 21.9], ["M2", "Post", 21.2], ["M3", "Post", 23.0], ["M4", "Post", 21.7],
]
ELISA_STANDARDS = (
    [0, 15.6, 31.2, 62.5, 125, 250, 500, 1000],
    [
        [0.052, 0.108, 0.198, 0.385, 0.710, 1.245, 1.850, 2.180],
        [0.048, 0.112, 0.205, 0.392, 0.725, 1.260, 1.870, 2.195],
        [0.055, 0.105, 0.192, 0.378, 0.698, 1.232, 1.835, 2.168],
    ],
)


def _sheets() -> list[Sheet]:
    sheets: list[Sheet] = []

    h, r = _columns({"Control": CONTROL, "Treatment_A": TREATMENT_A})
    two = Block(
        "Two groups",
        [
            "1. Select the table, header row included.",
            "2. XSTARS tab → Run Analysis → OK.",
            "Auto runs an Unpaired t-test.",
        ],
        h, r,
        expected=[({}, "Unpaired t-test")],
    )
    h, r = _columns({"Control": CONTROL, "Treatment_A": TREATMENT_A,
                     "Treatment_B": TREATMENT_B})
    three = Block(
        "Three groups, one of them a control",
        [
            "1. Select the table → Run Analysis → OK.",
            "Auto runs One-way ANOVA + Dunnett, each group vs Control:",
            "a group named Control, Vehicle, Sham, DMSO … is the control.",
            "2. Run again with Chart type Violin or Line, or Compare: All pairs.",
        ],
        h, r,
        expected=[({}, "One-way ANOVA + Dunnett")],
    )
    sheets.append(Sheet(
        "Basics",
        "One column per group, one row per replicate, group names in the "
        "first row. Groups may have different numbers of values.",
        [two, three],
    ))

    day1 = [100, 85, 120, 92, 110, 97]
    day3 = [118, 99, 134, 108, 121, 115]
    day7 = [135, 117, 160, 121, 143, 130]
    h, r = _columns({"Day 1": day1, "Day 3": day3})
    paired_two = Block(
        "Paired, two time points: each row is one mouse",
        [
            "1. Select → Run Analysis → OK: Unpaired t-test.",
            "2. Run Analysis again, Statistics → tick Paired → OK:",
            "Paired t-test. A line joins each mouse's two values, and",
            "pairing removes the differences between mice.",
        ],
        h, r,
        expected=[({}, "Unpaired t-test"), ({"paired": True}, "Paired t-test")],
    )
    h, r = _columns({"Day 1": day1, "Day 3": day3, "Day 7": day7})
    paired_three = Block(
        "Paired, three time points",
        [
            "Statistics → tick Paired → OK: Repeated-measures ANOVA",
            "+ paired t-tests (Holm), with a line for each mouse.",
            "Without Paired: One-way ANOVA + Tukey.",
        ],
        h, r,
        expected=[({}, "One-way ANOVA + Tukey"),
                  ({"paired": True},
                   "Repeated-measures ANOVA (Geisser-Greenhouse) + Holm")],
    )
    h, r = _columns({"Control": [5.1, 5.3, 4.9, 5.2, 5.0, 5.1],
                     "Treatment": [7.9, 12.4, 6.1, 10.8, 15.2, 8.3]})
    unequal = Block(
        "Unequal SDs: choose Welch's t-test yourself",
        [
            "Auto runs the Unpaired t-test, as GraphPad Prism does, even",
            "when the SDs differ. Here they clearly do (Treatment varies",
            "much more), so pick the test yourself:",
            "Statistics → Test → Welch's t-test → OK.",
            "Chosen by then says User (Auto: Unpaired t-test).",
        ],
        h, r,
        expected=[({}, "Unpaired t-test"),
                  ({"stats_method": "welch"}, "Welch's t-test")],
    )
    letters = Block(
        "Letters (a, b, ab) instead of brackets",
        [
            "Five groups give ten comparisons: too many brackets.",
            "Statistics → Annotation Format → Letters → OK.",
            "Groups that share a letter do not differ (P > 0.05). T4",
            "is bc: not different from T1 and T2, nor from Control.",
            "Letters compare all pairs (Tukey) and add no test of",
            "their own: they show the same P values as the brackets.",
        ],
        ["Control", "T1", "T2", "T3", "T4"],
        LETTERS_ROWS,
        new=True,
        expected=[({"annotation_format": "letters"}, "One-way ANOVA + Tukey")],
    )
    sheets.append(Sheet(
        "Statistics",
        "The Statistics tab of Run Analysis: Data type, Test, Post-hoc, "
        "Compare, Paired and Annotation Format.",
        [paired_two, paired_three, unequal, letters],
    ))

    grouped = Block(
        "Two factors: day × dose",
        [
            "First column = clusters (Day); the other columns = series.",
            "1. Select → Run Analysis → Figure → Grouped Chart: tick",
            "\"One chart, first column = clusters\" → OK.",
            "Two-way ANOVA: day, dose and their interaction; then each",
            "dose vs Control within a day (Dunnett).",
            "2. Again with Annotation Format → Letters, and tick",
            "\"Letters between clusters (A, B)\" to compare the days too.",
            "3. \"Swap rows and columns\" makes the doses the clusters.",
        ],
        ["Day", "Control", "Low", "High"], TWO_WAY_ROWS,
        new=True,
        expected=[
            ({"grouped_chart": True}, "Two-way ANOVA + Dunnett"),
            ({"grouped_chart": True, "annotation_format": "letters",
              "cluster_letters": True}, "Two-way ANOVA + Tukey"),
        ],
    )
    two_columns = Block(
        "Two columns: WT vs KO in each tissue",
        [
            "Select → Run Analysis → Figure → tick Grouped Chart → OK.",
            "One comparison per tissue, corrected over all tissues",
            "together (Šídák), as GraphPad Prism does.",
            "Kidney is ns: the KO acts in liver and heart only, and the",
            "interaction in the ANOVA table says so.",
        ],
        ["Tissue", "WT", "KO"], TWO_COLUMN_ROWS,
        new=True,
        expected=[({"grouped_chart": True}, "Two-way ANOVA + Šídák")],
    )
    genes = Block(
        "Several genes in one figure (qPCR)",
        [
            "1. Select → Experiment Presets → qPCR.",
            "2. Figure → tick Grouped Chart → OK: one figure, each gene",
            "a cluster, fold change with GAPDH as the reference.",
            "Genes are separate experiments, so each is tested on its",
            "own (Each cluster separately). Western Blot works alike.",
        ],
        ["Gene", "Control", "LPS", "LPS+Dex"], QPCR_LABELED,
        new=True,
        preset="qpcr",
        expected=[({"grouped_chart": True}, "One-way ANOVA + Dunnett")],
    )
    sheets.append(Sheet(
        "Grouped Chart",
        "One figure with clusters of bars: a table whose first column names the "
        "clusters. Rows with the same name are replicates.",
        [grouped, two_columns, genes], new=True,
    ))

    h, r = _columns({
        "Sham": [0, 0, 1, 0, 1, 0, 0, 1],
        "Model": [3, 4, 3, 3, 4, 2, 3, 4],
        "Model+Drug": [2, 1, 2, 2, 1, 2, 3, 1],
    })
    scores = Block(
        "Injury score 0–4, three groups",
        [
            "1. Select → Run Analysis. Under Statistics: Data type",
            "Auto-detect, Test Auto (Kruskal-Wallis), and the line",
            "\"Ordinal data detected, using rank tests.\"",
            "2. OK: Kruskal-Wallis + Dunn, each group vs Sham. The table",
            "has a Data type row: Ordinal (detected: 5 distinct whole",
            "numbers, 0–4).",
            "3. Set Data type to Continuous to compare with ANOVA.",
        ],
        h, r,
        expected=[({}, "Kruskal-Wallis + Dunn"),
                  ({"data_type": "continuous"}, "One-way ANOVA + Dunnett")],
    )
    h, r = _columns({
        "Sham": [0, 0.5, 0, 0.5, 0, 0, 0.5, 1],
        "Model": [2, 2.5, 3, 2.5, 2, 3, 2.5, 3],
    })
    halves = Block(
        "Half-point histology score, two groups",
        [
            "Scores in steps of 0.5 count too.",
            "Run Analysis → OK: Mann-Whitney.",
        ],
        h, r,
        expected=[({}, "Mann-Whitney U")],
    )
    h, r = _columns({"Control": [12, 15, 9], "Treatment": [30, 27, 33]})
    counts = Block(
        "Not scores: colony counts",
        [
            "Whole numbers, but no value repeats,",
            "so they stay continuous: Unpaired t-test.",
            "Data type → Ordinal (scores) forces the rank tests.",
        ],
        h, r,
        expected=[({}, "Unpaired t-test"),
                  ({"data_type": "ordinal"}, "Mann-Whitney U")],
    )
    sheets.append(Sheet(
        "Scores",
        "Scores and grades get the rank tests. Values look like scores when "
        "all are whole numbers or halves, there are at most 10 different "
        "values, and at least half of them repeat another one.",
        [scores, halves, counts],
    ))

    h, r = _columns({
        "Vehicle": [1.00, 1.12, 0.94, 1.05, 0.89, 1.08],
        "Drug_A": [1.62, 1.85, 1.48, 1.71, 1.93, 1.57],
        "Drug_B": [1.34, 1.21, 1.47, 1.29, 1.40, 1.18],
        "Drug_A+B": [2.41, 2.18, 2.66, 2.30, 2.52, 2.25],
    })
    look = Block(
        "Style, Size and Palette",
        [
            "1. Reset Settings, then select → Quick Run: the default look",
            "(Tint, Standard, XSTARS).",
            "2. XSTARS tab → Figure: Style → Solid, Size → Slides,",
            "Palette → NPG. Each choice is saved at once.",
            "3. Quick Run again: filled bars, larger text, NPG colors.",
            "4. Style → Frame On draws a box around the plot.",
            "5. Run Analysis → Theme shows the same four choices.",
            "6. Reset Settings goes back to all the defaults.",
        ],
        h, r,
        expected=[({}, "One-way ANOVA + Dunnett")],
    )
    sheets.append(Sheet(
        "Figure Look",
        "The Figure group on the ribbon changes how the next figures look.",
        [look],
    ))

    clean = Block(
        "Nothing to report",
        [
            "1. Select the table → Tools → Data Check.",
            "2. \"No repeated groups or values found.\"",
            "The check changes nothing in the sheet and no",
            "statistics; an analysis does not run it.",
        ],
        *_columns({"Control": CONTROL, "Drug_A": TREATMENT_A, "Drug_B": TREATMENT_B}),
        findings=[],
    )
    reordered = Block(
        "Pasted twice, in another order",
        [
            "Drug_B holds Drug_A's eight values, shuffled.",
            "Data Check: \"Drug_A and Drug_B hold the same 8 values",
            "in a different order.\" Compare with the lab record.",
        ],
        *_columns({"Control": CONTROL, "Drug_A": TREATMENT_A,
                   "Drug_B": [14.2, 13.5, 14.6, 12.8, 15.0, 13.1, 14.4, 13.9]}),
        findings=["reordered"],
    )
    offset = Block(
        "One group = another + a constant",
        [
            "Drug_B is Drug_A + 1.5 in every row.",
            "Data Check: \"Drug_B = Drug_A + 1.5 in every row.\"",
            "It finds × a constant too, also after rounding.",
        ],
        *_columns({"Control": CONTROL, "Drug_A": TREATMENT_A,
                   "Drug_B": [round(v + 1.5, 1) for v in TREATMENT_A]}),
        findings=["offset"],
    )
    sheets.append(Sheet(
        "Data Check",
        "Tools → Data Check looks for numbers that may have been entered "
        "twice. A finding is a prompt to check the record, not a verdict.",
        [clean, reordered, offset],
    ))

    h, r = ["Control", "Treatment_A", "Treatment_B"], [
        [12000, 28000, 6500], [15000, 31000, 7200], [11500, 26500, 5800],
        [13200, 29200, 6900], [14100, 27800, 7500], [12800, 30500, 6100],
    ]
    wb_simple = Block(
        "Band intensity, one protein",
        [
            "1. Select → Experiment Presets → Western Blot.",
            "2. Fold change is relative to Control (the first column).",
        ],
        h, r,
    )
    wb_labeled = Block(
        "Several proteins + a reference",
        [
            "First column = protein name. GAPDH, β-actin, tubulin … are",
            "recognised as the reference (change it in the settings window).",
            "Select → Western Blot: one fold-change figure per protein,",
            "normalised to the reference.",
        ],
        ["Protein", "Control", "Treatment_A", "Treatment_B"], WB_LABELED,

    )
    wb_paired = Block(
        "One experiment per row",
        [
            "Row 1 of Target and row 1 of GAPDH = membrane 1, and so on.",
            "1. Select → Western Blot → One experiment per row → OK.",
            "Each row is divided by its own Control (= 1), and the",
            "ratios are tested on the log scale, matched by row.",
            "2. Independent samples finds nothing: the membranes",
            "differ more from each other than the drugs do.",
        ],
        ["Protein", "Control", "Drug_A", "Drug_B", "Drug_A+B"], WB_PAIRED,
        new=True,
        preset="wb",
        expected=[
            ({"preset_wb_matched": True},
             "Repeated-measures ANOVA (Geisser-Greenhouse) + Holm"),
            ({}, "One-way ANOVA + Dunnett"),
        ],
    )
    sheets.append(Sheet("WB", "Western Blot: band intensities to fold change.",
                        [wb_simple, wb_labeled, wb_paired],
                        link=("Which replicate option fits my blots? Read the article · "
                              "WB 的重复怎么选？看这篇文章",
                              "https://xstars.figvela.com/blog/wb-replicates/")))

    delta = Block(
        "ΔCt input",
        ["1. Select → Experiment Presets → qPCR.",
         "2. Input format: ΔCt."],
        ["Control", "siRNA", "OE"],
        [[5.2, 8.1, 2.3], [4.8, 7.6, 2.8], [5.5, 8.4, 2.1],
         [5.1, 7.9, 2.5], [4.9, 8.0, 2.6], [5.3, 7.7, 2.4]],

    )
    raw = Block(
        "Raw Ct input: one gene + a reference",
        ["First column = gene name; GAPDH rows = reference.",
         "Select → qPCR: ΔCt to GAPDH, then 2^(−ΔΔCt) vs Control."],
        ["Gene", "Control", "siRNA", "OE"],
        [["Target", 22.5, 25.8, 19.6], ["Target", 23.1, 26.2, 20.1],
         ["Target", 22.8, 25.5, 19.8], ["GAPDH", 17.3, 17.4, 17.2],
         ["GAPDH", 18.0, 17.9, 17.8], ["GAPDH", 17.5, 17.6, 17.5]],
    )
    q_labeled = Block(
        "Several genes + a reference",
        ["First column = gene name; GAPDH, ACTB, 18S, U6 … = reference.",
         "Select → qPCR: one 2^(−ΔΔCt) figure per gene."],
        ["Gene", "Control", "LPS", "LPS+Dex"], QPCR_LABELED,

    )
    sheets.append(Sheet("qPCR", "qPCR: ΔΔCt to 2^(−ΔΔCt) fold change.",
                        [delta, raw, q_labeled]))

    cck8 = Block(
        "CCK-8 viability (OD values)",
        [
            "1. Select → Experiment Presets → CCK-8.",
            "2. Control = Control, Blank = Blank. Doses are read from the",
            "headers (0.1uM, 10 µM, 5 µg/mL …).",
            "3. Choose viability or inhibition, Dose-response curve and",
            "Calculate IC50 in the CCK-8 window.",
        ],
        ["Blank", "Control", "0.1uM", "1uM", "10uM", "100uM"],
        [[0.08, 1.52, 1.45, 1.10, 0.65, 0.22],
         [0.09, 1.48, 1.42, 1.05, 0.60, 0.18],
         [0.07, 1.55, 1.48, 1.15, 0.70, 0.25],
         [0.10, 1.50, 1.44, 1.08, 0.62, 0.20],
         [0.08, 1.47, 1.40, 1.12, 0.68, 0.23],
         [0.09, 1.53, 1.46, 1.07, 0.63, 0.19]],

    )
    sheets.append(Sheet("CCK8", "CCK-8, MTT, CellTiter-Glo and similar: "
                        "viability, dose-response curve and IC50.", [cck8]))

    standards_header, standards = ELISA_STANDARDS
    elisa_std = Block(
        "Standards (pg/mL)",
        [
            "Headers = concentrations, rows = OD replicates.",
            "1. Select the standards → Experiment Presets → ELISA.",
            "2. Check the fit, then OK.",
            "3. When asked, select the sample OD table on the right.",
        ],
        standards_header, standards,
    )
    elisa_samples = Block(
        "Sample OD by group",
        ["Concentrations are back-calculated and the groups compared.",
         "Values outside the standards show as <low or >high."],
        ["Control", "Treatment_A", "Treatment_B"],
        [[0.352, 0.890, 1.520], [0.365, 0.875, 1.545], [0.348, 0.905, 1.510],
         [0.370, 0.882, 1.535], [0.355, 0.898, 1.525]],

    )
    sheets.append(Sheet("ELISA", "ELISA: standard curve, sample concentrations "
                        "and a group comparison.", [elisa_std, elisa_samples]))

    # The three smaller presets (1.8): Experiment Presets → More. Synthetic.
    ldh = Block(
        "LDH release (OD 490 nm)",
        ["1. Select → Experiment Presets → More → LDH Cytotoxicity.",
         "2. Spontaneous release = Spontaneous, Maximum release =",
         "   Maximum, Blank = Blank (medium only; found from the names).",
         "Cytotoxicity % = (sample − spontaneous) ÷ (maximum − spontaneous)",
         "× 100. Maximum and Blank are not plotted."],
        ["Blank", "Spontaneous", "Drug_1uM", "Drug_10uM", "Maximum"],
        [[0.061, 0.212, 0.455, 0.802, 1.231],
         [0.058, 0.225, 0.498, 0.851, 1.254],
         [0.064, 0.208, 0.472, 0.829, 1.219],
         [0.060, 0.219, 0.481, 0.815, 1.242]],
        new=True,
    )
    luciferase = Block(
        "Dual luciferase (4 wells per group)",
        ["Top 4 rows: firefly. Bottom 4 rows: Renilla of the same",
         "wells, in the same order.",
         "1. Select → Experiment Presets → More → Dual Luciferase.",
         "Firefly ÷ Renilla per well, then ÷ the Vector mean (Vector = 1).",
         "The mimic halves the signal; mutating its site brings it back."],
        ["Vector", "miR-mimic", "miR-mimic+Mut"],
        [[14590, 7400, 14690], [15550, 8790, 13410], [14070, 7710, 15750],
         [15430, 7270, 14030],
         [5120, 5210, 4980], [4985, 5330, 5040], [5210, 5105, 5115],
         [5060, 5270, 5010]],
        new=True,
    )
    transwell = Block(
        "Transwell: migrated cells per field",
        ["1. Select → Experiment Presets → More → Migration / Invasion /",
         "   Colony. Readout Count: the counts as they are;",
         "   % of control: each value ÷ the Control mean × 100.",
         "Colonies per well work the same way."],
        ["Control", "siRNA_1", "siRNA_2"],
        [[182, 96, 104], [175, 88, 115], [193, 101, 98], [188, 92, 109]],
        new=True,
    )
    wound = Block(
        "Wound healing: wound area (µm²)",
        ["Top 4 rows: 0 h. Bottom 4 rows: 24 h, same wounds, same order.",
         "1. Select → More → Migration / Invasion / Colony.",
         "2. Readout: Wound closure (%) = (A0 − At) ÷ A0 × 100."],
        ["Control", "Drug"],
        [[412000, 405000], [398000, 421000], [425000, 410000], [405000, 399000],
         [151000, 298000], [139000, 322000], [162000, 305000], [147000, 291000]],
        new=True,
    )
    sheets.append(Sheet("More Presets", "LDH cytotoxicity, dual luciferase, and "
                        "migration / invasion / colony formation (Experiment Presets → "
                        "More).", [ldh, luciferase, transwell, wound], new=True))

    t_wb = Block(
        "Western Blot values only",
        ["Select → Tools → Transform Data → Western Blot.",
         "Writes the normalised fold changes, no figure."],
        ["Protein", "Control", "Treatment_A", "Treatment_B"], WB_LABELED,

    )
    t_q = Block(
        "qPCR values only",
        ["Select → Tools → Transform Data → qPCR.",
         "Writes ΔΔCt and fold change, no figure."],
        ["Gene", "Control", "LPS", "LPS+Dex"], QPCR_LABELED,

    )
    t_long = Block(
        "Long table → wide (1.8)",
        ["One row per measurement, as plate readers and R write it.",
         "1. Select → Tools → Transform Data → Long → wide.",
         "2. Groups: Genotype, Values: Value, Row names: Day.",
         "Writes Day | WT | KO: ready for a grouped chart."],
        *LONG_TWO_FACTOR,
        new=True,
    )
    t_paired = Block(
        "Paired long table → wide (1.8)",
        ["1. Select → Tools → Transform Data → Long → wide.",
         "2. Pair rows by: Mouse keeps each mouse on one row,",
         "   so Pre and Post stay paired (tick Paired in Run Analysis)."],
        ["Mouse", "Time", "Weight (g)"], LONG_PAIRED,
        new=True,
    )
    t_wide = Block(
        "Wide table → long (1.8)",
        ["1. Select → Tools → Transform Data → Wide → long.",
         "2. Add replicate number to pair the rows again later.",
         "Writes Group | Value, one row per value, for R or other software."],
        ["Control", "Treatment_A", "Treatment_B"],
        [list(row) for row in zip(CONTROL[:4], TREATMENT_A[:4], TREATMENT_B[:4])],
        new=True,
    )
    sheets.append(Sheet("Transform", "Transform Data: the processed values for "
                        "your own plots or tables, and long ↔ wide tables.",
                        [t_wb, t_q, t_long, t_paired, t_wide]))

    curve = Block(
        "Standards (pg/mL)",
        ["1. Select the standards → Tools → Standard Curve.",
         "2. Choose 4PL or linear and tick back-calculation.",
         "3. When asked, select the sample OD table on the right."],
        standards_header, standards,
    )
    samples = Block(
        "Sample OD",
        ["Back-calculated concentrations are written",
         "under the standards."],
        ["Sample_1", "Sample_2", "Sample_3"],
        [[0.352, 0.890, 1.520], [0.365, 0.875, 1.545], [0.348, 0.905, 1.510]],

    )
    sheets.append(Sheet("Standard Curve", "Any standard curve, without "
                        "comparing groups.", [curve, samples]))

    # BCA protein loading (1.8). Synthetic plate: BSA standards in mg/mL,
    # samples diluted 5x and read in duplicate; Sample_6 is too dilute for
    # 2 µg/µL in 100 µL, so its row shows what it can reach instead.
    bca_std = Block(
        "BSA standards (mg/mL)",
        ["1. Select the standards → Experiment Presets → More →",
         "   BCA Protein Loading.",
         "2. Confirm the protocol (built-in: 2 µg/µL in 100 µL, 5× buffer,",
         "   PBS) and click OK. Edit… changes its settings.",
         "3. Select the sample OD table on the right."],
        [0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2],
        [[0.095, 0.188, 0.276, 0.441, 0.594, 0.732, 0.975, 1.180],
         [0.101, 0.182, 0.284, 0.452, 0.587, 0.741, 0.962, 1.195]],
        new=True,
    )
    bca_samples = Block(
        "Sample OD (diluted 5x, 2 wells each)",
        ["The loading table says how many µL of sample,",
         "loading buffer and PBS to mix for each sample.",
         "Tools → Protocols imports and exports your lab's protocol."],
        ["Sample_1", "Sample_2", "Sample_3", "Sample_4", "Sample_5", "Sample_6"],
        [[0.612, 0.655, 0.580, 0.701, 0.534, 0.241],
         [0.598, 0.671, 0.592, 0.688, 0.546, 0.236]],
        new=True,
    )
    sheets.append(Sheet("BCA", "BCA protein assay: equal protein for every "
                        "Western blot lane.", [bca_std, bca_samples], new=True))
    return sheets


SHEETS = _sheets()

RIBBON = [
    ("Analysis", "Run Analysis", False,
     "Opens the settings window: chart, error bars, statistics, look, preset.",
     "打开设置窗口：图表类型、误差线、统计、外观、预设。"),
    ("Analysis", "Quick Run", False,
     "Same as Run Analysis with the last settings, without the window.",
     "沿用上次的设置直接出图，不弹窗口。"),
    ("Experiment Presets", "Western Blot · qPCR · CCK-8 · ELISA", False,
     "Assay workflows: normalisation, fold change, viability, IC50, standard curve.",
     "实验流程：归一化、倍数变化、存活率、IC50、标准曲线。"),
    ("Experiment Presets", "More → BCA Protein Loading", True,
     ("BCA protein assay: sample concentrations and a loading table (µL of sample, "
      "buffer and diluent for equal protein)."),
     "BCA 蛋白定量：样本浓度和上样表（每个样本取多少 µL 蛋白液、缓冲液和稀释液）。"),
    ("Experiment Presets", "More", True,
     ("LDH Cytotoxicity, Dual Luciferase, Migration / Invasion / Colony "
      "(counts, % of control or wound closure)."),
     "LDH 细胞毒性、双荧光素酶、迁移/侵袭/克隆形成（计数、相对对照 % 或划痕愈合率）。"),
    ("Tools", "Transform Data", True,
     ("Writes a preset's processed values without a figure, or turns a long table "
      "wide (and a wide one long). Called Transform Only before 1.8."),
     "只写出预设处理后的数值，不画图；或把长表转成宽表（宽表转长表）。1.8 之前叫 Transform Only。"),
    ("Tools", "Standard Curve", False,
     "Fits a 4PL or linear curve and back-calculates samples.",
     "拟合 4PL 或线性标准曲线并反算样本浓度。"),
    ("Tools", "Protocols", True,
     "Imports, exports and manages protocols: a lab's settings for an experiment, as a file.",
     "导入、导出和管理实验方案：把课题组的实验设置存成文件分享（目前用于 BCA）。"),
    ("Tools", "Data Check", False,
     "Lists groups or rows that may be the same numbers entered twice.",
     "查找可能录了两次的组或行（数据查重）。"),
    ("Tools", "Export Image", False,
     ("Saves the selected figure as PNG, TIFF, SVG or PDF, up to 1200 dpi, "
      "with the data fingerprint."),
     "把选中的图导出为 PNG、TIFF、SVG 或 PDF，最高 1200 dpi，带数据指纹。"),
    ("Figure", "Style", False,
     "Tint (default), Open, Solid; Frame On / Off adds or removes a box.",
     "浅色填充（默认）、空心、实心；Frame On / Off 加或去掉外框。"),
    ("Figure", "Size", False,
     "Paper, Standard (default), Slides: text, lines and points scale together.",
     "论文、标准（默认）、幻灯片：文字、线条和点一起缩放。"),
    ("Figure", "Palette", False,
     "XSTARS (default), Colorblind, Gray, NPG, Lancet, NEJM.",
     "XSTARS（默认）、色盲友好、灰度、NPG、Lancet、NEJM。"),
    ("Figure", "Reset Settings", False,
     "Goes back to all the default settings.",
     "恢复全部默认设置。"),
    ("Help", "About", False, "Shows the version.", "显示版本号。"),
]

SHEET_GUIDE = {
    "Basics": ("Two and three groups: t-test, ANOVA + Dunnett vs Control.",
               "两组与三组：t 检验、ANOVA + Dunnett（与对照比较）。"),
    "Statistics": ("Paired time points with a line per subject, unequal SDs, and letter marks.",
                   "配对的时间点（每个个体连线）、方差不齐，以及字母标记（a、b、ab）。"),
    "Grouped Chart": ("Two-way ANOVA (day × dose, tissue × genotype), several genes in one figure.",
                      "分组图：双因素方差分析（天数 × 剂量、组织 × 基因型），多个基因画在一张图里。"),
    "Scores": ("Injury and histology scores: Auto picks the rank tests.",
               "损伤、病理评分：Auto 自动改用秩和检验。"),
    "Figure Look": ("Style, Size and Palette from the ribbon.",
                    "用功能区的 Style、Size、Palette 改变图的外观。"),
    "Data Check": ("Numbers that may have been entered twice.",
                   "数据查重：可能录了两次的数字。"),
    "WB": ("Band intensity to fold change, with a reference protein; one experiment per row.",
           "条带灰度到倍数变化，含内参蛋白；每行一次实验的配对分析。"),
    "qPCR": ("ΔCt, raw Ct, and several genes with a reference gene.",
             "ΔCt、原始 Ct，以及多基因加内参基因。"),
    "CCK8": ("Viability or inhibition, dose-response curve and IC50.",
             "存活率或抑制率、剂量反应曲线和 IC50。"),
    "ELISA": ("Standard curve, sample concentrations and group comparison.",
              "标准曲线、样本浓度和组间比较。"),
    "More Presets": ("LDH cytotoxicity, dual luciferase, Transwell, colonies, wound healing.",
                     "LDH 细胞毒性、双荧光素酶、Transwell、克隆形成、划痕愈合。"),
    "Transform": ("Processed WB and qPCR values without a figure; long ↔ wide tables.",
                  "只要 WB、qPCR 的处理结果，不画图；长表与宽表互转。"),
    "Standard Curve": ("Any standard curve and back-calculation.",
                       "任意标准曲线与反算。"),
    "BCA": ("Protein assay to a loading table: equal protein in every lane.",
            "BCA 蛋白定量到上样表：每个泳道的蛋白量一致。"),
}

STATISTICS = [
    ("Test", False,
     ("Lists the tests by name for the number of groups and Paired; Auto shows "
     "its pick, e.g. Auto (One-way ANOVA)."),
     "直接写出检验名称，Auto 后面括号里是它会用的检验。"),
    ("Data type", False,
     ("Auto-detect (default), Continuous, Ordinal (scores). On scores Auto runs "
     "the rank tests and shows: \"Ordinal data detected, using rank tests. "
     "Set Data type to Continuous for ANOVA.\""),
     "自动识别（默认）、连续、等级评分。识别为评分时 Auto 用秩和检验，并在下方提示一行。"),
    ("Post-hoc", False,
     "Only the tests that fit the other choices; no uncorrected option.",
     "只列出与其他选项匹配的事后检验。"),
    ("Compare", False,
     ("Each group vs the control, or all pairs. A group named Control, Vehicle, "
     "Sham, NC, DMSO, Mock, 对照组 … is taken as the control."),
     "与对照比较或两两比较；名为 Control、Vehicle、Sham、对照组等的组会被认作对照。"),
    ("Paired", False,
     "Each row is one subject or experiment, for any number of groups.",
     "每一行是同一个体或同一次实验。"),
    ("Annotation Format", True,
     "Stars, P values, or letters: groups that share a letter do not differ.",
     "星号、P 值或字母；带有相同字母的组之间差异不显著。"),
    ("Grouped Chart", True,
     ("Two-way ANOVA (default), or each cluster on its own (default for Western blot "
      "and qPCR)."),
     "双因素方差分析（默认），或每簇单独分析（WB 和 qPCR 的默认）。"),
]


def _start_here(ws) -> None:
    """The README sheet: a banner, then sections of label / English / 中文 rows."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    accent, ink, gray, line = "1F4E79", "262B33", "6B7480", "D9DEE5"
    red, link = "C0392B", "0563C1"
    band = PatternFill("solid", fgColor=accent)
    top = Alignment(vertical="center", wrap_text=True)
    rule = Border(bottom=Side(style="thin", color=line))
    heavy = Border(bottom=Side(style="medium", color=accent))
    chars_per_line = 88

    ws.title = "Start Here"
    ws.sheet_view.showGridLines = False
    for col, width in zip("ABCDE", (3, 3, 34, 92, 3)):
        ws.column_dimensions[col].width = width
    row = 2

    def fill_row(r: int, fill, height: float) -> None:
        ws.row_dimensions[r].height = height
        for c in range(2, 5):
            ws.cell(r, c).fill = fill

    fill_row(row, band, 12)
    fill_row(row + 1, band, 38)
    fill_row(row + 2, band, 24)
    fill_row(row + 3, band, 12)
    ws.cell(row + 1, 3, f"XSTARS {VERSION}").font = Font(bold=True, size=24, color="FFFFFF")
    ws.cell(row + 2, 3, "Templates  ·  示例工作簿").font = Font(size=13, color="FFFFFF")
    repo = ws.cell(row + 2, 4, REPO_URL)
    repo.hyperlink = REPO_URL
    repo.font = Font(size=12, color="FFFFFF", underline="single")
    repo.alignment = Alignment(horizontal="right", vertical="center")
    row += 5
    for text, font in [
        (("Every sheet is a worked example. Select a table, header row included, click a "
          "button on the XSTARS tab, and the figure and the statistics appear under the data."),
         Font(size=12, color=ink)),
        (("每个工作表都是一个示例：选中表格（含表头），点 XSTARS 选项卡上的按钮，"
          "图和统计表就会出现在数据下方。"), Font(size=11, color=gray)),
    ]:
        ws.merge_cells(start_row=row, start_column=3, end_row=row, end_column=4)
        cell = ws.cell(row, 3, text)
        cell.font, cell.alignment = font, top
        row += 1

    def section(en: str, zh: str) -> None:
        nonlocal row
        ws.row_dimensions[row].height = 16
        row += 1
        ws.row_dimensions[row].height = 30
        ws.cell(row, 2).fill = band
        ws.cell(row, 3, f"{en}   ·   {zh}").font = Font(bold=True, size=15, color=accent)
        for c in (3, 4):
            ws.cell(row, c).border = heavy
            ws.cell(row, c).alignment = Alignment(vertical="center")
        row += 1

    def group(label: str) -> None:
        nonlocal row
        ws.row_dimensions[row].height = 24
        cell = ws.cell(row, 3, label.upper())
        cell.font = Font(bold=True, size=10, color=gray)
        cell.alignment = Alignment(vertical="bottom")
        row += 1

    def item(label: str, en: str, zh: str, new: bool = False, target: str | None = None,
             url: str | None = None) -> None:
        nonlocal row
        if new:
            ws.cell(row, 2, "★").font = Font(bold=True, color=red)
        cell = ws.cell(row, 3, label)
        cell.font = Font(bold=True, size=12, color=link if target or url else ink,
                         underline="single" if target or url else None)
        if target or url:
            cell.hyperlink = url or f"#'{target}'!A1"
        ws.cell(row, 4, en).font = Font(size=12, color=ink)
        ws.row_dimensions[row].height = 20 * -(-len(en) // chars_per_line) + 2
        ws.cell(row + 1, 4, zh).font = Font(size=11, color=gray)
        ws.row_dimensions[row + 1].height = 20
        for r in (row, row + 1):
            for c in (2, 3, 4):
                ws.cell(r, c).alignment = Alignment(vertical="top", wrap_text=True)
        for c in (3, 4):
            ws.cell(row + 1, c).border = rule
        row += 2

    section(f"New in {NEW_IN}", "新功能")
    for label, target, en, zh in [
        ("Grouped chart", "Grouped Chart",
         "Two factors in one figure, with a two-way ANOVA; or several genes or proteins.",
         "两个因素画在一张图里，做双因素方差分析；多个基因或蛋白也可以放在一张图里。"),
        ("Letters", "Statistics",
         "a, b, ab above each group instead of brackets.",
         "每组上方标 a、b、ab，代替连线。"),
        ("One experiment per row", "WB",
         "For a membrane, or one pass of the lanes, per experiment: log ratios matched by row.",
         "WB 每行是一次独立实验时选 One experiment per row，按行配对，在对数上检验比值。"),
        ("BCA and Protocols", "BCA",
         "Protein assay to a loading table; a lab's settings are saved and shared as a file.",
         "BCA 蛋白定量直接出上样表；课题组的设置可以存成方案文件分享。"),
        ("More presets", "More Presets",
         "LDH cytotoxicity, dual luciferase, migration / invasion / colony formation.",
         "LDH 细胞毒性、双荧光素酶、迁移/侵袭/克隆形成。"),
    ]:
        item(label, en, zh, new=True, target=target)

    section("Three steps", "三步上手")
    for n, en, zh in [
        ("1", "Select the table, header row included.", "选中表格，包括第一行表头。"),
        ("2", ("On the XSTARS tab click Run Analysis to choose the chart and the test, "
               "or Quick Run to repeat the last choices."),
         "在 XSTARS 选项卡点 Run Analysis 选择图表和检验；或点 Quick Run 沿用上次的选择。"),
        ("3", ("The figure and the statistics appear under the data. "
               "Export Image saves the selected figure."),
         "图和统计表出现在数据下方；Export Image 导出选中的图。"),
    ]:
        item(f"Step {n}", en, zh)

    section("Example sheets", "示例表")
    for sheet in SHEETS:
        en, zh = SHEET_GUIDE[sheet.name]
        item(sheet.name, en, zh, new=sheet.new or any(b.new for b in sheet.blocks),
             target=sheet.name)

    section("The XSTARS tab", "功能区")
    current = None
    for name, button, new, en, zh in RIBBON:
        if name != current:
            group(name)
            current = name
        item(button, en, zh, new=new)

    section("Settings window", "设置窗口")
    for tab, en, zh in [
        ("Preset", ("Western Blot, qPCR, CCK-8, ELISA, LDH, dual luciferase, migration, "
                    "and their options."),
         "WB、qPCR、CCK-8、ELISA、LDH、双荧光素酶、迁移及其选项。"),
        ("Statistics", ("Data type, test, post-hoc, comparisons, Paired, brackets, "
                        "star, p-value or letter labels."),
         "数据类型、检验、事后检验、比较方式、配对、显著性标注。"),
        ("Figure", ("Chart type (Bar, Violin, Box, Line), Data points, error bars, "
                    "title, y-axis label, Grouped Chart."),
         "图表类型（Bar、Violin、Box、Line）、Data points（散点）、误差线、标题、纵轴标签、分组图。"),
        ("Theme", "Style, Frame, Bracket feet, Size, Palette.",
         "Style、Frame、Bracket feet（括号短脚）、Size、Palette。"),
        ("Export", "Format, DPI and folder.", "格式、DPI 和保存位置。"),
    ]:
        item(tab, en, zh)

    section("Statistics choices", "统计选项")
    for name, new, en, zh in STATISTICS:
        item(name, en, zh, new=new)

    section("Help and updates", "帮助与更新")
    for label, url, en, zh in [
        ("GitHub", REPO_URL, "Source code, README and documentation.", "源代码、使用说明和文档。"),
        ("Releases", f"{REPO_URL}/releases", "Installers, release notes and this workbook.",
         "安装包、更新说明和本示例工作簿。"),
        ("Issues", f"{REPO_URL}/issues", "Report a problem or ask for a feature.",
         "反馈问题或提出新功能。"),
    ]:
        item(label, en, zh, url=url)

    row += 1
    for text, size in [
        (("Settings are kept between sessions. The test and Data type belong to one data "
          "set and are not kept as defaults."), 11),
        ("设置会保存；但检验方法和 Data type 只对当前数据有效，不作为默认值保存。", 11),
    ]:
        ws.merge_cells(start_row=row, start_column=3, end_row=row, end_column=4)
        cell = ws.cell(row, 3, text)
        cell.font, cell.alignment = Font(size=size, italic=True, color=gray), top
        row += 1
    ws.print_area = f"A1:E{row}"


def build(path: Path = OUTPUT) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    accent = "1F4E79"
    h2 = Font(bold=True, size=15, color=accent)
    bold = Font(bold=True)
    muted = Font(color="595959")
    head_fill = PatternFill("solid", fgColor="DCE6F1")
    note_fill = PatternFill("solid", fgColor="FFF2CC")
    thin = Side(style="thin", color="8EA9C1")
    head_border = Border(bottom=thin)

    wb = Workbook()
    _start_here(wb.active)

    for spec in SHEETS:
        ws = wb.create_sheet(spec.name)
        ws.sheet_view.showGridLines = True
        ws.column_dimensions["A"].width = 3
        ws.cell(1, 2, f"{spec.name}  ★ New in {NEW_IN}" if spec.new else spec.name).font = h2
        ws.cell(2, 2, spec.intro).font = muted
        if spec.link:
            ws.cell(3, 2, spec.link[0]).font = Font(color="0563C1", underline="single")
            ws.cell(3, 2).hyperlink = spec.link[1]
        ws.cell(1, 1).hyperlink = "#'Start Here'!A1"
        ws.cell(1, 1, "←").font = Font(color="0563C1")
        steps = max(len(b.steps) for b in spec.blocks)
        header_row = 4 + 1 + steps + 1
        for k in range(2, 30):
            ws.column_dimensions[get_column_letter(k)].width = 11
        next_column = 2
        for block in spec.blocks:
            c = block.column = next_column
            longest = max(len(t) for t in [block.title, *block.steps])
            span = max(len(block.header), -(-longest // 12))
            # Results under a block take 6 columns, and their text runs on.
            next_column += max(span + 1, BLOCK_COLUMNS)
            ws.cell(4, c, block.title).font = bold
            if block.new and not spec.new:
                ws.cell(3, c, f"★ New in {NEW_IN}").font = Font(bold=True, color="C0392B")
            for k in range(span):
                ws.cell(4, c + k).fill = note_fill
            for i, step in enumerate(block.steps):
                ws.cell(5 + i, c, step).font = muted
            for j, name in enumerate(block.header):
                cell = ws.cell(header_row, c + j, name)
                cell.font = bold
                cell.fill = head_fill
                cell.border = head_border
                letter = get_column_letter(c + j)
                ws.column_dimensions[letter].width = max(
                    ws.column_dimensions[letter].width, len(str(name)) + 3)
            for i, values in enumerate(block.rows):
                for j, value in enumerate(values):
                    if value is not None:
                        ws.cell(header_row + 1 + i, c + j, value)

    # Larger type and rows than Excel's default 11 pt, also for what XSTARS
    # writes into the sheets later (the Normal style).
    for ws in wb.worksheets:
        ws.sheet_format.defaultRowHeight = ROW_HEIGHT
        ws.sheet_format.customHeight = True
        if ws.title == "Start Here":  # sized by _start_here
            continue
        for row_cells in ws.iter_rows():
            for cell in row_cells:
                if cell.value is not None and (cell.font.sz or 11) <= 11:
                    cell.font = cell.font.copy(sz=FONT_SIZE)
    for style in wb._named_styles:
        if style.name == "Normal":
            style.font = Font(name="Calibri", size=FONT_SIZE)

    for ws in wb.worksheets:  # print each sheet one page wide
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True

    wb.properties.creator = "XSTARS"
    wb.properties.lastModifiedBy = "XSTARS"
    wb.properties.title = f"XSTARS {VERSION} Templates"
    wb.active = 0
    wb.save(path)
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT
    print(build(out))
