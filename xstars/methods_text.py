"""A Methods paragraph and a figure legend line for one analysis.

The text says what XSTARS did, in the words a paper's statistics section
uses: how the preset processed the data, how the data are shown, which test
ran and how P values were corrected. It describes the numbers only; whether
*n* counts independent biological replicates is for the person who ran the
experiment to confirm.

Plain functions of an ``xstars.api.Analysis``; nothing here draws or
recomputes anything.
"""

from __future__ import annotations

import math
from typing import Any

from . import __version__
from .config import (
    ANALYSIS_VERSION,
    ErrorBarType,
    ExperimentPreset,
    PrismConfig,
    QPCRErrorSpace,
    ViabilityReadout,
)

_POSTHOC_TEXT = {
    "Tukey": "Tukey's multiple comparisons test",
    "Dunnett": "Dunnett's multiple comparisons test",
    "Games-Howell": "the Games-Howell multiple comparisons test",
    "Dunnett T3": "Dunnett's T3 multiple comparisons test",
    "Holm-Šídák": "the Holm-Šídák multiple comparisons test",
    "Holm": "Holm's multiple comparisons test",
    "Bonferroni": "Bonferroni's multiple comparisons test",
    "Dunn": "Dunn's multiple comparisons test (Bonferroni-corrected)",
}

_TWO_GROUP_TEXT = {
    "Unpaired t-test": "an unpaired two-tailed Student's t-test",
    "Welch's t-test": "an unpaired two-tailed Welch's t-test",
    "Mann-Whitney U": "a two-tailed Mann-Whitney U test",
    "Paired t-test": "a two-tailed paired t-test",
    "Wilcoxon signed-rank": "a two-tailed Wilcoxon matched-pairs signed-rank test",
}

_OMNIBUS_TEXT = {
    "One-way ANOVA": "one-way ANOVA",
    "Welch's ANOVA": "Welch's one-way ANOVA",
    "Kruskal-Wallis": "the Kruskal-Wallis test",
    "Friedman": "the Friedman test",
    "Repeated-measures ANOVA (Geisser-Greenhouse)": (
        "one-way repeated-measures ANOVA with the Geisser-Greenhouse correction"
    ),
}

_ELISA_FITS = {
    "four_pl": "four-parameter logistic (4PL)",
    "three_pl": "three-parameter logistic (3PL)",
    "linear": "linear",
    "log_linear_reg": "log-linear regression",
    "interpolation": "point-to-point interpolation",
}


def _p(value: float) -> str:
    return f"{value:g}"


def group_counts(data: Any) -> dict[str, int]:
    """Non-missing values per group (column) of a processed-data frame."""
    return {str(column): int(data[column].notna().sum()) for column in data.columns}


def _n_text(counts: dict[str, int], paired_rows: int | None) -> str:
    if paired_rows:
        return f"n = {paired_rows} matched sets"
    values = sorted(set(counts.values()))
    if not values:
        return ""
    if len(values) == 1:
        return f"n = {values[0]} per group"
    return f"n = {values[0]}-{values[-1]} per group"


def _processing(settings: PrismConfig, *, target: str, reference: str,
                standard_curve: Any) -> str:
    preset = settings.experiment_preset
    control = settings.preset_control_group or "the control group"
    if preset is ExperimentPreset.WB:
        if reference:
            what = f"{target} band intensities" if target else "Target band intensities"
            return (f"{what} were normalized to {reference} from the same sample and "
                    f"expressed as fold change relative to the mean of {control}.")
        return f"Band intensities were expressed as fold change relative to the mean of {control}."
    if preset is ExperimentPreset.QPCR:
        gene = f"{target} expression" if target else "Relative expression"
        ref = f", with {reference} as the reference gene" if reference else ""
        return (f"{gene} was calculated with the 2^-ΔΔCt method{ref} and {control} as the "
                "calibrator; statistical tests were run on log2 fold change (-ΔΔCt).")
    if preset is ExperimentPreset.CCK8:
        readout = ("inhibition (%)" if settings.preset_readout is ViabilityReadout.INHIBITION
                   else "viability (%)")
        blank = settings.preset_blank_group
        corrected = f"corrected for the blank ({blank}) and " if blank else ""
        text = f"Absorbance was {corrected}expressed as {readout} relative to {control}."
        if settings.preset_fit_ic50 or settings.preset_dose_figure.shows_curve:
            text += " IC50 was estimated from a dose-response curve fit."
        return text
    if preset is ExperimentPreset.ELISA:
        method = getattr(standard_curve, "method", "")
        fit = _ELISA_FITS.get(method, "")
        model = f"a {fit} standard curve" if fit else "the standard curve"
        return f"Concentrations were interpolated from {model}."
    return ""


def _shown_as(settings: PrismConfig, n_text: str) -> str:
    spread = "SD" if settings.error_bar is ErrorBarType.SD else "SEM"
    if (settings.experiment_preset is ExperimentPreset.QPCR
            and settings.preset_qpcr_error_space is QPCRErrorSpace.LOG):
        shown = f"Fold changes are shown as geometric mean with back-transformed {spread}"
    else:
        shown = f"Data are shown as mean ± {spread}"
    return f"{shown} ({n_text})." if n_text else f"{shown}."


def _tests(stats: Any) -> str:
    method = stats.method or ""
    if stats.omnibus_test is None:
        test = _TWO_GROUP_TEXT.get(method, method)
        exact = " Exact P values were computed." if stats.p_exact else ""
        return f"The two groups were compared with {test}.{exact}" if test else ""
    omnibus = _OMNIBUS_TEXT.get(stats.omnibus_test, stats.omnibus_test)
    _, _, posthoc = method.partition(" + ")
    follow = _POSTHOC_TEXT.get(posthoc, posthoc)
    if stats.control_group:
        family = f"comparing each group with {stats.control_group}"
    else:
        family = "comparing all pairs of groups"
    text = f"Groups were compared with {omnibus}"
    if follow:
        text += f", followed by {follow} {family}"
    text += "."
    if stats.p_exact:
        text += " Exact P values were computed for the rank test."
    return text


def methods_paragraph(analysis: Any, *, reference: str = "", standard_curve: Any = None,
                      version: str = __version__) -> str:
    """One English paragraph for the statistics section of a Methods.

    *analysis* is an ``xstars.api.Analysis``. *reference* names the WB
    reference protein or qPCR reference gene when one was used.
    """
    settings: PrismConfig = analysis.settings
    stats = analysis.stats
    parts = [
        _processing(settings, target=analysis.name, reference=reference,
                    standard_curve=standard_curve),
        _shown_as(settings, _n_text(group_counts(analysis.data), stats.paired_rows)),
    ]
    if stats.ordinal:
        parts.append("Values were analysed as ordinal scores.")
    parts.append(_tests(stats))
    alpha = settings.alpha if math.isfinite(settings.alpha) else 0.05
    parts.append(f"P ≤ {_p(alpha)} was considered statistically significant.")
    parts.append(
        f"Statistics and figures were produced with XSTARS {version} "
        f"(analysis rules {settings.analysis_version or ANALYSIS_VERSION})."
    )
    return " ".join(part for part in parts if part)


def significance_legend(settings: PrismConfig, *, show_ns: bool | None = None) -> str:
    """The line a figure legend needs to explain the stars."""
    # The levels the stars follow (stats_engine._stars): one star only
    # appears when alpha is above 0.01.
    alpha = settings.alpha if math.isfinite(settings.alpha) else 0.05
    levels = [("**", 0.01), ("***", 0.001), ("****", 0.0001)]
    if alpha > 0.01:
        levels.insert(0, ("*", alpha))
    text = "; ".join(f"{stars} P ≤ {_p(level)}" for stars, level in levels)
    ns = settings.show_ns if show_ns is None else show_ns
    return text + ("; ns, not significant." if ns else ".")
