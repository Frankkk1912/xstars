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
    AnnotationFormat,
    CountReadout,
    ErrorBarType,
    ExperimentPreset,
    PrismConfig,
    QPCRErrorSpace,
    ViabilityReadout,
    WBNormalize,
    matched_wb_rows,
)

_POSTHOC_TEXT = {
    "Tukey": "Tukey's multiple comparisons test",
    "Dunnett": "Dunnett's multiple comparisons test",
    "Games-Howell": "the Games-Howell multiple comparisons test",
    "Dunnett T3": "Dunnett's T3 multiple comparisons test",
    "Holm-Šídák": "the Holm-Šídák multiple comparisons test",
    "Šídák": "Šídák's multiple comparisons test",
    "Holm": "Holm's multiple comparisons test",
    "Bonferroni": "Bonferroni's multiple comparisons test",
    "Dunn": "Dunn's multiple comparisons test (Bonferroni-corrected)",
}

_TWO_GROUP_TEXT = {
    "Unpaired t-test": "an unpaired two-tailed Student's t-test",
    "Welch's t-test": "an unpaired two-tailed Welch's t-test",
    "Mann-Whitney U": "a two-tailed Mann-Whitney U test",
    "Paired t-test": "a two-tailed paired t-test",
    "Ratio paired t-test": (
        "a two-tailed ratio paired t-test (a paired t-test on log-transformed ratios)"
    ),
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


def _n_text(counts: dict[str, int], paired_rows: int | None, experiments: bool = False) -> str:
    if paired_rows:
        return f"n = {paired_rows} {'experiments' if experiments else 'matched sets'}"
    values = sorted(set(counts.values()))
    if not values:
        return ""
    if len(values) == 1:
        return f"n = {values[0]} per group"
    return f"n = {values[0]}-{values[-1]} per group"


def _dose_response(settings: PrismConfig, fit: Any) -> str:
    """What was fitted to the doses, and the IC50 only when there is one."""
    if fit is None:
        return ""
    if fit["method"] == "three_pl":
        fixed = ("bottom fixed at 0%" if settings.preset_readout is ViabilityReadout.INHIBITION
                 else "top fixed at 100%")
        how = f"a three-parameter logistic fit ({fixed})"
    else:
        how = "log-linear interpolation between the tested doses"
    if not settings.preset_fit_ic50:
        return f" The dose-response curve was drawn from {how}."
    if fit["ic50"] is not None:
        return f" The IC50 (concentration giving 50% viability) was estimated from {how}."
    if fit["ic50_text"]:
        return (" Viability did not cross 50% within the tested doses, so the IC50 is given as "
                f"{fit['ic50_text']}{' ' + fit['unit'] if fit['unit'] else ''}.")
    return f" The IC50 could not be determined from {how}."


def _processing(settings: PrismConfig, *, target: str, reference: str,
                standard_curve: Any, dose_response: Any = None) -> str:
    preset = settings.experiment_preset
    control = settings.preset_control_group or "the control group"
    if preset is ExperimentPreset.WB:
        each_row = (matched_wb_rows(settings)
                    and settings.preset_wb_normalize is WBNormalize.EACH_ROW)
        relative = (f"{control} in the same experiment" if each_row
                    else f"the mean of {control}")
        if reference:
            what = f"{target} band intensities" if target else "Target band intensities"
            return (f"{what} were normalized to {reference} from the same sample and "
                    f"expressed as fold change relative to {relative}.")
        return f"Band intensities were expressed as fold change relative to {relative}."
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
        return text + _dose_response(settings, dose_response)
    if preset is ExperimentPreset.LDH:
        spontaneous = settings.preset_control_group or "spontaneous release"
        maximum = settings.preset_max_group or "maximum release"
        return ("Cytotoxicity (%) was calculated from LDH release as (sample - "
                f"spontaneous release) / (maximum release - spontaneous release) × 100, "
                f"with {spontaneous} as spontaneous release and {maximum} as maximum release.")
    if preset is ExperimentPreset.LUCIFERASE:
        return ("Firefly luciferase activity was normalized to Renilla luciferase activity "
                f"of the same well and expressed relative to the mean of {control}.")
    if preset is ExperimentPreset.MIGRATION:
        readout = settings.preset_count_readout
        if readout is CountReadout.RELATIVE:
            text = f"Counts were expressed as a percentage of the mean of {control}."
        elif readout is CountReadout.CLOSURE:
            text = ("Wound closure (%) was calculated as (area at 0 h - area at the later "
                    "time point) / area at 0 h × 100 for each wound.")
        else:
            text = ""
        if settings.preset_aggregate_by_sample:
            if settings.preset_superplot_test.value == "nested":
                extra = (
                    "Fields that share a sample ID were kept in a nested model "
                    "with samples nested in groups; n is the number of samples."
                )
            else:
                how = (
                    "median" if settings.preset_tech_aggregate.value == "median" else "mean"
                )
                extra = (
                    f"Fields that share a sample ID were reduced to the {how} of that "
                    "sample before testing; n is the number of samples."
                )
            return f"{text} {extra}".strip()
        return text
    if preset is ExperimentPreset.SUPERPLOT:
        how = (
            "median" if settings.preset_tech_aggregate.value == "median" else "mean"
        )
        if settings.preset_superplot_test.value == "nested":
            return (
                "Technical measurements were kept in a nested model with biological "
                "replicates nested in groups; n is the number of biological replicates."
            )
        return (
            f"Technical measurements were reduced to the {how} of each biological "
            "replicate before testing; n is the number of biological replicates."
        )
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


def _log_text(stats: Any, method: str) -> str:
    """Names the scale and matching, unless the test's own name already does."""
    if not getattr(stats, "log_ratios", False) or method == "Ratio paired t-test":
        return ""
    return (" Tests were run on log-transformed ratios, matched by "
            "experiment.")


def _tests(stats: Any) -> str:
    method = stats.method or ""
    logs = _log_text(stats, method)
    if stats.omnibus_test is None:
        test = _TWO_GROUP_TEXT.get(method, method)
        exact = " Exact P values were computed." if stats.p_exact else ""
        return f"The two groups were compared with {test}.{exact}{logs}" if test else ""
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
    return text + logs


def _split_method(method: str) -> tuple[str, str]:
    """("one-way ANOVA", "Tukey's multiple comparisons test") from a method name."""
    omnibus, _, posthoc = method.partition(" + ")
    return _OMNIBUS_TEXT.get(omnibus, omnibus), _POSTHOC_TEXT.get(posthoc, posthoc)


def _grouped_tests(stats: Any, settings: PrismConfig) -> str:
    """What ran on a grouped chart: two-way ANOVA, or each cluster on its own."""
    grouped = stats.grouped
    factor, series = grouped.cluster_factor, grouped.series_factor
    # The data columns are "groups" unless the factors were swapped.
    one, many = ("group", "groups") if series == "Group" else (f"{series} level", f"{series} levels")
    if stats.control_group:
        family = f"comparing each {one} with {stats.control_group}"
    else:
        family = f"comparing all pairs of {many}"
    if grouped.mode != "two_way":
        methods = list(dict.fromkeys(item.method for item in grouped.within if item.method))
        if len(methods) != 1:
            return (f"{many[0].upper()}{many[1:]} were compared within each {factor} "
                    f"separately ({stats.method})." + _log_text(stats, stats.method))
        test, follow = _split_method(methods[0])
        if not follow:
            test = _TWO_GROUP_TEXT.get(methods[0], methods[0])
            return (f"Within each {factor} separately, the two {many} were compared with {test}."
                    + _log_text(stats, methods[0]))
        return (f"Within each {factor} separately, {many} were compared with {test}, "
                f"followed by {follow} {family}." + _log_text(stats, methods[0]))
    _, _, posthoc = (stats.method or "").partition(" + ")
    follow = _POSTHOC_TEXT.get(posthoc, posthoc)
    text = (f"Data were analysed by two-way ANOVA with {factor} and {series} as factors and "
            "their interaction (Type III sums of squares)")
    if follow and len(grouped.series) == 2:
        a, b = (stats.control_group, next(s for s in grouped.series if s != stats.control_group)) \
            if stats.control_group else grouped.series
        text += (f", followed by {follow} comparing {b} with {a} within each {factor} on the "
                 f"pooled error of the model, with the comparisons of all {factor} levels as "
                 "one family")
    elif follow:
        text += (f", followed by {follow} {family} within each {factor} on the pooled "
                 f"error of the model, with one family of comparisons per {factor}")
    text += "."
    if settings.cluster_letters and grouped.between_letters:
        text += (f" {factor} levels were compared through estimated marginal means with "
                 "Tukey's multiple comparisons test.")
    return text


def _grouped_counts(grouped: Any) -> dict[str, int]:
    return {
        f"{cluster} / {name}": n
        for cluster, sizes in zip(grouped.clusters, grouped.cell_sizes)
        for name, n in zip(grouped.series, sizes)
    }


def _survival_methods(analysis: Any, *, version: str) -> str:
    settings: PrismConfig = analysis.settings
    stats = analysis.stats
    test = "the log-rank test" if stats.test == "logrank" else "the Gehan–Breslow–Wilcoxon test"
    counts = ", ".join(
        f"{curve.group} n = {curve.n} ({curve.events} events, {curve.censored} censored)"
        for curve in stats.curves
    )
    parts = [
        "Survival was analysed with the Kaplan–Meier method.",
        f"Groups: {counts}.",
        f"Curves were compared with {test}.",
    ]
    if len(stats.curves) >= 3:
        if stats.pairs:
            corr = "Holm" if stats.pairwise_adjust == "holm" else "Bonferroni"
            parts.append(
                f"Pairwise comparisons were made only after a significant overall test, "
                f"with {corr} correction."
            )
        else:
            parts.append("Pairwise comparisons were not made because the overall test was not significant.")
    if stats.hazard_ratios is not None:
        parts.append(
            "The hazard ratio is reported with both the log-rank and Mantel–Haenszel methods; "
            "it assumes proportional hazards."
        )
    parts.append("Median survival 95% confidence intervals use complementary log-log.")
    alpha = settings.alpha if math.isfinite(settings.alpha) else 0.05
    parts.append(f"P ≤ {_p(alpha)} was considered statistically significant.")
    parts.append(
        f"Statistics and figures were produced with XSTARS {version} "
        f"(analysis rules {settings.analysis_version or ANALYSIS_VERSION})."
    )
    return " ".join(parts)


def methods_paragraph(analysis: Any, *, reference: str = "", standard_curve: Any = None,
                      dose_response: Any = None, version: str = __version__) -> str:
    """One English paragraph for the statistics section of a Methods.

    *analysis* is an ``xstars.api.Analysis``. *reference* names the WB
    reference protein or qPCR reference gene when one was used; *standard_curve*
    and *dose_response* are the fits of the ``Result`` it came from.
    """
    settings: PrismConfig = analysis.settings
    stats = analysis.stats
    if getattr(stats, "test", None) in {"logrank", "gehan_breslow_wilcoxon"}:
        return _survival_methods(analysis, version=version)
    grouped = getattr(stats, "grouped", None)
    counts = _grouped_counts(grouped) if grouped is not None else group_counts(analysis.data)
    parts = [
        _processing(settings, target=analysis.name, reference=reference,
                    standard_curve=standard_curve, dose_response=dose_response),
        _shown_as(settings, _n_text(counts, stats.paired_rows, matched_wb_rows(settings))),
    ]
    if stats.ordinal:
        parts.append("Values were analysed as ordinal scores.")
    parts.append(_grouped_tests(stats, settings) if grouped is not None else _tests(stats))
    alpha = settings.alpha if math.isfinite(settings.alpha) else 0.05
    parts.append(f"P ≤ {_p(alpha)} was considered statistically significant.")
    parts.append(
        f"Statistics and figures were produced with XSTARS {version} "
        f"(analysis rules {settings.analysis_version or ANALYSIS_VERSION})."
    )
    return " ".join(part for part in parts if part)


def significance_legend(settings: PrismConfig, *, show_ns: bool | None = None) -> str:
    """The line a figure legend needs to explain the stars, or the letters."""
    if settings.annotation_format is AnnotationFormat.LETTERS:
        level = settings.alpha if math.isfinite(settings.alpha) else 0.05
        text = f"Groups that share a letter are not significantly different (P > {_p(level)})"
        if settings.grouped_chart:
            text = ("Within each cluster, groups that share a lowercase letter are not "
                    f"significantly different (P > {_p(level)})")
            from .two_way import resolve_mode

            if settings.cluster_letters and resolve_mode(settings).value == "two_way":
                text += "; clusters that share an uppercase letter are not significantly different"
        return text + "."
    # The levels the stars follow (stats_engine._stars): one star only
    # appears when alpha is above 0.01.
    alpha = settings.alpha if math.isfinite(settings.alpha) else 0.05
    levels = [("**", 0.01), ("***", 0.001), ("****", 0.0001)]
    if alpha > 0.01:
        levels.insert(0, ("*", alpha))
    text = "; ".join(f"{stars} P ≤ {_p(level)}" for stars, level in levels)
    ns = settings.show_ns if show_ns is None else show_ns
    return text + ("; ns, not significant." if ns else ".")
