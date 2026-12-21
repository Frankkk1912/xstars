"""Copy the results out of a GraphPad Prism project into small JSON files.

    python validation/prism_extract.py "validation/stats/prism/validation_data (Autosaved).prism" validation/stats/prism/raw
    python validation/prism_extract.py "validation/curves/prism/curves (Autosaved).prism" validation/curves/prism/raw
    python validation/prism_extract.py "twoway (Autosaved).prism" validation/twoway/prism/raw
    python validation/prism_extract.py "wbratio (Autosaved).prism" validation/wbratio/prism/raw

A .prism file is a zip of JSON files. It records the computer's login name,
so it stays out of git. This writes one file per analysis, named after its row
in analyses.csv ("t1 Welch t.json", "c2 absolute.json"), with the settings
that row asks for, Prism's results at full precision and the Prism version.
Analyses of other kinds are refused rather than skipped.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

# t tests (and nonparametric tests): experimental design -> sheet suffix
TWO_GROUPS = {
    "WELCH_T_TEST": "Welch t",
    "UNPAIRED_T_TEST": "Student t",
    "MANN_WHITNEY_TEST": "Mann-Whitney",
    "PAIRED_T_TEST": "Paired t",
    "WILCOXON_TEST": "Wilcoxon",
    "RATIO_PAIRED_T_TEST": "ratio t",
}
ONE_WAY = {"KRUSKAL_WALLIS_TEST": ("KW", "kruskalWallisTestModel"),
           "FRIEDMAN_TEST": ("Friedman", "friedmanTestModel")}
# Two-way ANOVA: (what is compared, which pairs, correction, test) -> sheet suffix
WITHIN_ROWS = "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SEPARATE_FAMILIES"
# With two columns each row has one comparison and Prism offers a single
# family only: all rows together, Šídák unless another test is chosen.
WITHIN_ROWS_TWO_COLUMNS = "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY"
TWO_WAY = {
    (WITHIN_ROWS, "ALL_VS_ALL", "STATISTICAL", "TUKEY"): "Tukey",
    (WITHIN_ROWS_TWO_COLUMNS, "ALL_VS_ALL", "STATISTICAL", "BONFERRONI_SIDAK"): "Sidak",
    (WITHIN_ROWS_TWO_COLUMNS, "ALL_VS_ALL", "STATISTICAL", "BONFERRONI_DUNN"): "Bonferroni",
    (WITHIN_ROWS_TWO_COLUMNS, "ALL_VS_ALL", "STATISTICAL", "HOLM_SIDAK"): "Holm-Sidak",
    (WITHIN_ROWS_TWO_COLUMNS, "ALL_VS_ALL", "NO_CORRECTION", None): "uncorrected",
    (WITHIN_ROWS, "CONTROL_VS_ALL", "STATISTICAL", "DUNNET"): "Dunnett",
    (WITHIN_ROWS, "ALL_VS_ALL", "STATISTICAL", "BONFERRONI_DUNN"): "Bonferroni",
    (WITHIN_ROWS, "ALL_VS_ALL", "STATISTICAL", "HOLM_SIDAK"): "Holm-Sidak",
    ("COMPARE_ROWS", "ALL_VS_ALL", "STATISTICAL", "TUKEY"): "rows Tukey",
}
CURVES = {
    "log(inhibitor) vs. response -- Variable slope (four parameters)": "relative",
    "Absolute IC50, X is log(concentration)": "absolute",
    "Sigmoidal, 4PL, X is concentration": "4PL",
}


class Project:
    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path)

    def json(self, name: str) -> dict:
        return json.loads(self.zip.read(name))

    def analyses(self):
        for name in sorted(self.zip.namelist()):
            parts = name.split("/")
            if len(parts) == 3 and parts[0] == "analyses" and parts[2] == "sheet.json":
                folder = "analyses/" + parts[1]
                yield self.json(name), self.json(folder + "/parameters.json")["content"], folder

    @property
    def version(self) -> str:
        # only the version: createdBy and modifiedBy also hold the login name
        return self.json("document.json")["modifiedBy"]["version"]


def _value(by_id: dict) -> object:
    """Prism keys most values by a data-set id; these analyses have one."""
    (only,) = by_id.values()
    return only["value"]


def two_groups(sheet: dict, par: dict, results: dict) -> tuple[str, dict]:
    design = par["experimentalDesign"]
    suffix = TWO_GROUPS[design]
    pratt = par["calc"]["usePrattMethod"]
    if design == "WILCOXON_TEST" and pratt:
        suffix = "Wilcoxon other"  # Prism's default leaves the Pratt method off
    (model,) = [v for k, v in results.items() if k.endswith("Model")]
    settings = {"experimental_design": design, "use_pratt_method": pratt,
                "tails": par["options"]["pValueTailType"]}
    return suffix, {"settings": settings, "results": model}


def one_way(sheet: dict, par: dict, results: dict) -> tuple[str, dict]:
    design = par["experimentalDesign"]
    if design == "REPEATED_MEASURES_ANOVA":
        return repeated_measures(sheet, par, results)
    if design not in ONE_WAY or par["postTests"]["type"] != "NO_TESTS":
        raise ValueError(f"{sheet['title']}: only Kruskal-Wallis and Friedman without multiple comparisons")
    suffix, key = ONE_WAY[design]
    settings = {"experimental_design": design, "multiple_comparisons": par["postTests"]["type"]}
    return suffix, {"settings": settings, "results": results[key]}


def repeated_measures(sheet: dict, par: dict, results: dict) -> tuple[str, dict]:
    """RM one-way ANOVA (Geisser-Greenhouse), each column vs the control, Bonferroni."""
    tests = par["postTests"]["pairwiseTests"]
    correction = tests["multipleComparisons"]
    key = (par["repeatedMeasures"]["assumeSphericity"], par["postTests"]["type"],
           tests["pairwiseDesign"]["type"], correction["type"], correction["statistical"]["test"])
    if key != (False, "PAIRWISE_TESTS", "CONTROL_VS_ALL", "STATISTICAL", "BONFERRONI_DUNN"):
        raise ValueError(f"{sheet['title']}: repeated-measures settings {key} are not handled")
    model = results["repeatedMeasuresGlmAnovaModel"]
    if results["status"]["error"] != "VALID" or model["status"] != "VALID":
        raise ValueError(f"{sheet['title']}: Prism did not finish this analysis")
    column = model["anovaTable"]["colFactor"]
    test = column["fTest"]
    comparisons = []
    found = model["multipleComparisons"]
    for first in found["tests"].values():
        for second in first["value"].values():
            value = second["value"]
            if value["status"] != "VALID":
                raise ValueError(f"{sheet['title']}: a comparison is {value['status']}")
            comparisons.append({
                "a": first["id"]["col"]["title"], "b": second["id"]["col"]["title"],
                "difference": value["meansDifference"], "se": value["meansDifferenceSE"],
                "statistic": value["statistic"], "df": value["df"],
                "p_adjusted": value["pValueAdjusted"]["value"],
            })
    body = {
        "settings": {"experimental_design": "REPEATED_MEASURES_ANOVA", "assume_sphericity": False,
                     "comparisons": "CONTROL_VS_ALL", "test": "BONFERRONI_DUNN"},
        "anova": {"ss": column["ss"], "df": column["df"], "f": test["f"],
                  "gg_epsilon": column["ggEpsilon"], "df_numerator": test["dfNumerator"],
                  "df_denominator": test["dfDenominator"], "p": test["pValue"]["value"],
                  "residual_ss": model["anovaTable"]["residual"]["ss"]},
        "rows": model["dataSummary"]["matchedCount"],
        "method": found["method"],
        "comparisons": comparisons,
    }
    return "RM Bonferroni ctrl", body


def two_way(sheet: dict, par: dict, results: dict) -> tuple[str, dict]:
    tests = par["postTests"]["pairwiseTests"]
    correction = tests["multipleComparisons"]
    key = (tests["meansDesignType"], tests["pairwiseDesign"]["type"], correction["type"],
           correction["statistical"]["test"] if correction["type"] == "STATISTICAL" else None)
    if (par["experimentalDesign"] != "ORDINARY_ANOVA" or not par["options"]["includeInteractionTerm"]
            or par["postTests"]["type"] != "PAIRWISE_TESTS" or key not in TWO_WAY):
        raise ValueError(f"{sheet['title']}: two-way ANOVA settings {key} are not handled")
    model = results["ordinaryAnovaModel"]
    if results["status"]["error"] != "VALID" or model["status"] != "VALID":
        raise ValueError(f"{sheet['title']}: Prism did not finish this analysis")

    def effect(entry: dict) -> dict:
        out = {"ss": entry["ss"], "df": entry["df"]}
        if "fTest" in entry:
            test = entry["fTest"]
            out |= {"ms": entry["ms"], "f": test["f"], "df_denominator": test["dfDenominator"],
                    "p": test["pValue"]["value"]}
        elif "ms" in entry:
            out["ms"] = entry["ms"]
        return out

    def level(ident: dict) -> dict:
        return {axis: value["title"] for axis, value in ident.items()}

    comparisons = []
    found = model["multipleComparisons"]
    for first in found["tests"].values():
        for second in first["value"].values():
            value = second["value"]
            if value["status"] != "VALID":
                raise ValueError(f"{sheet['title']}: a comparison is {value['status']}")
            comparisons.append({
                "a": level(first["id"]), "b": level(second["id"]),
                "difference": value["meansDifference"], "se": value["meansDifferenceSE"],
                "statistic": value["statistic"], "df": value["df"],
                "p_individual": value["pValueIndividual"]["value"],
                "p_adjusted": value.get("pValueAdjusted", {}).get("value"),
                "mean_a": value["sample1"]["value"]["mean"], "n_a": value["sample1"]["value"]["n"],
                "mean_b": value["sample2"]["value"]["mean"], "n_b": value["sample2"]["value"]["n"],
            })
    settings = {
        "experimental_design": par["experimentalDesign"],
        "interaction": par["options"]["includeInteractionTerm"],
        "what_to_compare": key[0], "comparisons": key[1], "correction": key[2], "test": key[3],
    }
    table = model["anovaTable"]
    body = {
        "settings": settings,
        "anova": {"row": effect(table["rowFactor"]), "column": effect(table["colFactor"]),
                  "interaction": effect(table["rowFactorVsColFactor"]),
                  "residual": effect(table["residual"]), "total": effect(table["total"])},
        "balanced": model["dataSummary"]["isBalancedDesign"],
        "method": found["method"], "families": found["familyCount"],
        "comparisons_per_family": found["comparisonPerFamilyCount"],
        "comparisons": comparisons,
    }
    return TWO_WAY[key], body


def curve(project: Project, folder: str, sheet: dict, par: dict, results: dict) -> tuple[str, dict]:
    equation = par["model"]["equation"]["name"]
    ci = par["confidence"]["ciMethod"]
    suffix = CURVES[equation]
    if suffix in ("absolute", "relative") and ci != "WALD":
        suffix = f"{suffix} default CI"
    (model,) = [m["value"] for m in results["models"].values()]
    fit = model["goodnessOfFit"]
    out = {
        "settings": {
            "equation": equation,
            "constraints": {k: v["value"] for k, v in par["model"]["constraints"].items()
                            if v["type"] == "CONST"},
            "ci_method": ci,
            "convergence": par["method"]["convergence"]["criteriaType"],
        },
        "status": model["status"],
        "parameters": {
            name: {"estimate": v["estimate"], "se": v.get("se"),
                   "ci_lower": v.get("ci", {}).get("lower"), "ci_upper": v.get("ci", {}).get("upper"),
                   "status": v["status"]}
            for name, v in ((n, _value(p)) for n, p in model["parameters"].items())
        },
        "goodness_of_fit": {"df": fit["df"], "r2": _value(fit["r2"]), "ss": _value(fit["ss"]),
                            "syx": fit["syx"], "adj_r2": fit["adjR2"], "rmse": fit["rmse"],
                            "aicc": fit["aicc"]},
    }
    if par["interpolation"]["enabled"]:
        (view,) = [r for r in sheet["resultSheets"] if r["title"] == "Interpolated X mean values"]
        data_sheet = project.json(f"{folder}/result_sheets/{view['uid']}.json")["dataSheet"]
        table = project.json(f"data/sheets/{data_sheet}/sheet.json")["table"]["uid"]
        text = project.zip.read(f"data/tables/{table}/data.csv").decode()
        out["interpolated"] = [{"sample": row, "x": float(x), "y": float(y)}
                               for row, x, y in csv.reader(io.StringIO(text))]
    return suffix, out


def main() -> None:
    project = Project(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    written = set()
    for sheet, par, folder in project.analyses():
        results = project.json(folder + "/results.json")["content"]
        kind = sheet["analysisClass"]
        if kind == "T_TESTS_AND_NONPARAMETRIC":
            suffix, body = two_groups(sheet, par, results)
        elif kind == "ONE_WAY_ANOVA":
            suffix, body = one_way(sheet, par, results)
        elif kind == "TWO_WAY_ANOVA":
            suffix, body = two_way(sheet, par, results)
        elif kind == "NONLINEAR_REGRESSION":
            suffix, body = curve(project, folder, sheet, par, results)
        else:
            raise ValueError(f"{sheet['title']}: {kind} is not handled")
        table = sheet["inputSheets"][0]["title"]
        name = f"{table} {suffix}"
        if name in written:
            raise ValueError(f"two analyses would both be {name}")
        written.add(name)
        record = {"sheet": name, "data_table": table, "prism_analysis": sheet["title"],
                  "prism_version": project.version, **body}
        (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(written)} analyses to {out}")


if __name__ == "__main__":
    main()
