"""Copy the results out of a GraphPad Prism project into small JSON files.

    python validation/prism_extract.py "validation/stats/prism/validation_data (Autosaved).prism" validation/stats/prism/raw
    python validation/prism_extract.py "validation/curves/prism/curves (Autosaved).prism" validation/curves/prism/raw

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
}
ONE_WAY = {"KRUSKAL_WALLIS_TEST": ("KW", "kruskalWallisTestModel"),
           "FRIEDMAN_TEST": ("Friedman", "friedmanTestModel")}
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
    if design not in ONE_WAY or par["postTests"]["type"] != "NO_TESTS":
        raise ValueError(f"{sheet['title']}: only Kruskal-Wallis and Friedman without multiple comparisons")
    suffix, key = ONE_WAY[design]
    settings = {"experimental_design": design, "multiple_comparisons": par["postTests"]["type"]}
    return suffix, {"settings": settings, "results": results[key]}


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
