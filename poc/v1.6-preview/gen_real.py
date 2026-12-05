"""v1.6 preview page drawn by the XSTARS branch code. usage: gen.py PROTO_DIR"""
import sys, os, json, time, warnings, logging
warnings.filterwarnings("ignore"); logging.getLogger("matplotlib").setLevel(logging.ERROR)
S = os.path.dirname(os.path.abspath(__file__)); PROTO = sys.argv[1]
sys.path.insert(0, S)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
from scipy.optimize import curve_fit
from batch_enc import enc
from xstars.config import *
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine
from xstars.styles import get_palette
from xstars.presets.cck8 import CCK8FitInfo, _three_param_logistic
import xstars; print(xstars.__file__)
DPI = 220
def wide(mus, sd, n, names, seed):
    r = np.random.default_rng(seed); return pd.DataFrame({k: r.normal(m, q, n) for k, m, q in zip(names, mus, sd)})
BAR = wide([1, 1.35, 2.1, 2.9], [.12, .2, .25, .3], 6, ["Control", "Low", "Mid", "High"], 3)
DIST = wide([10, 13, 16, 12], [2, 2.4, 3, 2.2], 25, ["Vehicle", "Drug A", "Drug B", "Combo"], 8)
DX = [.1, .3, 1, 3, 10, 30]; DY = [np.random.default_rng(i).normal(m, 4, 6) for i, m in enumerate([98, 92, 76, 48, 22, 10])]
PAL = {"xstars": JournalPalette.XSTARS, "cvd": JournalPalette.COLORBLIND, "gray": JournalPalette.GRAY,
       "npg": JournalPalette.NATURE, "lancet": JournalPalette.LANCET, "nejm": JournalPalette.NEJM}
SZ = {"paper": FigureSize.PAPER, "standard": FigureSize.STANDARD, "slides": FigureSize.SLIDES}
CH = {"bar": ChartType.BAR_SCATTER, "violin": ChartType.VIOLIN, "box": ChartType.BOX, "line": ChartType.LINE}
(b, m, h), _ = curve_fit(_three_param_logistic, np.repeat(DX, 6), np.concatenate(DY), p0=[5, 3, 1])
IC50 = m * ((100 - b) / (50 - b) - 1) ** (1 / h)
def config(chart, st="tint", sz="standard", pl="xstars", fr=0, **kw):
    p = PAL[pl]
    c = PrismConfig(journal_palette=p, palette=get_palette(PalettePreset.DEFAULT, p),
                    figure_style=FigureStyle("tint" if st == "any" else st), figure_size=SZ[sz], frame=bool(fr), **kw)
    if chart != "dose":
        c.chart_type = CH[chart]
    return c
def draw(chart, df=None, **kw):
    if chart == "dose":
        cols = [f"{x:g}" for x in DX]
        c = config("dose", experiment_preset=ExperimentPreset.CCK8, y_label="Viability (%)", **kw)
        c.ic50_fit_info = CCK8FitInfo(concentrations=list(DX), fit_params={"method": "three_pl", "bottom": b, "midpoint": m, "hill": h, "ic50": IC50},
                                      dose_col_names=cols, unit="µM", style=2)
        return PlotEngine(c).plot(pd.DataFrame(dict(zip(cols, DY))))
    if df is None:
        df = BAR if chart in ("bar", "line") else DIST
    yl = kw.pop("y_label", "Relative intensity" if chart in ("bar", "line") else "Score")
    c = config(chart, y_label=yl, **kw)
    return PlotEngine(c).plot(df, StatsEngine(c).analyze(df))
def save(f, path):
    f.savefig(path, dpi=DPI, bbox_inches=f.bbox_inches, facecolor=f.get_facecolor())
t = time.time()
for chart in ("bar", "violin", "box", "line", "dose"):
    out = {}
    for st in (("tint", "open", "solid") if chart in ("bar", "violin", "box") else ("any",)):
        for sz in SZ:
            for pl in PAL:
                for fr in (0, 1):
                    save(draw(chart, st=st, sz=sz, pl=pl, fr=fr), S + "/out/_b.png")
                    w, hh, u = enc(S + "/out/_b.png"); out[f"{st}-{sz}-{pl}-{fr}"] = [round(w / DPI * 96), round(hh / DPI * 96), u]
    open(f"{S}/page/img-{chart}.js", "w").write("(window.IMG=window.IMG||{})." + chart + "=" + json.dumps(out) + ";")
    print(chart, len(out), os.path.getsize(f"{S}/page/img-{chart}.js") // 1024, "KB", round(time.time() - t), "s", flush=True)
def fig(p, dpi, cap):
    w, hh, u = enc(p, 128); return f'<figure><figcaption>{cap}</figcaption><img src="{u}" width="{round(w / dpi * 96)}" height="{round(hh / dpi * 96)}" alt="{cap}"></figure>'
def pair(a, da, b_, name): return '<div class="pair">' + fig(a, da, name + "，v1.4 现状") + fig(b_, DPI, name + "，v1.6") + '</div>'
P = []
for nm, ch, cur in (("柱状", "bar", "cur_bar4"), ("小提琴", "violin", "cur_violin"), ("折线", "line", "cur_line"), ("剂量曲线", "dose", "cur_dose")):
    p = f"{S}/out/n_{ch}.png"; save(draw(ch), p); P.append(pair(f"{PROTO}/out/{cur}.png", 200, p, nm))
r = np.random.default_rng(1); w5 = lambda names, n=5: pd.DataFrame({k: r.normal(1 + .4 * i, .2, n) for i, k in enumerate(names)})
Rr = []
for nm, f, names, yl in (("长组名", "long", ["Control", "LPS", "LPS + Drug A (1 µM)", "LPS + Drug A (10 µM)", "LPS + Inhibitor"], "Relative expression"),
                         ("中文", "cjk", ["对照组", "模型组", "低剂量", "高剂量"], "相对表达量"), ("8 个组", "eight", [f"G{i}" for i in range(1, 9)], "Value")):
    p = f"{S}/out/n_{f}.png"; save(draw("bar", w5(names), y_label=yl), p); Rr.append(pair(f"{PROTO}/out/st_{f}.png", 160, p, nm))
r2 = np.random.default_rng(4); d2 = pd.DataFrame({k: r2.normal(mu, .16, 6) for k, mu in (("Control", 1), ("Treated", 1.7))})
save(draw("bar", d2), S + "/out/n_two.png"); Rr.insert(0, pair(PROTO + "/out/st_two.png", 160, S + "/out/n_two.png", "2 个组"))
tpl = open(S + "/page.html.tpl").read()
W, H, U = enc(S + "/out/n_bar.png", 128)
pals = {k: get_palette(PalettePreset.DEFAULT, v) for k, v in PAL.items()}
tpl = tpl.replace("__DEF__", U).replace("__DW__", str(round(W / DPI * 96))).replace("__DH__", str(round(H / DPI * 96))).replace("__PAIRS__", "".join(P)).replace("__REAL__", "".join(Rr)).replace("__PALS__", json.dumps(pals))
open(S + "/page/index.html", "w").write(tpl); print("page", len(tpl) // 1024, "KB")
