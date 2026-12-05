"""v1.5 look prototype, driven by the three proposed settings (not repo code)."""
import sys, os
S = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S + "/v14")
import matplotlib as mpl; mpl.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.patheffects as pe
import textwrap, warnings, logging
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.cbook import boxplot_stats
from scipy.stats import gaussian_kde
from scipy.optimize import curve_fit
warnings.simplefilter("ignore"); logging.getLogger("matplotlib").setLevel(logging.ERROR); logging.getLogger("fontTools").setLevel(logging.ERROR)
from xstars.config import PrismConfig, JournalPalette
from xstars.stats_engine import StatsEngine
from xstars.plot_engine import _nice_tops
from xstars.styles import JOURNAL_PALETTES
from xstars.presets.cck8 import _three_param_logistic
INK = "#1A1A1A"; GREY = "#8C9199"
PALS = {"xstars": [GREY, "#3A6FB0", "#D65F3C", "#2A9D8F", "#B8860B", "#7B5EA7", "#4AA3D8", "#C0588A"],
 "cvd": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#999999"],
 "gray": ["#F2F2F2", "#C8C8C8", "#9A9A9A", "#6E6E6E", "#444444", "#E0E0E0", "#B0B0B0", "#808080"],
 "npg": JOURNAL_PALETTES[JournalPalette.NATURE], "lancet": JOURNAL_PALETTES[JournalPalette.LANCET], "nejm": JOURNAL_PALETTES[JournalPalette.NEJM]}
SIZES = {"paper": .7, "standard": 1.0, "slides": 1.6}
def tint(c, k): r = np.array(mc.to_rgb(c)); return tuple(r * k + 1 - k)
def shade(c, k): return tuple(np.array(mc.to_rgb(c)) * k)

class Look:
    def __init__(s, style="tint", size="standard", pal="xstars", frame=False, violin="lines", lines="deep", soft=True, bracket="line"):
        s.bracket = bracket; s.violin = violin; s.lines = lines; s.ink = "#3A3F46" if soft else INK
        s.style, s.k, s.pal, s.frame = style, SIZES[size], pal, frame
        k = s.k
        s.rc = {"font.family": ["Arial", "Hiragino Sans GB", "PingFang SC"], "font.size": 9 * k, "axes.labelsize": 10 * k, "xtick.labelsize": 9 * k, "ytick.labelsize": 8.5 * k,
          "axes.linewidth": 1.1 * k, "xtick.major.width": 1.1 * k, "ytick.major.width": 1.1 * k, "xtick.major.size": 3.5 * k, "ytick.major.size": 3.5 * k, "xtick.minor.size": 2 * k, "xtick.minor.width": .8 * k,
          "xtick.major.pad": 3.5 * k, "ytick.major.pad": 3 * k, "axes.spines.top": frame, "axes.spines.right": frame, "axes.edgecolor": s.ink, "xtick.color": s.ink, "ytick.color": s.ink, "text.color": s.ink, "axes.labelcolor": s.ink,
          "mathtext.fontset": "custom", "mathtext.rm": "Arial"}
    def color(s, i): return PALS[s.pal][i % len(PALS[s.pal])]
    def main(s): return "#333333" if s.pal == "gray" else (s.color(1) if s.pal == "xstars" else s.color(0))
    def paint(s, i):
        """(fill, edge, point edge) for group i."""
        c = s.color(i)
        if s.pal == "gray": return ("white" if s.style == "open" else c, "#222222", "#222222")
        return {"tint": (tint(c, .38), c, shade(c, .8)), "open": ("white", c, shade(c, .8)), "solid": (c, INK, INK)}[s.style]
    def stroke(s, i):
        """Summary marks: error bars, medians, quartiles."""
        if s.lines == "ink": return INK
        if s.lines == "gray": return "#4D535B"
        if s.pal == "gray": return "#222222"
        c = s.color(i)
        if s.style == "solid": return shade(c, .45)
        return c if s.lines == "same" else shade(c, .72)
    def axes(s, w, h):
        pad = 1.6 * s.k
        f = plt.figure(figsize=(w * s.k + 2 * pad, h * s.k + 2 * pad), dpi=150); W, H = f.get_size_inches()
        return f, f.add_axes([pad / W, pad / H, w * s.k / W, h * s.k / H])
    def halo(s): return [pe.Stroke(linewidth=2.9 * s.k, foreground="white"), pe.Normal()]
    def swarm(s, ax, x, v, area, lim):
        d = (np.sqrt(area) + 1.2 * s.k) / 72 * ax.figure.dpi; px = ax.transData.transform; placed = []; flip = 1
        for val in sorted(v):
            cx, cy = px((x, val)); near = [(a, b) for a, b in placed if abs(b - cy) < d]
            cand = [0.0] + [q for a, b in near for q in (a - cx + np.sqrt(d * d - (b - cy) ** 2), a - cx - np.sqrt(d * d - (b - cy) ** 2))]
            ok = [c for c in cand if all((cx + c - a) ** 2 + (cy - b) ** 2 >= d * d - 1e-6 for a, b in near)] or [0.0]
            best = min(abs(c) for c in ok); tie = [c for c in ok if abs(abs(c) - best) < 1e-6]
            off = max(tie) if flip > 0 else min(tie)
            if off: flip = -flip
            placed.append((cx + off, cy))
        xy = ax.transData.inverted().transform(placed); dx = xy[:, 0] - x
        m = np.abs(dx).max()
        return x + (dx * lim / m if m > lim else dx), xy[:, 1]
    def wells(s, ax, i, v, lim=.27):
        n = len(v); area = (20 if n <= 8 else 14 if n <= 15 else 8.5) * s.k ** 2; _, _, e = s.paint(i)
        xs, ys = s.swarm(ax, i, v, area, lim); ax.scatter(xs, ys, s=area, facecolor="white", edgecolor=e, linewidth=(1 if n <= 15 else .75) * s.k, zorder=5)
    def labels(s, ax, names):
        slot = ax.bbox.width / len(names) / ax.figure.dpi * 72 * .96; em = 9 * s.k; r = ax.figure.canvas.get_renderer()
        def wide(t):
            q = ax.text(0, 0, t, fontsize=em); w = q.get_window_extent(r).width / ax.figure.dpi * 72; q.remove(); return w
        out = []; rot = False
        for nm in names:
            t = nm
            for chars in range(len(nm), 3, -1):
                t = "\n".join(textwrap.wrap(nm, chars, break_long_words=False))
                if wide(t) <= slot: break
            rot |= wide(t) > slot or t.count("\n") > 3; out.append(t)
        ax.set_xticks(range(len(names)), names if rot else out, rotation=35 if rot else 0, ha="right" if rot else "center", rotation_mode="anchor" if rot else "default", linespacing=1.05)
        ax.tick_params(axis="x", length=0, pad=5 * s.k)
        if not rot and not any("\n" in t for t in out):  # one line: share a baseline
            ax.tick_params(axis="x", pad=12.5 * s.k)
            for t in ax.get_xticklabels(): t.set_va("baseline")
    def brackets(s, ax, df, tops, vs_control=True):
        r = StatsEngine(PrismConfig()).analyze(df); nm = list(df.columns); lo, hi = ax.get_ylim(); u = (hi - lo) / (ax.bbox.height / ax.figure.dpi * 72); k = s.k; placed = []
        pr = sorted([tuple(sorted((nm.index(p.group_a), nm.index(p.group_b)))) + (p.p_value,) for p in r.pairs], key=lambda t: (t[1] - t[0], t[0]))
        for a, b, p in pr:
            if vs_control and a != 0: continue
            y = max(tops[a:b + 1]) + 6.5 * k * u
            for (pa, pb, py) in placed:
                if pa < b and a < pb: y = max(y, py + 13.5 * k * u)
            placed.append((a, b, y)); t = "****" if p <= 1e-4 else "***" if p <= 1e-3 else "**" if p <= .01 else "*" if p <= .05 else "ns"
            tip = {"line": 0, "tips": 3.5}[s.bracket] * k * u
            xy = ([a + .06, b - .06], [y, y]) if not tip else ([a + .06, a + .06, b - .06, b - .06], [y - tip, y, y, y - tip])
            ax.plot(*xy, color=s.ink, lw=k, clip_on=False, solid_capstyle="butt", solid_joinstyle="miter", zorder=8, scalex=False, scaley=False)
            ax.text((a + b) / 2, y + (-3.0 if t != "ns" else 1.4) * k * u, t, ha="center", va="bottom", fontsize=(11 if t != "ns" else 8.5) * k, clip_on=False)
    def slot(s, names, base):
        """Inches per group: the base, wider only when a name needs it (bars keep their width)."""
        f = plt.figure(); r = f.canvas.get_renderer(); need = 0
        for nm in names:
            best = min((max(len(q) for q in textwrap.wrap(nm, c, break_long_words=False)), c) for c in range(4, max(5, len(nm) + 1)) if len(textwrap.wrap(nm, c, break_long_words=False)) <= 3)
            t = f.text(0, 0, "\n".join(textwrap.wrap(nm, best[1], break_long_words=False)), fontsize=9); need = max(need, t.get_window_extent(r).width / f.dpi)
        plt.close(f); n = len(names); cap = 1.0 if n <= 3 else .8 if n <= 6 else base
        return min(max(base, need + .06), cap)
    def groups(s, kind, df, yl, top, step, vs_control=True, per=None):
        with mpl.rc_context(s.rc):
            n = df.shape[1]; base = .52 if kind == "bar" else .6; per = per or s.slot(list(df.columns), base); wf = base / per
            if top is None:
                peak = float(np.nanmax(df.to_numpy())); goal = peak / .8; top, step = min((c for c in _nice_tops(0, goal) if c[0] >= peak * 1.05), key=lambda c: (abs(c[0] - goal), -c[1]))
            f, ax = s.axes(n * per, 1.9); ax.set_xlim(-.55, n - .45); ax.set_ylim(0, top); ax.set_yticks(np.arange(0, top + 1e-9, step)); f.canvas.draw(); tops = []; k = s.k; ms = []
            for i, c in enumerate(df):
                v = df[c].dropna().to_numpy(); m = v.mean(); e = v.std(ddof=1) / np.sqrt(len(v)); fc, ec, pc = s.paint(i); tops.append(max(v.max(), m + e)); ms.append(m); b = boxplot_stats(v)[0]
                if kind == "bar":
                    ax.bar(i, m, .64 * wf, color=fc, edgecolor=ec, linewidth=1.3 * k, zorder=2); s.wells(ax, i, v)
                    ax.errorbar(i, m, e, fmt="none", ecolor=s.stroke(i), elinewidth=1.3 * k, capsize=4 * k, capthick=1.3 * k, zorder=7)
                elif kind == "violin":
                    kde = gaussian_kde(v); bw = np.sqrt(kde.covariance[0, 0]); lo_ = v.min() - 3 * bw; hi_ = v.max() + 3 * bw
                    if v.min() >= 0: lo_ = max(lo_, 0)  # never draw below zero for non-negative data
                    yy = np.linspace(lo_, hi_, 400); q = kde(yy); w = q / q.max() * .42 * wf; keep = w > .004; yy, w = yy[keep], w[keep]; at = lambda y: float(np.interp(y, yy, w))
                    ax.fill_betweenx(yy, i - w, i + w, facecolor=fc, edgecolor=ec, linewidth=1.2 * k, zorder=2)
                    ink = s.stroke(i); ms_ = 6 * k * k; mk = s.violin
                    xs, ys = s.swarm(ax, i, v, ms_, .24); tops[-1] = max(tops[-1], yy[-1])
                    ax.scatter(xs, ys, s=ms_, facecolor="white", edgecolor=pc, linewidth=.6 * k, zorder=3)
                    if mk == "lines":
                        ax.hlines(b["med"], i - at(b["med"]), i + at(b["med"]), color=ink, lw=1.7 * k, zorder=5)
                        for y in (b["q1"], b["q3"]): ax.hlines(y, i - at(y), i + at(y), color=ink, lw=.9 * k, linestyle=(0, (2.5, 2)), zorder=4)
                    elif mk == "median": ax.hlines(b["med"], i - at(b["med"]), i + at(b["med"]), color=ink, lw=1.7 * k, zorder=5)
                    elif mk == "box":
                        ax.bar(i, b["q3"] - b["q1"], .13, bottom=b["q1"], color="white", edgecolor=ink, linewidth=.9 * k, zorder=4); ax.hlines(b["med"], i - .065, i + .065, color=ink, lw=1.8 * k, zorder=5)
                    elif mk == "dot":
                        ax.vlines(i, b["q1"], b["q3"], color=ink, lw=1.1 * k, zorder=4); ax.scatter(i, b["med"], s=20 * k * k, facecolor=ink, edgecolor="white", linewidth=.9 * k, zorder=6)
                elif kind == "box":
                    for lo_, hi_ in ((b["whislo"], b["q1"]), (b["q3"], b["whishi"])): ax.vlines(i, lo_, hi_, color=ec, lw=1.2 * k, zorder=2)
                    for q in ("whislo", "whishi"): ax.hlines(b[q], i - .13 * wf, i + .13 * wf, color=ec, lw=1.2 * k, zorder=2)
                    ax.bar(i, b["q3"] - b["q1"], .6 * wf, bottom=b["q1"], color=fc, edgecolor=ec, linewidth=1.3 * k, zorder=3); s.wells(ax, i, v, .24)
                    ax.hlines(b["med"], i - .3 * wf, i + .3 * wf, color=s.stroke(i), lw=2.2 * k, zorder=6)
                else:
                    c0 = s.main(); area = 12 * k * k; xs, ys = s.swarm(ax, i, v, area, .25); ax.scatter(xs, ys, s=area, facecolor="white", edgecolor=tint(c0, .6), linewidth=.9 * k, zorder=3)
                    ax.errorbar(i, m, e, fmt="o", color=c0, ms=6.5 * k, mec="white", mew=.9 * k, elinewidth=1.3 * k, capsize=4 * k, capthick=1.3 * k, zorder=6)
            if kind == "line": ax.plot(range(n), ms, color=s.main(), lw=1.8 * k, zorder=2)
            s.labels(ax, list(df.columns)); ax.set_ylabel(yl, labelpad=5 * k); s.brackets(ax, df, tops, vs_control)
            return f
    def dose(s, x, ys):
        with mpl.rc_context(s.rc):
            k = s.k; f, ax = s.axes(2.5, 1.9); ax.set_xscale("log"); c = s.main(); m = np.array([y.mean() for y in ys]); e = np.array([y.std(ddof=1) / np.sqrt(len(y)) for y in ys]); g = np.geomspace(min(x) / 1.6, max(x) * 1.6, 300)
            P, _ = curve_fit(_three_param_logistic, np.repeat(x, [len(y) for y in ys]), np.concatenate(ys), p0=[5, 3, 1]); ic = P[1] * ((100 - P[0]) / (50 - P[0]) - 1) ** (1 / P[2])
            ax.set_ylim(-5, 115); ax.set_yticks(range(0, 101, 25)); ax.set_xlim(g[0], g[-1]); ax.plot(g, _three_param_logistic(g, *P), color=c, lw=1.8 * k, zorder=4)
            ax.plot([g[0], ic, ic], [50, 50, -5], color="#9A9A9A", lw=.9 * k, ls=(0, (4, 3)), zorder=1); ax.text(.96, .95, f"IC$_{{50}}$ = {ic:.2f} µM", transform=ax.transAxes, ha="right", va="top", fontsize=9 * k)
            for a, y in zip(x, ys): ax.scatter(a * 10 ** np.linspace(-.1, .1, len(y)), y, s=13 * k * k, facecolor="white", edgecolor=tint(c, .6), linewidth=.9 * k, zorder=3)
            ax.errorbar(x, m, e, fmt="o", color=c, ms=6 * k, mec="white", mew=.9 * k, elinewidth=1.3 * k, capsize=3.6 * k, capthick=1.3 * k, zorder=6)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel("Concentration (µM)", labelpad=4 * k); ax.set_ylabel("Viability (%)", labelpad=5 * k); return f
    def save(s, f, path, dpi=144):
        with mpl.rc_context(s.rc): f.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=.06)
        plt.close(f)
def wide(mus, sd, n, names, seed):
    r = np.random.default_rng(seed); return pd.DataFrame({k: r.normal(m, q, n) for k, m, q in zip(names, mus, sd)})
BAR = wide([1, 1.35, 2.1, 2.9], [.12, .2, .25, .3], 6, ["Control", "Low", "Mid", "High"], 3)
DIST = wide([10, 13, 16, 12], [2, 2.4, 3, 2.2], 25, ["Vehicle", "Drug A", "Drug B", "Combo"], 8)
DX = [.1, .3, 1, 3, 10, 30]; DY = [np.random.default_rng(i).normal(m, 4, 6) for i, m in enumerate([98, 92, 76, 48, 22, 10])]
def draw(L, chart):
    if chart == "bar": return L.groups("bar", BAR, "Relative intensity", 4, 1)
    if chart in ("violin", "box"): return L.groups(chart, DIST, "Score", 30, 10)
    if chart == "line": return L.groups("line", BAR, "Relative intensity", 4, 1)
    return L.dose(DX, DY)
if __name__ == "__main__" and len(sys.argv) == 1:
    from PIL import Image
    def sheet(cells, cols, out):
        ims = []
        for j, (L, fn) in enumerate(cells): p = f"{S}/out/_c{j}.png"; L.save(fn(L), p, 150); ims.append(Image.open(p).convert("RGB"))
        W = max(i.width for i in ims) + 24; H = max(i.height for i in ims) + 16; R = -(-len(ims) // cols); sh = Image.new("RGB", (W * cols, H * R), "white")
        for j, i in enumerate(ims): sh.paste(i, ((j % cols) * W + (W - i.width) // 2, (j // cols) * H + H - i.height))
        sh.save(out)
    sheet([(Look(st), (lambda c: lambda L: draw(L, c))(c)) for st in ("tint", "open", "solid") for c in ("bar", "violin", "box", "line", "dose")], 5, S + "/out/look_styles.png")
    r = np.random.default_rng(1)
    def w(names, n=5): return pd.DataFrame({k: r.normal(1 + .4 * i, .2, n) for i, k in enumerate(names)})
    a, b, c = w(["Control", "LPS", "LPS + Drug A (1 µM)", "LPS + Drug A (10 µM)", "LPS + Inhibitor"]), w(["对照组", "模型组", "低剂量", "高剂量"]), w([f"G{i}" for i in range(1, 9)])
    for nm, d, yl, t in (("long", a, "Relative expression", 3), ("cjk", b, "相对表达量", 3), ("eight", c, "Value", 5)): Look().save(Look().groups("bar", d, yl, t, 1), f"{S}/out/r_{nm}.png", 192)
    sheet([(Look(), lambda L: L.groups("bar", a, "Relative expression", 3, 1)), (Look(), lambda L: L.groups("bar", b, "相对表达量", 3, 1)), (Look(), lambda L: L.groups("bar", c, "Value", 5, 1))], 3, S + "/out/look_real.png")
