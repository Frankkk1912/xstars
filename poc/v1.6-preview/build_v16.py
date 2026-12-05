"""Render the v1.6 preview page's figures with XSTARS. usage: build_v16.py REPO OUTDIR"""
import sys, json, os, warnings
REPO, OUT = sys.argv[1], sys.argv[2]
sys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in str(f).lower()]
sys.path.insert(0, REPO)
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import xstars; assert xstars.__file__.startswith(REPO)
from xstars.config import *
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine
from xstars.styles import get_palette
from xstars.presets.cck8 import CCK8FitInfo, _three_param_logistic
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'preview_data.json')))
DPI = 220
GRAY = '#8C9199'
PALS = {
    'xstars': get_palette(PalettePreset.DEFAULT, JournalPalette.XSTARS),
    'cvd': get_palette(PalettePreset.COLORBLIND, JournalPalette.DEFAULT),
    'npg': get_palette(PalettePreset.DEFAULT, JournalPalette.NATURE),
    'lancet': get_palette(PalettePreset.DEFAULT, JournalPalette.LANCET),
    'nejm': get_palette(PalettePreset.DEFAULT, JournalPalette.NEJM),
    'jama': get_palette(PalettePreset.DEFAULT, JournalPalette.JAMA),
}
index = {}


def save(rel, fig):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches=fig.bbox_inches, facecolor=fig.get_facecolor())
    w, h = fig.get_size_inches()
    index[rel] = [round(w * 96), round(h * 96)]
    pass


def groups(data):
    return pd.DataFrame({k: pd.Series(v) for k, v in data.items()})


def draw_groups(rel, df, **kw):
    c = PrismConfig(**kw)
    np.random.seed(0)
    res = StatsEngine(c).analyze(df)
    save(rel, PlotEngine(c).plot(df, res))


conc = np.array(D['dose']['conc']); wells = D['dose']['wells']
x = np.repeat(conc, 5); y = np.concatenate(wells)
p, _ = curve_fit(lambda x, b, m, h: _three_param_logistic(x, b, m, h), x, y, p0=[5, 3, 1], maxfev=10000)
b, m, h = p
xs = np.geomspace(0.01, 100, 200001)
ic50 = float(xs[np.argmin(abs(_three_param_logistic(xs, b, m, h) - 50))])
cols = [f'{c:g}' for c in conc]
dose_df = pd.DataFrame(dict(zip(cols, wells)))


def draw_dose(rel, **kw):
    c = PrismConfig(experiment_preset=ExperimentPreset.CCK8, y_label='Viability (%)', **kw)
    c.ic50_fit_info = CCK8FitInfo(
        concentrations=list(conc),
        fit_params={'method': 'three_pl', 'bottom': b, 'midpoint': m, 'hill': h, 'ic50': ic50},
        dose_col_names=cols, unit='µM', style=2)
    save(rel, PlotEngine(c).plot(dose_df))


bar, violin = groups(D['bar']), groups(D['violin'])
CHARTS = {
    'bar': lambda rel, **kw: draw_groups(rel, bar, y_label='Relative intensity', **kw),
    'violin': lambda rel, **kw: draw_groups(rel, violin, y_label='Score', chart_type=ChartType.VIOLIN, **kw),
    'box': lambda rel, **kw: draw_groups(rel, violin, y_label='Score', chart_type=ChartType.BOX, **kw),
    'line': lambda rel, **kw: draw_groups(rel, bar, y_label='Relative intensity', chart_type=ChartType.LINE, **kw),
    'dose': draw_dose,
}

# The tool: chart x palette x gray control x dark
for chart, draw in CHARTS.items():
    for pal, colors in PALS.items():
        for gray in ((1,) if pal == 'xstars' else (0, 1)):
            palette = colors if pal == 'xstars' else ([GRAY] + colors if gray else colors)
            for dark in (0, 1):
                theme = BaseTheme.DARK if dark else BaseTheme.CLASSIC
                draw(f'img/{chart}/{pal}-{gray}-{dark}.png', palette=list(palette), base_theme=theme)
    print(chart, flush=True)

# Pairs: v1.5 as it is now, and v1.6 with the XSTARS palette
rng = np.random.default_rng(11)
def mk(means, sd, n=6):
    return groups({k: list(np.round(rng.normal(mu, s, n), 3)) for (k, mu), s in zip(means.items(), sd)})
edge = {
    'two': (mk({'Control': 1.0, 'Treated': 1.7}, [0.2, 0.15]), {'y_label': 'Relative intensity'}),
    'long': (mk({'Control': 1.05, 'LPS': 1.45, 'LPS + Drug A (1 µM)': 1.78, 'LPS + Drug A (10 µM)': 2.18, 'LPS + Inhibitor': 2.58}, [0.2, 0.1, 0.12, 0.1, 0.3], n=5), {'y_label': 'Relative expression'}),
    'chinese': (mk({'对照组': 0.93, '模型组': 1.53, '低剂量': 1.76, '高剂量': 2.09}, [0.2, 0.3, 0.2, 0.08], n=5), {'y_label': '相对表达量'}),
    'eight': (mk({f'G{i+1}': 1.05 + 0.39 * i for i in range(8)}, [0.1] * 8, n=5), {'y_label': 'Value', 'comparisons': ComparisonMode.VS_CONTROL, 'control_group': 'G1'}),
}
for version, kw in (('15', {'look_version': LookVersion.V1_5}), ('16', {'palette': PALS['xstars']})):
    for chart in ('bar', 'violin', 'line', 'dose'):
        CHARTS[chart](f'img/pairs/{chart}-{version}.png', **kw)
    for name, (df, extra) in edge.items():
        draw_groups(f'img/pairs/{name}-{version}.png', df, **extra, **kw)
print('pairs')
json.dump(index, open(os.path.join(OUT, 'sizes.json'), 'w'))
print('ic50', round(ic50, 3), len(index), 'images')
