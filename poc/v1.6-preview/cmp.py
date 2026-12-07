"""Render the preview's content with XSTARS. usage: cmp.py REPO OUTDIR [dpi]"""
import sys, json, os, warnings
REPO, OUT = sys.argv[1], sys.argv[2]
DPI = float(sys.argv[3]) if len(sys.argv) > 3 else 220
sys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in str(f).lower()]
sys.path.insert(0, REPO)
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import xstars; assert xstars.__file__.startswith(REPO)
from xstars.config import *
from xstars.plot_engine import PlotEngine
from xstars.stats_engine import StatsEngine
from xstars.presets.cck8 import CCK8FitInfo, _three_param_logistic
from scipy.optimize import curve_fit
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'preview_data.json')))
os.makedirs(OUT, exist_ok=True)
EXTRA = json.loads(os.environ.get('CMP_CONFIG', '{}'))
if os.environ.get('CMP_XSTARS', '1') == '1':
    EXTRA.setdefault('palette', ['#8C9199','#3A6FB0','#D65F3C','#2A9D8F','#B8860B','#7B5EA7','#4AA3D8','#C0588A'])

def cfg(**kw):
    c = PrismConfig(**kw)
    for k, v in EXTRA.items():
        setattr(c, k, v)
    return c

def save(name, fig):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=DPI, bbox_inches=fig.bbox_inches)
    w, h = fig.get_size_inches()
    print(f'{name}: {w*25.4:.1f} x {h*25.4:.1f} mm')

def groups_fig(name, data, **kw):
    df = pd.DataFrame({k: pd.Series(v) for k, v in data.items()})
    c = cfg(**kw)
    np.random.seed(0)
    res = StatsEngine(c).analyze(df)
    save(name, PlotEngine(c).plot(df, res))

bar = D['bar']
groups_fig('bar', bar, y_label='Relative intensity')
groups_fig('violin', D['violin'], y_label='Score', chart_type=ChartType.VIOLIN)
if hasattr(ChartType, 'BOX'):
    groups_fig('box', D['violin'], y_label='Score', chart_type=ChartType.BOX)
groups_fig('line', bar, y_label='Relative intensity', chart_type=ChartType.LINE)

# dose response
conc = np.array(D['dose']['conc']); wells = D['dose']['wells']
x = np.repeat(conc, 5); y = np.concatenate(wells)
p, _ = curve_fit(lambda x, b, m, h: _three_param_logistic(x, b, m, h), x, y, p0=[5, 3, 1], maxfev=10000)
b, m, h = p
xs = np.geomspace(0.01, 100, 200001); ys = _three_param_logistic(xs, b, m, h)
ic50 = float(xs[np.argmin(abs(ys - 50))])
cols = [f'{c:g}' for c in conc]
c = cfg(experiment_preset=ExperimentPreset.CCK8, y_label='Viability (%)')
c.ic50_fit_info = CCK8FitInfo(concentrations=list(conc), fit_params={'method': 'three_pl', 'bottom': b, 'midpoint': m, 'hill': h, 'ic50': ic50},
                              dose_col_names=cols, unit='µM', style=2)
save('dose', PlotEngine(c).plot(pd.DataFrame(dict(zip(cols, wells)))))
print('ic50', round(ic50, 3))

rng = np.random.default_rng(11)
def mk(means, sd, n=6):
    return {k: list(np.round(rng.normal(mu, s, n), 3)) for (k, mu), s in zip(means.items(), sd)}
groups_fig('two', mk({'Control': 1.0, 'Treated': 1.7}, [0.2, 0.15]), y_label='Relative intensity')
groups_fig('long', mk({'Control': 1.05, 'LPS': 1.45, 'LPS + Drug A (1 µM)': 1.78, 'LPS + Drug A (10 µM)': 2.18, 'LPS + Inhibitor': 2.58}, [0.2, 0.1, 0.12, 0.1, 0.3], n=5), y_label='Relative expression')
groups_fig('chinese', mk({'对照组': 0.93, '模型组': 1.53, '低剂量': 1.76, '高剂量': 2.09}, [0.2, 0.3, 0.2, 0.08], n=5), y_label='相对表达量')
groups_fig('eight', mk({f'G{i+1}': 1.05 + 0.39 * i for i in range(8)}, [0.1] * 8, n=5), y_label='Value', comparisons=ComparisonMode.VS_CONTROL, control_group='G1')
