"""Render 1.5-look figures and print sha256 of PNG + SVG bytes."""
import sys, hashlib, io, json
REPO = sys.argv[1]; OUT = sys.argv[2]
sys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in type(f).__name__.lower() and 'editable' not in str(f).lower()]
sys.path.insert(0, REPO)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); matplotlib.rcParams['svg.hashsalt']='xstars'
import xstars; assert xstars.__file__.startswith(REPO), xstars.__file__
from xstars.config import *
from xstars.plot_engine import PlotEngine, export_figure
from xstars.stats_engine import StatsEngine
from xstars.presets.cck8 import CCK8FitInfo
from xstars.application.analysis import plot_standard_curve
from xstars import artifacts

def groups(names=("Control","Low","Mid","High"), n=6, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({k: rng.normal(1+i*0.6, 0.25, n) for i,k in enumerate(names)})

cases = {}
def case(name, cfg, df, stats=True):
    cfg.look_version = LookVersion.V1_5
    np.random.seed(0)
    res = StatsEngine(cfg).analyze(df) if stats else None
    np.random.seed(0)
    fig = PlotEngine(cfg).plot(df, res)
    cases[name] = fig

base = groups()
case('bar', PrismConfig(), base)
case('violin', PrismConfig(chart_type=ChartType.VIOLIN), groups(n=20))
case('line', PrismConfig(chart_type=ChartType.LINE), base)
case('bar_nature_dark', PrismConfig(journal_preset=JournalPreset.NATURE, base_theme=BaseTheme.DARK), base)
case('bar_bw_panel', PrismConfig(base_theme=BaseTheme.BW, canvas_mode=CanvasMode.PANEL, bar_width=BarWidth.NARROW), base)
case('bar_fitdata', PrismConfig(y_axis_scale=YAxisScale.FIT_DATA, comparisons=ComparisonMode.ALL_PAIRS) if hasattr(ComparisonMode,'ALL_PAIRS') else PrismConfig(y_axis_scale=YAxisScale.FIT_DATA), base)
case('bar_lancet_pal', PrismConfig(journal_palette=JournalPalette.LANCET, palette_preset=PalettePreset.PASTEL), base)
case('violin_minimal', PrismConfig(chart_type=ChartType.VIOLIN, base_theme=BaseTheme.MINIMAL, show_points=False), groups(n=15))
case('cn', PrismConfig(y_label='相对表达量'), groups(names=('对照组','模型组','低剂量','高剂量')))
q = PrismConfig(experiment_preset=ExperimentPreset.QPCR)
case('qpcr_log', q, pd.DataFrame({'Control':[1.0,1.1,0.9],'A':[2.0,2.4,1.8],'B':[0.5,0.6,0.45]}))
case('qpcr_line', PrismConfig(experiment_preset=ExperimentPreset.QPCR, chart_type=ChartType.LINE), pd.DataFrame({'Control':[1.0,1.1,0.9],'A':[2.0,2.4,1.8],'B':[0.5,0.6,0.45]}))
for style, box in ((1, False), (2, False), (2, True)):
    c = PrismConfig(experiment_preset=ExperimentPreset.CCK8, preset_dose_box=box, y_label='Viability (%)')
    c.ic50_fit_info = CCK8FitInfo(concentrations=[0.1,0.3,1,3,10,30], fit_params={"method":"three_pl","bottom":5.0,"midpoint":2.8,"hill":1.2,"ic50":2.8}, dose_col_names=list('abcdef'), style=style, unit='µM')
    rng = np.random.default_rng(5)
    mean = [98,93,76,47,22,10]
    case(f'dose_{style}_{box}', c, pd.DataFrame({k: rng.normal(m,4,4) for k,m in zip('abcdef',mean)}), stats=False)

hashes = {}
for name, fig in cases.items():
    for fmt in ('png','svg'):
        buf = io.BytesIO()
        kw = {'metadata': {'Date': None}} if fmt=='svg' else {}
        fig.savefig(buf, format=fmt, bbox_inches=fig.bbox_inches, dpi=150, **kw)
        b = buf.getvalue(); hashes[f'{name}.{fmt}'] = hashlib.sha256(b).hexdigest()
        if fmt == 'png': open(f'{OUT}/{name}.png','wb').write(b)
# standard curve
fig = plot_standard_curve(pd.DataFrame({"0":[0.05],"10":[0.2],"100":[0.9],"1000":[2.0]}), PrismConfig(look_version=LookVersion.V1_5)) if 'look_version' in PrismConfig.__dataclass_fields__ else None
print(json.dumps(hashes, indent=0, sort_keys=True))
