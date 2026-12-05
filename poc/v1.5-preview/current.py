import sys, os
S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S+"/v14")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from xstars.config import *
from xstars.application.analysis import analyze_dataframe
from xstars.plot_engine import export_figure
from xstars.styles import get_palette
print("palette dataclass default:", PrismConfig().palette[:4]); print("palette via dialog:", get_palette()[:4])
def wide(mus, sd, n, names, seed):
    r=np.random.default_rng(seed); return pd.DataFrame({k:r.normal(m,s,n) for k,m,s in zip(names,mus,sd)})
bar4=wide([1,1.35,2.1,2.9],[.12,.2,.25,.3],6,["Control","Low","Mid","High"],3)
bar3=wide([1,1.9,1.4],[.08,.2,.18],3,["siNC","siRNA-1","siRNA-2"],5)
vio=wide([10,13,16,12],[2,2.4,3,2.2],25,["Vehicle","Drug A","Drug B","Combo"],8)
ct=wide([1,2.6,.45],[.1,.5,.06],4,["siNC","OE","KD"],2).abs()
dose=pd.DataFrame({c:np.random.default_rng(i).normal(m,4,6) for i,(c,m) in enumerate([("Control",100),("0.1 µM",98),("0.3 µM",92),("1 µM",76),("3 µM",48),("10 µM",22),("30 µM",10)])})
def run(name, df, **k):
    c=PrismConfig(palette=get_palette()); 
    for a,b in k.items(): setattr(c,a,b)
    res=analyze_dataframe(df,c)
    figs=[getattr(res,"figure",None)]+[getattr(res,n,None) for n in ("dose_figure","curve_figure")]
    fig=[f for f in figs if f is not None]
    f=fig[0]; export_figure(f,f"{S}/out/{name}.png",dpi=200); return res
run("cur_bar4",bar4,y_label="Relative intensity")
run("cur_bar3",bar3,y_label="Fold change",experiment_preset=ExperimentPreset.WB,preset_control_group="siNC")
run("cur_violin",vio,chart_type=ChartType.VIOLIN,y_label="Score")
run("cur_line",bar4,chart_type=ChartType.LINE,y_label="Relative intensity")
try: run("cur_dose",dose,experiment_preset=ExperimentPreset.CCK8,preset_control_group="Control",preset_dose_figure=DoseFigure.DOSE_RESPONSE,preset_fit_ic50=True)
except Exception as e: print("dose",repr(e))
from xstars.application.analysis import plot_standard_curve
std=pd.DataFrame({str(c):[0.05+2.4/(1+(60/c)**1.2)*f for f in (.97,1.03)] for c in (7.8,15.6,31.2,62.5,125,250,500)})
try:
    fit,f=plot_standard_curve(std,PrismConfig(palette=get_palette())); export_figure(f,f"{S}/out/cur_std.png",dpi=200)
except Exception as e: print("std",repr(e))
# facts
from xstars.plot_engine import PlotEngine
def facecolors(preset):
    c=PrismConfig(palette=get_palette(),experiment_preset=preset); f=PlotEngine(c).plot(ct,None); ax=f.axes[0]
    from matplotlib.patches import Rectangle
    return [matplotlib.colors.to_hex(p.get_facecolor()) for p in ax.patches if isinstance(p,Rectangle)][:3]
print("defined",get_palette()[:3],"WB fill",facecolors(ExperimentPreset.WB),"qPCR fill",facecolors(ExperimentPreset.QPCR))
def xs(): 
    f=PlotEngine(PrismConfig()).plot(bar4,None); return np.concatenate([np.asarray(c.get_offsets())[:,0] for c in f.axes[0].collections])
print("jitter identical across two renders:", np.allclose(xs(),xs()))
def ci_half(ct_type):
    f=PlotEngine(PrismConfig(error_bar=ErrorBarType.CI95,chart_type=ct_type,show_points=False)).plot(bar3,None); ax=f.axes[0]
    if ct_type is ChartType.BAR_SCATTER:
        return [round(float(np.ptp(l.get_ydata()))/2,3) for l in ax.lines if np.ptp(l.get_ydata())>0]
    return [round(float(np.ptp(s[:,1]))/2,3) for s in ax.collections[0].get_segments()]
print("CI95 half width n=3: bar",ci_half(ChartType.BAR_SCATTER),"again",ci_half(ChartType.BAR_SCATTER),"line",ci_half(ChartType.LINE))
def barci():
    f=PlotEngine(PrismConfig(error_bar=ErrorBarType.CI95,show_points=False)).plot(bar3,None)
    out=[]
    for l in f.axes[0].lines:
        y=np.asarray(l.get_ydata(),float); y=y[np.isfinite(y)]
        if y.size and np.ptp(y)>0: out.append(round(float(np.ptp(y))/2,3))
    return out
print("bar CI95 half widths:",barci(),barci(),barci())
