import sys,os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S+"/v14")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from xstars.config import *; from xstars.application.analysis import analyze_dataframe
from xstars.plot_engine import export_figure; from xstars.styles import get_palette
from PIL import Image
r=np.random.default_rng(1)
def w(names,n=5): return pd.DataFrame({k:r.normal(1+.4*i,.2,n) for i,k in enumerate(names)})
cases=[("long",w(["Control","LPS","LPS + Drug A (1 µM)","LPS + Drug A (10 µM)","LPS + Inhibitor"]),{}),
("cjk",w(["对照组","模型组","低剂量","高剂量"]),{"y_label":"相对表达量"}),
("eight",w([f"G{i}" for i in range(1,9)]),{"show_ns":False}),
("nature",w(["Control","Low","High"]),{"journal_preset":JournalPreset.NATURE,"y_label":"Relative expression"})]
ims=[]
for n,d,k in cases:
    c=PrismConfig(palette=get_palette())
    for a,b in k.items(): setattr(c,a,b)
    try: export_figure(analyze_dataframe(d,c).figure,f"{S}/out/st_{n}.png",dpi=160); ims.append(Image.open(f"{S}/out/st_{n}.png").convert("RGB"))
    except Exception as e: print(n,repr(e)[:200])
W=max(i.width for i in ims);H=max(i.height for i in ims); sh=Image.new("RGB",(W*2,H*2),"white")
for k,i in enumerate(ims): sh.paste(i,((k%2)*W,(k//2)*H))
sh.save(S+"/out/stress_sheet.png")
