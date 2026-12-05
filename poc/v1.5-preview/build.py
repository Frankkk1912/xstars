import sys,os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
from look import *; from batch_enc import enc
import json,re
from PIL import Image
t=open(S+"/page.html.tpl").read()
def src(p): return enc(p,128)
def fig(p,dpi,cap): w,h,u=src(p); return f'<figure><figcaption>{cap}</figcaption><img src="{u}" width="{round(w/dpi*96)}" height="{round(h/dpi*96)}" alt="{cap}"></figure>'
def pair(a,da,b,name): return '<div class="pair">'+fig(a,da,name+"，v1.4 现状")+fig(b,220,name+"，建议")+'</div>'
L=Look(); P=[]
for nm,ch,cur in (("柱状","bar","cur_bar4"),("小提琴","violin","cur_violin"),("折线","line","cur_line"),("剂量曲线","dose","cur_dose")):
    p=f"{S}/out/n_{ch}.png"; L.save(draw(L,ch),p,220); P.append(pair(f"{S}/out/{cur}.png",200,p,nm))
r=np.random.default_rng(1); w=lambda names,n=5: pd.DataFrame({k:r.normal(1+.4*i,.2,n) for i,k in enumerate(names)})
R=[]
for nm,f,names,yl,top in (("长组名","long",["Control","LPS","LPS + Drug A (1 µM)","LPS + Drug A (10 µM)","LPS + Inhibitor"],"Relative expression",3),("中文","cjk",["对照组","模型组","低剂量","高剂量"],"相对表达量",3),("8 个组","eight",[f"G{i}" for i in range(1,9)],"Value",5)):
    p=f"{S}/out/n_{f}.png"; L.save(L.groups("bar",w(names),yl,top,1),p,220); R.append(pair(f"{S}/out/st_{f}.png",160,p,nm))
from xstars.application.analysis import analyze_dataframe
from xstars.plot_engine import export_figure
from xstars.styles import get_palette
r2=np.random.default_rng(4); d2=pd.DataFrame({k:r2.normal(m,.16,6) for k,m in (("Control",1),("Treated",1.7))})
export_figure(analyze_dataframe(d2,PrismConfig(palette=get_palette(),y_label="Relative intensity")).figure,S+"/out/st_two.png",dpi=160)
L.save(L.groups("bar",d2,"Relative intensity",None,None),S+"/out/n_two.png",220); R.insert(0,pair(S+"/out/st_two.png",160,S+"/out/n_two.png","2 个组"))
W,H,U=src(S+"/out/n_bar.png")
t=t.replace("__DEF__",U).replace("__DW__",str(round(W/220*96))).replace("__DH__",str(round(H/220*96))).replace("__PAIRS__","".join(P)).replace("__REAL__","".join(R)).replace("__PALS__",json.dumps(PALS))
open(S+"/page/index.html","w").write(t); print(len(t)//1024,"KB")
