import sys; sys.argv=["x","v"]
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from look import *
from PIL import Image, ImageDraw, ImageFont
F=ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",24); r=np.random.default_rng(4)
def mk(names,n=6): return pd.DataFrame({k:r.normal(1+.5*i,.17,n) for i,k in enumerate(names)})
cases=[("2 组，普通组名",mk(["Control","Treated"])),("2 组，稍长",mk(["Untreated","Scramble"])),("2 组，很长的单词",mk(["Vehicle","Dexamethasone"])),("2 组，可换行",mk(["Control","LPS + Drug A (10 µM)"])),("2 组，n=3",mk(["siNC","siRNA"],3)),("3 组",mk(["Control","Low","High"])),("5 组",mk(["Control","A","B","C","D"])),("8 组",mk([f"G{i}" for i in range(1,9)]))]
cells=[]
for t,d in cases:
    L=Look(); p=f"{S}/out/_t.png"; f=L.groups("bar",d,"Relative intensity",None,None); ax=f.axes[0]; w=ax.get_position().width*f.get_size_inches()[0]; L.save(f,p,160); i=Image.open(p).convert("RGB").copy(); m=f"绘图区宽 {w*25.4:.0f} mm（{w/d.shape[1]:.2f} in/组）"; cells.append((t,m,i)); print(t,m)
W=max(i.width for *_,i in cells[:7])+60; W8=max(i.width for *_,i in cells)+30; H=max(i.height for *_,i in cells)+80; sh=Image.new("RGB",(W*4+max(0,W8-W),H*2),"white"); d=ImageDraw.Draw(sh)
for j,(t,m,i) in enumerate(cells): x,y=(j%4)*W,(j//4)*H; d.text((x+14,y+8),t,font=F,fill="#1a1a1a"); d.text((x+14,y+38),m,font=F,fill="#666"); sh.paste(i,(x+10,y+H-i.height))
sh.save(S+"/out/two_rule.png")
