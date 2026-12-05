import sys,os; S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
from look import *
import base64, io, json, time
from PIL import Image
os.makedirs(S+"/page",exist_ok=True)
def enc(path, colors=96):
    im=Image.open(path).convert("RGB"); w,h=im.size; b=io.BytesIO(); im.quantize(colors,dither=0).save(b,"PNG",optimize=True); return w,h,"data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()
t=time.time(); DPI=220
for chart in ("bar","violin","box","line","dose"):
    out={}
    for st in (("tint","open","solid") if chart in ("bar","violin","box") else ("any",)):
        for sz in SIZES:
            for pl in PALS:
                for fr in (0,1):
                    L=Look("tint" if st=="any" else st,sz,pl,bool(fr)); L.save(draw(L,chart),S+"/out/_b.png",DPI); w,h,u=enc(S+"/out/_b.png"); out[f"{st}-{sz}-{pl}-{fr}"]=[round(w/DPI*96),round(h/DPI*96),u]
    open(f"{S}/page/img-{chart}.js","w").write("(window.IMG=window.IMG||{})."+chart+"="+json.dumps(out)+";")
    print(chart,len(out),os.path.getsize(f"{S}/page/img-{chart}.js")//1024,"KB",round(time.time()-t),"s",flush=True)
