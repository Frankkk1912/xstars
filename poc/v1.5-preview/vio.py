import sys; sys.argv=["x","v"]
from look import *
from PIL import Image, ImageDraw, ImageFont
small=wide([10,13,16,12],[2,2.4,3,2.2],8,["Vehicle","Drug A","Drug B","Combo"],8)
f=ImageFont.truetype("/System/Library/Fonts/PingFang.ttc",26) if os.path.exists("/System/Library/Fonts/PingFang.ttc") else ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",26)
opts=[("lines","A 中位线 + 四分位虚线"),("median","B 只留中位线"),("box","C 细白箱"),("dot","D 细线 + 圆点")]
rows=[]
for d,tag in ((DIST,"n=25"),(small,"n=8")):
    for m,_ in opts: L=Look(violin=m); L.save(L.groups("violin",d,"Score",30,10),f"{S}/out/v_{m}_{tag}.png",200); rows.append(Image.open(f"{S}/out/v_{m}_{tag}.png").convert("RGB"))
W=max(i.width for i in rows)+30; H=max(i.height for i in rows)+20; sh=Image.new("RGB",(W*4,H*2+50),"white"); dr=ImageDraw.Draw(sh)
for j,(m,t) in enumerate(opts): dr.text((j*W+70,8),t,font=f,fill="#1a1a1a")
for j,i in enumerate(rows): sh.paste(i,((j%4)*W,50+(j//4)*H+H-i.height))
sh.save(S+"/out/violin_options.png")
cells=[Image.open((lambda L,p:(L.save(L.groups("violin",DIST,"Score",30,10),p,170),p)[1])(Look(st,"standard",pl),f"{S}/out/vs_{st}_{pl}.png")).convert("RGB") for pl in ("xstars","gray") for st in ("tint","open","solid")]
W=max(i.width for i in cells)+20;H=max(i.height for i in cells)+12; sh=Image.new("RGB",(W*3,H*2),"white")
for j,i in enumerate(cells): sh.paste(i,((j%3)*W,(j//3)*H+H-i.height))
sh.save(S+"/out/violin_styles.png")
