import sys; sys.argv=["x","v"]
from look import *
from PIL import Image, ImageDraw, ImageFont
f=ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",26)
cells=[]
for lab,br,vs in (("细线，只比对照组","line",True),("带小竖脚，只比对照组","tips",True),("细线，全部两两比较","line",False),("带小竖脚，全部两两比较","tips",False)):
    L=Look(bracket=br); p=f"{S}/out/_b1.png"; L.save(L.groups("bar",BAR,"Relative intensity",4,1,vs),p,190); cells.append((lab,Image.open(p).convert("RGB").copy()))
W=max(i.width for _,i in cells)+40; H=max(i.height for _,i in cells)+60; sh=Image.new("RGB",(W*4,H),"white"); d=ImageDraw.Draw(sh)
for j,(lab,i) in enumerate(cells): d.text((j*W+60,8),lab,font=f,fill="#1a1a1a"); sh.paste(i,(j*W,H-i.height))
sh.save(S+"/out/brackets.png")
