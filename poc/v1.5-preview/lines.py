import sys; sys.argv=["x","v"]
from look import *
from PIL import Image, ImageDraw, ImageFont
f=ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",26)
def grid(rows,cols,out):
    W=H=0; cells=[]
    for lab,L in rows:
        r=[]
        for c in cols:
            p=f"{S}/out/_l.png"; L.save(draw(L,c),p,180); r.append(Image.open(p).convert("RGB").copy())
        cells.append((lab,r)); W=max([W]+[i.width for i in r]); H=max([H]+[i.height for i in r])
    W+=30;H+=14; sh=Image.new("RGB",(W*len(cols)+210,H*len(rows)),"white"); d=ImageDraw.Draw(sh)
    for y,(lab,r) in enumerate(cells):
        d.multiline_text((10,y*H+H//2-40),lab,font=f,fill="#1a1a1a",spacing=8)
        for x,i in enumerate(r): sh.paste(i,(210+x*W,y*H+H-i.height))
    sh.save(out)
grid([("现在\n黑线",Look(lines="ink",soft=False)),("1 完全同色\n坐标轴深灰",Look(lines="same")),("2 同色深一档\n坐标轴深灰",Look(lines="deep")),("3 深灰\n坐标轴深灰",Look(lines="gray"))],("bar","box","violin"),S+"/out/line_colors.png")
grid([("浅色",Look()),("空心",Look("open")),("实心",Look("solid")),("灰度",Look(pal="gray")),("色盲友好",Look(pal="cvd")),("Lancet",Look(pal="lancet"))],("bar","box","violin"),S+"/out/line_check.png")
