import base64, io
from PIL import Image
def enc(path, colors=96):
    im = Image.open(path).convert("RGB"); w, h = im.size; b = io.BytesIO()
    im.quantize(colors, dither=0).save(b, "PNG", optimize=True)
    return w, h, "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
