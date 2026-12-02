"""Compose promo sheets from transparent renders.
usage: python3 promo.py <out.png> <cols> <tile_w> <tile_h> "<title>" img:label [img:label ...]"""
import sys
from PIL import Image, ImageDraw, ImageFont
F = lambda sz: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', sz)
out, cols, tw, th, title = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
items = [a.rsplit(':', 1) for a in sys.argv[6:]]
rows = (len(items) + cols - 1) // cols; LB = 64
im = Image.new('RGB', (cols * tw, rows * (th + LB) + 110)); d = ImageDraw.Draw(im)
for y in range(im.height):
    t = y / im.height
    d.line([(0, y), (im.width, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip((238, 234, 248), (200, 192, 226))))
d.text((40, 30), title, fill=(60, 40, 110), font=F(54))
for i, (f, label) in enumerate(items):
    t = Image.open(f).convert('RGBA').resize((tw, th))
    x = (i % cols) * tw; y = 110 + (i // cols) * (th + LB)
    im.paste(t, (x, y), t)
    w = d.textlength(label, font=F(34)); d.text((x + (tw - w) / 2, y + th + 8), label, fill=(70, 50, 120), font=F(34))
im.save(out)
