# usage: python3 sheet.py out.png cols img1 img2 ...  (tiles screenshots into one sheet)
import sys
from PIL import Image
out, cols, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
ims = [Image.open(f).resize((450, 600)) for f in files]
rows = (len(ims) + cols - 1) // cols
W = Image.new('RGB', (450 * cols, 600 * rows), (220, 216, 230))
for i, im in enumerate(ims): W.paste(im, ((i % cols) * 450, (i // cols) * 600))
W.save(out)
