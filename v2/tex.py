"""Painted textures (numpy + PIL)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from core import *
hx = lambda h: np.array([(h >> 16) & 255, (h >> 8) & 255, h & 255]) / 255.
def lerp(a, b, t): return a + (b - a) * t
def uvgrid(w, h):
    y, x = np.mgrid[0:h, 0:w]; return (x + .5) / w, (y + .5) / h
def over(base, col, a):
    """alpha compositing on an RGBA float image"""
    col = np.asarray(col, float); a = np.asarray(a)[..., None]; A = base[..., 3:]; o = a + A * (1 - a)
    rgb = np.where(o > 0, (col[..., :3] * a + base[..., :3] * A * (1 - a)) / np.maximum(o, 1e-6), col[..., :3])
    return np.concatenate([rgb, o], -1)
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
def poly(w, h, pts, ss=4):
    im = Image.new('L', (w * ss, h * ss)); d = ImageDraw.Draw(im)
    for p in pts: d.polygon([(float(x) * w * ss, float(y) * h * ss) for x, y in p], fill=255)
    return np.asarray(im.resize((w, h), Image.BOX), float) / 255

def eye_sheet(S=2048):
    H = S // 2; out = np.zeros((H, S, 4)); q = S // 4
    def put(c, a):
        from face import CELL
        u0, v0, u1, v1 = CELL[c]; x0, y0 = int(u0 * S), int(v0 * H); out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    # --- iris
    u, v = uvgrid(q, q); x, y = (u * 2 - 1) * 1.03, -(v * 2 - 1) * 1.03; r = np.hypot(x, y); e = 2.2 / q * 2
    t = (y + 1) / 2                                        # 0 bottom .. 1 top
    stops = [(0, hx(0xe3c4ff)), (.22, hx(0xbd93f7)), (.45, hx(0x8a63dd)), (.68, hx(0x5b3fae)), (1, hx(0x33225f))]
    ts = [s[0] for s in stops]; col = np.stack([np.interp(t, ts, [s[1][k] for s in stops]) for k in range(3)], -1)
    an = np.arctan2(y, x); rng = np.random.default_rng(3)
    st = sum(np.sin(an * f + p) for f, p in zip((17, 29, 43), rng.uniform(0, 6, 3))) / 3
    col = col * (1 + .13 * st * smooth(.25, .6, r) * smooth(1, .8, r))[..., None]
    glow = np.exp(-(((x) / .62) ** 2 + ((y + .62) / .30) ** 2)); col = lerp(col, hx(0xf6dcff), (glow * .55)[..., None])
    col = lerp(col, hx(0x2c1c55), (smooth(.80, .95, r) * .85)[..., None])
    col = lerp(col, hx(0x7a55d0), (np.exp(-((r - .76) / .05) ** 2) * .35)[..., None])
    pr = np.hypot(x / .30, (y - .04) / .40); col = lerp(col, hx(0x1b1033), smooth(1.08, .90, pr)[..., None])
    col = lerp(col, hx(0x6a49bb), (np.exp(-((pr - 1.22) / .10) ** 2) * .4)[..., None])
    put('iris', np.dstack([col, smooth(1, 1 - e, r)]))
    # --- highlights
    h = np.zeros((q, q, 4)); P = [[(.40, .20), (.545, .17), (.575, .265), (.49, .36), (.42, .30)]]
    h = over(h, np.ones(3), gaussian_filter(poly(q, q, P), 1.2) * .97); h = over(h, hx(0xf5e6ff), smooth(1.1, .8, np.hypot((u - .66) / .045, (v - .70) / .055)) * .85)
    h = over(h, hx(0xd9b8ff), smooth(1.1, .7, np.hypot((u - .28) / .03, (v - .64) / .05)) * .7); put('hi', h)
    # --- sclera
    c = lerp(hx(0xf3eff9), hx(0xb7a9cf), smooth(.52, .20, v)[..., None]); c = lerp(c, hx(0xd9b9c9), (smooth(.75, 1, np.abs(u * 2 - 1)) * .35)[..., None]); put('sclera', np.dstack([c, np.ones_like(u)]))
    # --- mouth inside: dark, tongue, teeth. cell spans y MY-.020 .. MY+.013
    X, Y = (u * 2 - 1) * .0175, -(v * 2 - 1) * .0165 - .0035; c = np.broadcast_to(hx(0x6e2b3f), (q, q, 3)).copy()
    c = lerp(c, hx(0x43182b), smooth(-.002, .004, Y)[..., None]); tg = np.hypot(X / .0085, (Y + .0130) / .0068); c = lerp(c, hx(0xe08a92), smooth(1.06, .96, tg)[..., None])
    c = lerp(c, hx(0xf0a9ab), (np.exp(-((X / .003) ** 2 + ((Y + .0085) / .002) ** 2)) * .6)[..., None])
    te = (smooth(-.0022, -.0018, Y - (.0006 * (X / .008) ** 2)) * (np.abs(X) < .0125)); c = lerp(c, hx(0xfbf6f8), te[..., None]); put('mouth', np.dstack([c, np.ones_like(u)]))
    # --- upper lash: u along the lid (wing in the last 16%), v: 1 = below the lid edge
    w, hh = S, H // 4; dark, warm = hx(0x1a1122), hx(0x4b2f4e); LEN = 1.0
    ux = np.linspace(0, 1, 400); th = PchipInterpolator([0, .05, .2, .45, .7, .82, .90, 1], np.array([.02, .10, .22, .31, .37, .38, .24, .0]))(ux)
    bot = PchipInterpolator([0, .1, .5, .8, .86, 1], [.995, .99, .985, .99, .93, .80])(ux); base = .875
    bot = np.where(ux < .83, .955, np.interp(ux, [.83, .9, 1], [.955, .90, .74])); top = np.minimum(np.where(ux < .84, base, np.interp(ux, [.84, 1], [base, .74])) - th, bot)
    polys = [np.vstack([np.stack([ux, top], 1), np.stack([ux, bot], 1)[::-1]])]
    for a, l, lean, wd in [(.80, .42, .085, .030), (.72, .36, .070, .026), (.63, .30, .055, .022), (.885, .30, .085, .030), (.52, .24, .040, .018), (.40, .20, .022, .015), (.055, .22, -.022, .018), (.10, .16, -.02, .014), (.20, .12, -.008, .012)]:
        y0 = np.interp(a, ux, top) + .10; tip = (a + lean, max(y0 - .10 - l, .02)); m1 = (a + lean * .35 + wd * .28, y0 - .10 - l * .45); m2 = (a + lean * .35 - wd * .30, y0 - .10 - l * .42)
        polys.append([(a - wd / 2, y0), m2, tip, m1, (a + wd / 2, y0)])
    polys.append([(.80, .93), (.90, .90), (.955, .99), (.89, .965), (.82, .965)])        # lower spike of the wing
    m = poly(w, hh, polys); U, Vv = uvgrid(w, hh); c = lerp(warm, dark, smooth(.02, .22, U)[..., None]) ; c = lerp(c, hx(0x5a3a6a), (.35 * smooth(.45, .25, Vv) * smooth(.9, .5, U))[..., None]); put('lash', np.dstack([c, m]))
    # --- lower lash
    w, hh = S // 2, H // 8; ux = np.linspace(0, 1, 200); th = np.interp(ux, [0, .25, .5, .85, .97, 1], [.0, .035, .05, .11, .10, .0]); y0 = .20
    polys = [np.vstack([np.stack([ux, np.full(200, y0)], 1), np.stack([ux, y0 + th], 1)[::-1]])]
    for a, l, lean in [(.88, .42, .045), (.78, .36, .03), (.66, .28, .015), (.52, .18, .0)]: polys.append([(a - .008, y0 + .04), (a + lean, y0 + .06 + l), (a + .010, y0 + .04)])
    m = poly(w, hh, polys); put('low', np.dstack([np.broadcast_to(hx(0x4a2c50), (hh, w, 3)), m * .85]))
    U, Vv = uvgrid(w, hh); a = np.exp(-((Vv - .5) / .16) ** 2) * smooth(.02, .25, U) * smooth(.99, .75, U); put('crease', np.dstack([np.broadcast_to(hx(0x9a6576), (hh, w, 3)), a * .75]))
    tk = .30 * smooth(0, .12, U) * smooth(1.0, .45, U) + .03; a = smooth(tk + .05, tk - .05, np.abs(Vv - .5)) * smooth(0, .03, U) * smooth(1, .97, U); put('brow', np.dstack([np.broadcast_to(hx(0x6f5d88), (hh, w, 3)), a * .92]))
    w = S // 4; U, Vv = uvgrid(w, hh); tk = .10 + .16 * np.abs(U * 2 - 1) ** 3 * smooth(1, .93, np.abs(U * 2 - 1)); a = smooth(tk + .08, tk - .02, np.abs(Vv - .5)); put('mline', np.dstack([lerp(hx(0xb0606c), hx(0x74384c), (np.abs(U * 2 - 1) ** 2)[..., None]), a * .95]))
    a = smooth(.95, .15, Vv) * .62; put('shade', np.dstack([np.broadcast_to(hx(0x4a3570), (hh, w, 3)), a]))
    return img(out)

SKIN, SKSH = hx(0xfbe9e4), hx(0xe9c0c4)
def skin_sheet(S=2048):
    c = np.broadcast_to(SKIN, (S, S, 3)).copy(); h = S // 2; u, v = uvgrid(h, h)
    x = (u - .5) / .98 * .2; y = 1.365 + (1 - v) / .98 * .24
    f = np.broadcast_to(SKIN, (h, h, 3)).copy(); pk = hx(0xf3a3a8)
    for s in (1, -1):
        b = np.exp(-(((x - s * .043) / .0165) ** 2) - ((y - 1.4375) / .0085) ** 2); f = lerp(f, pk, (b * .34)[..., None])
    f = lerp(f, hx(0xffffff), (np.exp(-((x + .0008) / .0016) ** 2 - ((y - 1.4415) / .0022) ** 2) * .9)[..., None])               # nose light
    f = lerp(f, hx(0xd98f94), (np.exp(-((x - .0012) / .0022) ** 2 - ((y - 1.4358) / .0009) ** 2) * .62)[..., None])
    f = lerp(f, hx(0xf4b7b6), (np.exp(-((x) / .0055) ** 2 - ((y - 1.4060) / .0016) ** 2) * .40)[..., None])                      # lower lip
    f = lerp(f, hx(0xdcaebb), (smooth(1.500, 1.530, y) * .60)[..., None])                                                       # shadow of bangs/cap
    for s in (1, -1): f = lerp(f, hx(0xf0bdb9), (np.exp(-(((x - s * .041) / .018) ** 2) - ((y - 1.4745) / .0035) ** 2) * .35)[..., None])
    c[:h, :h] = f
    c[:h // 8, h:h + h // 16] = SKIN; c[int(.05 * S):int(.08 * S), h:h + h // 8] = hx(0xeeb5b2)
    return c
