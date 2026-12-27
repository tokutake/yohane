import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter
from core import *
from tex import *
from atlas import CELL, SOL, S
C = dict(black=0x2a2632, dark=0x37313f, metal=0xd5d0e2, metald=0x8f88a3, purple=0x6a4bb4, lav=0xcfc6ea, white=0xf1edf8, violet=0x8f6fd8, glow=0xa57cf5, gold=0xd9b27a, bandage=0xe9dccb, grey=0x5a5266, steel=0xb1aac2, red=0xb06070, plum=0x4c3a78, ink=0x18141f)
C = {k: hx(v) for k, v in C.items()}
class Cv:
    """cell canvas with anti-aliased vector drawing in 0..1 coordinates"""
    def __init__(s, c, base):
        a, b, x, y = CELL[c]; s.w, s.h = round((x - a) * S), round((y - b) * S); s.a = np.broadcast_to(np.asarray(base, float), (s.h, s.w, 3)).copy(); s.u, s.v = uvgrid(s.w, s.h)
    def mask(s, fn, ss=3):
        im = Image.new('L', (s.w * ss, s.h * ss)); fn(ImageDraw.Draw(im), lambda p: [(float(x) * s.w * ss, float(y) * s.h * ss) for x, y in p], ss); return np.asarray(im.resize((s.w, s.h), Image.BOX), float) / 255
    def put(s, m, col, k=1.): s.a = lerp(s.a, np.asarray(col), (np.clip(m, 0, 1) * k)[..., None]); return s
    def poly(s, p, col, k=1., blur=0):
        m = s.mask(lambda d, f, ss: d.polygon(f(p), fill=255)); return s.put(gaussian_filter(m, blur) if blur else m, col, k)
    def line(s, p, col, w=2, k=1., blur=0):
        m = s.mask(lambda d, f, ss: d.line(f(p), fill=255, width=int(w * ss), joint='curve')); return s.put(gaussian_filter(m, blur) if blur else m, col, k)
    def curve(s, p, *a, **k): return s.line(spline(np.array(p, float), 40), *a, **k)
    def shade(s, m, k): s.a = s.a * (1 + (k - 1) * np.clip(m, 0, 1))[..., None]; return s

def fold(c, pts, w, sgn, k):
    """painted cloth fold: soft on one side, crisp on the other"""
    pts = spline(np.array(pts, float), 30); L = np.linspace(0, 1, 30); wd = w * np.sin(np.pi * L) ** .8; d = nrm(np.gradient(pts, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1); return np.vstack([pts, (pts + n * (sgn * wd)[:, None])[::-1]])

def jbody():
    c = Cv('jbody', C['black']); y2v = lambda y: (1.29 - y) / .54; c.shade(smooth(.55, .95, c.v), .90); rng = np.random.default_rng(1)
    c.a = lerp(c.a, hx(0x3d3547), (.55 * smooth(.6, .1, np.abs(c.u - .27) * 3.2) * smooth(.95, .5, c.v))[..., None]); c.a = lerp(c.a, hx(0x3d3547), (.45 * smooth(.6, .1, np.abs(c.u - .82) * 3.2))[..., None])
    for u0, v0, l, w, s_ in [(.24, .55, .30, .035, 1), (.33, .62, .26, .03, -1), (.44, .5, .32, .04, 1), (.58, .55, .3, .04, -1), (.68, .45, .34, .05, 1), (.80, .6, .28, .04, -1), (.90, .42, .34, .045, 1), (.74, .74, .16, .05, 1), (.28, .78, .12, .03, 1), (.52, .76, .13, .04, -1), (.96, .7, .18, .04, -1)]:
        p = [(u0, v0), (u0 + .015 * s_, v0 + l * .4), (u0 - .02 * s_, v0 + l)]; c.poly(fold(c, p, w, s_, 1), hx(0x1c1824), .8, 1.); c.poly(fold(c, p, w * .45, -s_, 1), hx(0x544a62), .55, 1.2)
    # seams, piping, zip
    c.line([(.335, .16), (.33, .48)], C['lav'], 13); c.line([(.335, .16), (.33, .48)], C['violet'], 3, .5); c.line([(.345, .16), (.34, .48)], C['ink'], 2.5); c.line([(.322, .16), (.318, .48)], C['ink'], 2.5)
    c.line([(.375, .62), (.33, .78), (.33, .90)], C['violet'], 15); c.line([(.383, .62), (.338, .78), (.338, .90)], C['ink'], 2.5)
    c.line([(1, .05), (1, .9)], C['ink'], 5); c.line([(.62, .0), (.60, .5), (.64, .9)], C['ink'], 2.5, .9)
    c.line([(.66, .745), (.78, .755), (.98, .735)], C['plum'], 18); c.line([(.66, .727), (.78, .737), (.98, .717)], C['ink'], 2); c.line([(.66, .763), (.78, .773), (.98, .753)], C['ink'], 2)
    # pocket
    c.line([(.215, .66), (.265, .80)], C['ink'], 5); c.line([(.222, .66), (.272, .80)], hx(0x6a5f7b), 2, .8)
    r = smooth(y2v(.796), y2v(.792), c.v); rib = .5 + .5 * np.sin(c.u * 2 * np.pi * 95); c.a = lerp(c.a, lerp(hx(0x1b1722), hx(0x3f3849), rib[..., None]), r[..., None]); c.line([(0, y2v(.796)), (1, y2v(.796))], C['ink'], 4)
    return c.a
def sleeve():
    c = Cv('sleeve', C['black']); L = .4957; import clothes; T = clothes.SLEN[-1] + .03; sv = lambda s: (s + .03) / T; u, v = c.u, c.v            # u .5 = outer side, .75 = front
    c.a = lerp(c.a, hx(0x40374a), (.6 * smooth(.35, .05, np.abs(u - .70)) * smooth(.95, .3, v))[..., None])
    W_, Lv = C['white'], hx(0xd9d1ee)
    # upper horizontal band then two diagonal side panels each side of the strap
    b0, b1 = sv(.085), sv(.128); c.poly([(0, b0 + .02), (.25, b0), (.5, b0 - .01), (.75, b0), (1, b0 + .02), (1, b1 + .02), (.75, b1), (.5, b1 - .01), (.25, b1), (0, b1 + .02)], Lv)
    for g in (1, -1):
        X = lambda x: .5 + g * x; c.poly([(X(.03), b1 - .02), (X(.165), b1 + .005), (X(.150), sv(.20)), (X(.085), sv(.30)), (X(.03), sv(.325))], Lv); c.poly([(X(.03), sv(.20)), (X(.10), sv(.23)), (X(.085), sv(.30)), (X(.03), sv(.325))], hx(0xb49be8), .8, 3)
        c.line([(X(.165), b1 + .005), (X(.150), sv(.20)), (X(.085), sv(.30)), (X(.03), sv(.325))], C['ink'], 3)
        c.poly([(X(.05), sv(.375)), (X(.20), sv(.350)), (X(.22), sv(.362)), (X(.06), sv(.395))], C['violet'], .9, 1.5)
    c.poly([(.02, b0 + .035), (.3, b0 + .02), (.3, b0 + .045), (.02, b0 + .06)], hx(0xb9aade), .7, 3); c.poly([(.7, b0 + .02), (.98, b0 + .03), (.98, b0 + .05), (.72, b0 + .045)], hx(0xb9aade), .8, 3)
    for y in (b0, b1): c.line([(0, y + .02), (.25, y), (.5, y - .01), (.75, y), (1, y + .02)], C['ink'], 3)
    for u0, s0, du, ds, w, s_ in [(.62, .16, .22, .05, .05, 1), (.60, .22, .25, -.02, .05, 1), (.68, .30, .2, .045, .045, -1), (.64, .345, .28, .01, .04, 1), (.88, .26, .16, .05, .05, 1), (.12, .16, .2, .04, .05, 1), (.10, .24, .25, .03, .05, -1), (.05, .33, .3, .02, .045, 1), (.80, .19, .12, .07, .04, 1), (.70, .02, .12, .05, .04, 1), (.2, .03, .12, .05, .04, 1)]:
        p = [(u0, sv(s0)), (u0 + du * .5, sv(s0 + ds * .8)), (u0 + du, sv(s0 + ds))]; c.poly(fold(c, p, w, s_, 1), hx(0x1c1824), .7, 1.); c.poly(fold(c, p, w * .4, -s_, 1), hx(0x5b5069), .5, 1.2)
    t = sv(.395); r = smooth(t - .004, t + .004, v); rib = .5 + .5 * np.sin(u * 2 * np.pi * 40); c.a = lerp(c.a, lerp(hx(0x1b1722), hx(0x453d50), rib[..., None]), r[..., None]); c.line([(0, t), (1, t)], C['ink'], 4); return c.a
def lining():
    c = Cv('lining', C['purple']); c.a = lerp(c.a, hx(0x4a3390), smooth(.2, 1, c.v)[..., None])
    for u0, w in ((.1, .06), (.3, .05), (.45, .08), (.62, .05), (.8, .08), (.93, .05)): c.poly(fold(c, [(u0, .1), (u0 + .03, .5), (u0 - .02, .95)], w, 1, 1), hx(0x3b2878), .8, 2); c.poly(fold(c, [(u0, .1), (u0 + .03, .5), (u0 - .02, .95)], w * .4, -1, 1), hx(0x8a6cd6), .6, 2)
    return c.a
def hood():
    c = Cv('hood', C['black']); x = np.linspace(0, 1, 40); au = np.abs(x * 2 - 1); e = .40 + .24 * (1 - au) ** 1.3 - .06 * au
    c.poly(np.vstack([[(0, 0), (1, 0)], np.stack([x, e], 1)[::-1]]), C['lav']); c.line(np.stack([x, e], 1), C['ink'], 4); c.line(np.stack([x, np.full(40, .30)], 1), hx(0x8f7cc4), 3, .8)
    for a, b in ((.15, .30), (.3, .42), (.72, .60), (.85, .7)): c.poly(fold(c, [(a, .30), ((a + b) / 2, .40), (b, .46)], .05, 1, 1), hx(0xa896d8), .8, 1.5)
    c.line([(.5, .30), (.5, .64)], hx(0x7c69b4), 3)
    for a, b, s_ in ((.18, .36, 1), (.3, .45, 1), (.82, .64, -1), (.7, .55, -1)): c.poly(fold(c, [(a, .58), ((a + b) / 2, .76), (b, .90)], .06, s_, 1), hx(0x18141f), .8, 1.5); c.poly(fold(c, [(a, .58), ((a + b) / 2, .76), (b, .90)], .02, -s_, 1), hx(0x5b5069), .7, 1.5)
    return c.a
def crop():
    c = Cv('crop', C['white']); X = lambda x: .25 + x / .23 * .5; Y = lambda y: (1.345 - y) / .22; c.a = lerp(c.a, hx(0xc9bfe2), (.75 * smooth(Y(1.185), Y(1.14), c.v))[..., None]); c.a = lerp(c.a, hx(0xc9bfe2), (.6 * smooth(.055, .10, np.abs((c.u % .5) - .25) / .5 * .23))[..., None])
    ink = hx(0x2a2433)
    for s in (1, -1):
        q = lambda P: [(X(s * x), Y(1.21 + y)) for x, y in P]
        P1 = [(.004, .010), (.016, .022), (.030, .027), (.044, .022), (.056, .024), (.049, .015), (.054, .006), (.043, .011), (.034, .006), (.037, -.004), (.026, .003), (.018, -.006), (.018, -.018), (.010, -.009), (.004, -.022)]
        c.poly(q(P1), ink); c.poly(q([(.014, .014), (.026, .021), (.038, .018), (.026, .013), (.019, .006)]), C['white'], .95); c.poly(q([(.008, -.012), (.020, -.022), (.035, -.036), (.027, -.020), (.016, -.008)]), ink); c.poly(q([(.022, -.006), (.034, -.012), (.043, -.026), (.030, -.017)]), ink)
        c.line(q([(.046, .021), (.052, .012)]), ink, 4); c.poly(q([(.0, .018), (.004, .010), (.004, -.022), (.0, -.030)]), ink)
        for a, b in (((.085, -.05), (.05, -.03)), ((.09, -.02), (.062, -.012)), ((.02, -.055), (.028, -.036)), ((.055, -.06), (.047, -.038))): c.poly(fold(c, q([a, ((a[0] + b[0]) / 2 + .003, (a[1] + b[1]) / 2), b]), .018, s, 1), hx(0xb0a3d2), .7, 1.5)
        c.curve(q([(.004, .066), (.03, .078), (.052, .095)]), hx(0x9d92b8), 3, .9)
        for a in ((.03, -.048), (.07, -.055), (.075, .012)): c.poly(q([(a[0], a[1]), (a[0] + .006, a[1] + .002), (a[0] + .009, a[1] - .002), (a[0] + .003, a[1] - .003)]), hx(0x857a9c))
    return c.a
def shorts():
    c = Cv('shorts', C['dark']); X = lambda x: x / .16 * .49; Y = lambda y: (1.04 - y) / .225; c.a = lerp(c.a, hx(0x26212e), smooth(Y(.93), Y(.82), c.v)[..., None])
    for o in (0, .5):
        for x, w, s_ in ((.028, .02, 1), (.052, .02, 1), (.082, .02, -1), (.11, .02, 1)): p = [(o + X(x), Y(1.0)), (o + X(x + .004), Y(.92)), (o + X(x + .008), Y(.835))]; c.poly(fold(c, p, w, s_, 1), C['ink'], .75, 1.2); c.line(spline(p, 20), C['ink'], 2.5); c.poly(fold(c, p, w * .4, -s_, 1), hx(0x5d5469), .5, 1.2)
        c.line([(o, Y(.838)), (o + .5, Y(.838) - .01)], hx(0x6e6580), 2, .8); c.line([(o + X(.0), Y(1.03)), (o, Y(.85))], C['ink'], 6)
        for y, x0 in ((.885, .01), (.875, .02), (.862, .012)): c.poly(fold(c, [(o + X(x0), Y(y)), (o + X(x0 + .02), Y(y + .006)), (o + X(x0 + .045), Y(y + .018))], .02, 1, 1), C['ink'], .7, 1.)
    c.line([(X(.012), Y(1.0)), (X(.014), Y(.94)), (X(.004), Y(.905))], hx(0x6e6580), 2, .8); c.line([(X(.09), Y(1.0)), (X(.118), Y(.94))], C['ink'], 5); c.line([(X(.093), Y(1.0)), (X(.121), Y(.94))], hx(0x6e6580), 2)
    c.a[:int(Y(1.031) * c.h)] = C['ink']; return c.a
def band():
    c = Cv('band', C['black']); c.put(smooth(.2, .0, c.v), hx(0x5b5168)); c.put(smooth(.85, 1., c.v), C['ink']); [c.line([(0, y), (1, y)], hx(0x7d728f), 2, .8) for y in (.14, .86)]
    for x in np.arange(.10, .5, .05): c.put(smooth(1, .8, np.hypot((c.u - x) * 512 / 8, (c.v - .5) * 123 / 8)), C['metal']); c.put(smooth(1, .7, np.hypot((c.u - x) * 512 / 5, (c.v - .5) * 123 / 5)), C['ink'])
    for x in (.085, .27, .62, .85): c.poly([(x, 0), (x + .022, 0), (x + .022, 1), (x, 1)], C['metal'] if x in (.27,) else C['ink'])
    c.poly([(.155, .0), (.215, .0), (.215, 1), (.155, 1)], hx(0xd9d1ee)); c.put(smooth(1, .7, np.hypot((c.u - .185) * 512 / 6, (c.v - .5) * 123 / 6)), C['grey']); return c.a
def strap():
    c = Cv('strap', C['black']); c.a = lerp(C['black'], C['purple'], smooth(.0, .55, c.u)[..., None]); c.put(smooth(.12, .0, c.v), C['violet'], .6); c.put(smooth(.86, 1, c.v), C['ink'], .8)
    for x in (.12, .20, .28, .58, .72, .80, .88): c.put(smooth(1, .75, np.hypot((c.u - x) * 512 / 7, (c.v - .5) * 82 / 9)), C['metal']); c.put(smooth(1, .7, np.hypot((c.u - x) * 512 / 3.5, (c.v - .5) * 82 / 5)), C['ink'])
    c.poly([(.40, .2), (.52, .3), (.52, .7), (.40, .8)], C['lav'], .9); return c.a
def spoke():
    c = Cv('spoke', hx(0x17131d)); x, y = c.u * 2 - 1, c.v * 2 - 1; r = np.hypot(x, y); a = np.arctan2(y, x); k = np.floor((a / (2 * np.pi) + .5) * 12) % 3
    col = np.where((k == 0)[..., None], hx(0xd8cdf6), np.where((k == 1)[..., None], hx(0x8a5fe0), hx(0x5b3ba8))); c.put(smooth(.98, .95, r) * smooth(.52, .56, r), 0); c.a = np.where(((r > .53) & (r < .97))[..., None], col, c.a)
    b = np.abs(((a / (2 * np.pi) * 6) % 1) - .5) < .22; c.a = np.where(((r <= .72) & (r > .13) & b)[..., None], hx(0x4b3f63), c.a); c.a = gaussian_filter(c.a, (.7, .7, 0)); c.put(smooth(.16, .12, r), hx(0x9288a8)); return c.a
def cap():
    """u: angle 0 front .. 1 (full turn, .5 = back), v: 0 crown .. 1 base"""
    c = Cv('cap', hx(0x2c2735)); c.a = lerp(c.a, hx(0x3b3446), (smooth(.7, .1, c.v) * .7)[..., None])
    for k in range(7):
        x = k / 6
        c.line([(x, .06), (x, 1)], C['ink'], 5); c.line([(x + .006, .1), (x + .006, 1)], hx(0x5d5370), 1.6, .8); c.line([(x - .006, .1), (x - .006, 1)], hx(0x5d5370), 1.6, .8)
        if k < 6: c.put(smooth(1, .75, np.hypot((c.u - x - 1 / 12) * 768 / 9, (c.v - .33) * 512 / 7)), C['ink']); c.put(np.exp(-((np.hypot((c.u - x - 1 / 12) * 768 / 9, (c.v - .33) * 512 / 7) - 1.1) / .2) ** 2), hx(0x6a607c))
    c.line([(0, .955), (1, .955)], hx(0x5d5370), 2, .8)
    for i, g in enumerate((((0, 0), (0, 1), (1, .8), (.2, .5), (1, .2), (0, 0)), ((0, .7), (.5, .7)), ((0, 0), (0, 1), (.8, 1), (0, .5), (.8, 0)))): c.line([(.775 + .018 * i + x * .012, .80 + y * .05) for x, y in g], C['metal'], 2.5)
    # original star-crescent mark on the front (u near 0/1 -> drawn on both sides)
    return c.a
def brim():
    c = Cv('brim', hx(0x2c2735)); [c.line([(.02, y), (.98, y)], hx(0x544a66), 2, .75) for y in (.2, .36, .52, .68, .84)]; return c.a
def shoe():
    c = Cv('shoe', hx(0xe9e4f4)); return c.a
def sole():
    c = Cv('sole', C['white']); u = c.u * 24; c.a = np.where(((c.v > .55) & ((u % 1) < .16))[..., None], hx(0x9d8fc2), c.a); c.a = np.where((c.v > .88)[..., None], C['purple'], c.a); c.line([(0, .42), (1, .42)], hx(0x9d92b8), 3); return c.a
def tongue():
    c = Cv('tongue', hx(0xe4def2)); c.poly([(0, 0), (1, 0), (1, .20), (0, .20)], C['purple']); c.poly([(.3, .22), (.7, .22), (.7, .36), (.3, .36)], C['ink']); c.line([(.37, .33), (.45, .25), (.52, .33), (.62, .25)], C['metal'], 5); return c.a
def sock():
    c = Cv('sock', hx(0x2a2532)); c.a *= (1 + .22 * np.sin(c.u * 2 * np.pi * 26))[..., None]; [c.line([(0, y), (1, y)], C['ink'], 4) for y in (.30, .36)]; return c.a
def sol():
    c = Cv('sol', C['black']); 
    for i, n in enumerate(SOL): x, y = i % 4, i // 4; c.a[y * c.h // 4:(y + 1) * c.h // 4, x * c.w // 4:(x + 1) * c.w // 4] = C[n]
    return c.a
def pad(): return Cv('pad', C['ink']).a
def sheet():
    a = np.zeros((S, S, 3)) + .15
    for n in CELL: x0, y0 = round(CELL[n][0] * S), round(CELL[n][1] * S); q = globals()[n](); a[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q
    return img(a)
