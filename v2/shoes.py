"""Chunky high-top sneakers + ribbed socks (one side, mirrored)."""
import numpy as np
from core import *
from sdf import *
import rig, body
from atlas import uv, sol
from clothes import solid, paint
CX = .0875
# sole outline: z -> half width (outer/inner nearly symmetric)
Z0, Z1 = -.092, .158
OUT = table([(-.092, .004), (-.086, .022), (-.070, .0325), (-.03, .0350), (.02, .0365), (.07, .0435), (.105, .0455), (.130, .0400), (.147, .0260), (.155, .012), (.158, .003)])
def outline(n=48, g=0.):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); z = (Z0 + Z1) / 2 + (Z1 - Z0) / 2 * np.cos(t); w = OUT(z)[0]; x = np.sign(np.sin(t)) * w; p = np.stack([x, z], 1)
    c = np.array([0, .035]); d = nrm(p - c); return p + d * g
UP = table([(-.090, .080, .018), (-.078, .098, .026), (-.05, .104, .030), (-.02, .100, .0315), (.015, .096, .0325), (.05, .078, .0360), (.09, .064, .0405), (.12, .056, .0385), (.14, .048, .029), (.152, .038, .015)])
def upper_f(P):
    x, y, z = P[:, 0] - CX, P[:, 1], P[:, 2]; h, w = UP(z); toe = ell(P, (CX, .034, .096), (.0425, .034, .058)); mid = ell(P, (CX, .040, .02), (.0345, .044, .085)); heel = ell(P, (CX, .046, -.045), (.0335, .046, .042))
    sh = limb(P, [(CX, .070, -.030), (CX, .150, -.030)], [.0345, .0385]); inst = limb(P, [(CX, .060, .070), (CX, .098, .012)], [.026, .028])
    d = smin(smin(toe, mid, .02), heel, .02); d = smin(d, inst, .022); d = smin(d, sh, .022); return np.maximum(d, slab(P, .018, .165))
def loop(c, prof):
    """rounded-rect ring from 4 corner pts"""
def bar(a, b, r, up=(0, 1, 0), k=6, name='metal'):
    m = tube([a, (np.array(a) + b) / 2, b], r, k=k, up=up if abs(np.dot(nrm(np.array(b, float) - a), up)) < .9 else (0, 0, 1)); return solid(m.orient(), name)
def frame(c, ex, ey, w, h, r=.0014, name='metal', pin=True):
    """rectangular buckle ring centred at c spanned by unit vectors ex, ey"""
    c, ex, ey = map(lambda q: np.asarray(q, float), (c, ex, ey)); n = np.cross(ex, ey); t = np.linspace(0, 2 * np.pi, 17)[:-1]; q = np.stack([spow(np.cos(t), .45) * w / 2, spow(np.sin(t), .45) * h / 2], 1); C_ = c + q[:, :1] * ex + q[:, 1:] * ey
    k = 6; a = np.linspace(0, 2 * np.pi, k, endpoint=False); rad = nrm(C_ - c); P = np.array([[C_[i] + rad[i] * r * np.cos(x) + n * r * np.sin(x) for x in a] for i in list(range(16)) + [0]]); m = grid(P, wrap=True)
    f = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]); cc = np.repeat(np.vstack([C_, C_[:1]]), k + 1, 0)
    if ((m.V[m.F[:, 0]] - cc[m.F[:, 0]]) * f).sum() < 0: m.flip()
    out = [solid(m, name)]
    if pin: out.append(bar(c - ex * w / 2 + n * r, c + ex * w / 2 + n * r, r * .7, up=n, name=name))
    return out

def one():
    ms = []; F = {'LeftFoot': 1.}
    # sole: stacked rings
    rings = []; uvv = []
    for y, g, v in [(.0, -.004, 1.), (.004, .0005, .95), (.012, .002, .72), (.0165, .0005, .62), (.018, .0028, .58), (.027, .0032, .2), (.031, .0005, .1), (.033, -.006, 0.)]:
        o = outline(48, g); toe = smooth(.09, .158, o[:, 1]) * .010; rings.append(np.stack([o[:, 0] + CX, np.full(48, y) + toe * (1 if y < .02 else .9) + smooth(-.03, -.09, o[:, 1]) * .004 * (y > .01), o[:, 1]], 1)); uvv.append(v)
    m = grid(np.array(rings), wrap=True); n = 49; vv = np.repeat(uvv, n); paint(m, 'sole', m.UV[:, 0], vv); e = len(m.V); cap_fan(m, 0, n); cap_fan(m, 7 * n, n); m.orient([CX, .017, .035]); fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]); bad = (m.F.max(1) == e) & (fn[:, 1] > 0); m.F[bad] = m.F[bad][:, ::-1]; bad = (m.F.max(1) == e + 1) & (fn[:, 1] < 0); m.F[bad] = m.F[bad][:, ::-1]; ms.append(m)
    # upper, cut into colour panels with exact borders and raised overlays
    u = march(upper_f, (CX - .055, .012, -.105), (CX + .055, .175, .165), .0062, 'outfit')
    top = lambda V: np.maximum(.080, 0) * (V[:, 2] > .045) + (V[:, 2] <= .045) * (.139 + .012 * smooth(-.03, -.075, V[:, 2]) + .10 * np.maximum(V[:, 2] - .0, 0) * 0 - .9 * np.maximum(V[:, 2] + .004, 0) * .8)
    throat = lambda V: np.maximum(np.abs(V[:, 0] - CX) - (.0125 + .06 * np.maximum(.09 - V[:, 1], 0) * 0), .060 - V[:, 1])       # open front for the tongue
    b = clip(u, top(u.V) - u.V[:, 1]); b = clip(b, np.where(b.V[:, 2] > -.02, np.maximum(np.abs(b.V[:, 0] - CX) - .0135, np.maximum(.0615 - b.V[:, 1], .0 - b.V[:, 2])), 1.)); solid(b, 'white'); sh = shell(b, .0035, False); solid(sh[1], 'ink'); solid(sh[2], 'dark'); ms += sh
    def ov(fn, col, t=.0022):
        q = clip(b, fn(b.V)); q.V = q.V + q.N * t; sh = shell(q, t, False, inner=False); [solid(x, col) for x in sh]; sh[1] = solid(sh[1], col); return sh
    x_ = lambda V: np.abs(V[:, 0] - CX)
    ms += ov(lambda V: np.minimum(V[:, 2] - (.098 + .25 * x_(V)), .052 - V[:, 1]), 'black')                      # toe guard
    ms += ov(lambda V: np.minimum(-.050 - V[:, 2] + .3 * np.maximum(V[:, 1] - .06, 0) , .108 - V[:, 1]), 'black')                                   # heel counter
    ms += ov(lambda V: np.minimum(V[:, 1] - (.118 - .5 * np.maximum(V[:, 2] + .01, 0)), .030 - V[:, 2]), 'black', .0045)                                    # padded collar
    ms += ov(lambda V: np.minimum(np.minimum(.0265 - x_(V), V[:, 1] - (.058)), np.minimum(.112 - V[:, 1], V[:, 2] + .012)), 'black', .0026)       # eyestay
    ms += ov(lambda V: np.minimum(.0065 - np.abs((V[:, 1] - .034) - (.030 - V[:, 2]) * .62), np.minimum(.050 - V[:, 2], V[:, 2] + .040)), 'black', .0024)
    ms += ov(lambda V: np.minimum(.0050 - np.abs((V[:, 1] - .036) + (V[:, 2] - .075) * .75), np.minimum(.082 - V[:, 2], V[:, 2] - .040)), 'purple', .0022)
    # tongue
    C_ = spline([(CX, .060, .068), (CX, .085, .036), (CX, .118, .021), (CX, .150, .020), (CX, .166, .027)], 9); wd = np.array([.012, .0135, .015, .0165, .0185, .020, .021, .0205, .017]); T, Sx, O = frames(C_, (0, .5, 1)); j = np.linspace(-1, 1, 7)
    P = np.array([[C_[i] + Sx[i] * x * wd[i] + O[i] * (.004 - .006 * x * x) for x in j] for i in range(9)]); t = grid(P)
    if t.normals()[:, 2].sum() < 0: t.flip()
    paint(t, 'tongue', t.UV[:, 0], 1 - t.UV[:, 1]); t.N = t.normals(); sh = shell(t, .006, False); solid(sh[1], 'purple'); solid(sh[2], 'purple'); ms += sh
    # laces: criss-cross following the tongue, plus a bow
    def on(p, off):
        p = np.array(p, float).reshape(-1, 3)
        for _ in range(6): p = p - grad(upper_f, p) * (upper_f(p) - off)[:, None]
        return p
    lv = [(.066, .074), (.076, .062), (.086, .050), (.096, .040), (.106, .032)]
    for i, (y, z) in enumerate(lv):
        for s in (1, -1):
            y2, z2 = lv[min(i + 1, 4)]; k = np.linspace(-1, 1, 7); p = np.stack([CX + s * k * .021, y + (y2 - y) * (k + 1) / 2, z + (z2 - z) * (k + 1) / 2 + .01], 1); q = on(p, .0055); m = tube(q, .0026, .0014, k=6, up=(0, .6, 1)); ms.append(solid(m, 'ink')); 
    for s in (1, -1):
        q = spline([(CX, .112, .036), (CX + s * .016, .121, .046), (CX + s * .027, .110, .046), (CX + s * .012, .108, .043), (CX, .112, .036)], 12); ms.append(solid(tube(q, .0026, .0016, k=6, up=(0, .3, 1)), 'ink')); q = spline([(CX, .111, .037), (CX + s * .010, .095, .050), (CX + s * .016, .078, .058)], 8); ms.append(solid(tube(q, .0022, .0014, k=6, up=(0, .3, 1)), 'ink'))
    q = on([(CX, .150, -.075)], .004); ms.append(solid(tube(spline([(CX, .118, -.072), (CX, .132, -.086), (CX, .152, -.078)], 7), .006, .0014, k=6, up=(0, 0, -1)), 'violet'))
    for m in ms: m.weight(F) if m.W is None else None
    for m in ms:
        t = smooth(.045, .085, m.V[:, 2]) * .9; an = smooth(.105, .160, m.V[:, 1]) * .55; m.W = {'LeftFoot': (1 - t) * (1 - an), 'LeftToes': t * (1 - an), 'LeftLowerLeg': an}
    # sock
    f = lambda P: np.maximum(column(P, body.LEG, 2.1), slab(P, .10, .30)) - .0035 - .0016 * np.sin(P[:, 1] * 190) * smooth(.225, .20, P[:, 1]); ys = np.r_[np.linspace(.105, .255, 16), .262, .266]; a = np.linspace(0, 2 * np.pi, 28, endpoint=False); rows = []
    for y in ys:
        cx, cz, rx, rf, rb = [float(q[0]) for q in body.LEG(np.array([min(y, .266)]))]; g = .0045 + .0018 * np.sin(y * 170) * float(smooth(.235, .20, y)) + (.0016 if .235 < y < .264 else 0) - (.003 if y > .265 else 0); co = np.cos(a); rows.append(np.stack([cx + np.sin(a) * (rx + g), np.full(28, y), cz + co * (np.where(co > 0, rf, rb) + g)], 1))
    k = grid(np.array(rows), wrap=True); paint(k, 'sock', k.UV[:, 0], 1 - k.UV[:, 1]); k.orient([CX, .19, -.018]); k.W = rig.leg_weights(k.V); ms.append(k)
    return ms
def build(images):
    a = one(); return {'Outfit': a + [m.mirror() for m in a]}, {}, [], []
