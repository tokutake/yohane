"""Head with real eye/mouth openings, recessed eyes, and expression morphs."""
import numpy as np
from scipy.spatial import cKDTree
from core import *
import bpy                                               # provides mathutils
from mathutils.geometry import delaunay_2d_cdt

EY, EX = 1.4595, 0.0425                                   # eye centre
MY = 1.4130                                               # mouth line
NEXP = 2.25
# y: half width, front z, back z, z of the widest point
SEC = table([(1.3790, .0045, .0745, .0600, .0670), (1.3802, .0105, .0785, .0500, .0630), (1.3835, .0165, .0815, .0340, .0560), (1.3900, .0250, .0828, .0140, .0440),
             (1.4000, .0360, .0828, -.0100, .0290), (1.4120, .0535, .0832, -.0360, .0140), (1.4250, .0637, .0838, -.0580, .0060), (1.4400, .0708, .0838, -.0740, .0010),
             (1.4600, .0752, .0828, -.0840, -.0020), (1.4850, .0772, .0842, -.0890, -.0040), (1.5150, .0765, .0820, -.0890, -.0050), (1.5450, .0700, .0720, -.0810, -.0050),
             (1.5700, .0560, .0530, -.0640, -.0050), (1.5860, .0360, .0310, -.0420, -.0055), (1.5940, .0170, .0110, -.0210, -.0050), (1.5960, .0040, .0000, -.0090, -.0050)])

def bump(x, y):
    """extra forward displacement: nose, lips, eye sockets, cheeks"""
    nose = .0125 * np.exp(-((x / .0052) ** 2) - np.where(y > 1.4390, ((y - 1.4390) / .0135) ** 2, ((y - 1.4390) / .0042) ** 2))
    lips = .0016 * np.exp(-((x / .012) ** 2) - ((y - MY + .001) / .0065) ** 2) - .0014 * np.exp(-((x / .012) ** 2) - ((y - MY + .0125) / .005) ** 2)
    sock = -.0030 * np.exp(-(((np.abs(x) - .038) / .020) ** 2) - ((y - EY) / .013) ** 2)
    cheek = .0016 * np.exp(-(((np.abs(x) - .036) / .016) ** 2) - ((y - 1.433) / .014) ** 2)
    return nose + lips + sock + cheek

def surf_t(th, y):
    w, f, b, c = SEC(y); s, co = np.sin(th), np.cos(th)
    x = w * spow(s, 2 / NEXP); d = np.where(co > 0, f - c, c - b)
    z = c + d * spow(co, 2 / NEXP)
    return np.stack([x, y * np.ones_like(x), z + bump(x, y) * (co > 0)], -1)
def surf(x, y, off=0.0):
    """front surface point at (x, y), pushed off along an approximate normal"""
    x, y = np.asarray(x, float), np.asarray(y, float); w, f, b, c = SEC(y)
    z = lambda x, y: (lambda w, f, b, c: c + (f - c) * np.maximum(1 - np.abs(x / w) ** NEXP, 0) ** (1 / NEXP) + bump(x, y))(*SEC(y))
    e = 4e-4; q = z(x, y)
    n = nrm(np.stack([-(z(x + e, y) - z(x - e, y)) / (2 * e), -(z(x, y + e) - z(x, y - e)) / (2 * e), np.ones_like(q)], -1))
    return np.stack([x, y, q], -1) + n * np.asarray(off)[..., None]
def theta(x, y):
    w = SEC(y)[0]; return np.arcsin(np.clip(spow(np.clip(x / w, -1, 1), NEXP / 2), -1, 1))

# ------------------------------------------------------------------ lids
_U = PchipInterpolator([-1, -.86, -.62, -.30, .08, .44, .74, .92, 1], np.array([-4.6, .2, 3.9, 6.8, 8.1, 7.7, 5.8, 3.0, 0.4]) * 1e-3)
_L = PchipInterpolator([-1, -.80, -.45, .0, .42, .76, .92, 1], np.array([-4.6, -6.8, -8.4, -8.9, -8.3, -5.7, -2.7, 0.4]) * 1e-3)
HW = .0222
ZERO = dict(oL=1., oR=1., happy=0., angry=0., sad=0., wide=0., relax=0., lx=0., ly=0., mw=.0112, mu=0., md=0., mc=0., ms=0., brow=0., browa=0.)
def lid(P, s, t, up):
    """t -1 (inner) .. 1 (outer); returns y offset from the eye centre"""
    o = P['oL' if s > 0 else 'oR']; U, L = _U(t), _L(t)
    U = U + .0028 * P['wide'] * (1 - t ** 2); L = L - .0010 * P['wide'] * (1 - t ** 2)
    U = U - P['angry'] * .0042 * np.clip(.55 - t, 0, 2) * (1 - t ** 4) - P['sad'] * .0032 * np.clip(t + .5, 0, 2) * (1 - t ** 4) - P['relax'] * .0045 * (1 - t ** 2)
    U = np.maximum(U, L)
    C = L * .86 + U * .14 - .0004; y = (U if up else L) * o + C * (1 - o)
    H = -.0045 + .0088 * (1 - np.abs(t) ** 2.2)
    return y * (1 - P['happy']) + H * P['happy']
def lidxy(P, s, t, up): return s * (EX + HW * t), EY + lid(P, s, t, up)

# ------------------------------------------------------------------ mouth
def mouth(P, t, up):
    x = P['mw'] * t; k = np.maximum(1 - t ** 2, 0)
    base = MY + P['ms'] + .0011 * k - .0004 + P['mc'] * np.abs(t) ** 2.4
    return x, base + (P['mu'] * k ** .7 if up else -P['md'] * k ** .55)

NT = 25
def tparam(n): return -np.cos(np.linspace(0, np.pi, n)) * .55 + np.linspace(-1, 1, n) * .45

def head_points():
    """2-D domain points (x-like via theta, y) with bookkeeping for morphs"""
    pts, info, edges, holes = [], [], [], []
    P = ZERO
    for s in (1, -1):
        for r, (sc, w) in enumerate([(1, 1), (1.13, .86), (1.32, .58), (1.60, .22)]):
            t = tparam(NT); ring = [(ti, True) for ti in t] + [(ti, False) for ti in t[::-1][1:-1]]
            i0 = len(pts)
            for ti, up in ring:
                x, y = lidxy(P, s, ti, up); cx, cy = s * EX, EY
                e = .0016 * r
                q = np.array([x - cx, y - cy]); q = q * [1 + (sc - 1) * .55, sc] + nrm(q + 1e-9) * e
                pts.append((cx + q[0], cy + q[1])); info.append(('eye', s, ti, up, w))
            n = len(ring); edges += [(i0 + k, i0 + (k + 1) % n) for k in range(n)]
            if r == 0: holes.append(np.array(pts[i0:i0 + n]))
    t = tparam(21)
    for r, (d, w) in enumerate([(1.5e-4, 1), (.0022, .97), (.0050, .90)]):
        ring = [(ti, True) for ti in t] + [(ti, False) for ti in t[::-1][(1 if r else 0):(-1 if r else None)]]; i0 = len(pts)
        for ti, up in ring:
            x, y = mouth(P, ti, up); x = x * (1 + d / P['mw'] * .8); pts.append((x, y + (d if up else -d) * (max(1 - ti ** 2, 0) ** .5 if r else 1))); info.append(('mouth', 0, ti, up, w))
        n = len(ring); edges += [(i0 + k, i0 + (k + 1) % n) for k in range(n)]
        if r == 0: holes.append(np.array(pts[i0:i0 + n]))
    return np.array(pts), info, edges, holes

def inpoly(p, poly):
    x, y = p[:, 0], p[:, 1]; r = np.zeros(len(p), bool); a = poly; b = np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = ((y0 > y) != (y1 > y)); r ^= c & (x < (x1 - x0) * (y - y0) / ((y1 - y0) if y1 != y0 else 1e-12) + x0)
    return r

class Head:
    def __init__(h):
        sp, h.info, edges, holes = head_points(); h.ns = len(sp)
        ys = np.concatenate([1.379 + (1.392 - 1.379) * np.linspace(0, 1, 7) ** 1.7, np.linspace(1.392, 1.500, 25)[1:], np.linspace(1.5, 1.575, 11)[1:], 1.575 + (1.596 - 1.575) * (1 - (1 - np.linspace(0, 1, 7)[1:]) ** 1.7)])
        fr = np.radians(np.concatenate([np.linspace(-84, 84, 37)])); bk = np.radians(np.linspace(84, 276, 17)[1:-1])
        th = np.concatenate([fr, bk]); th = np.where(th > np.pi, th - 2 * np.pi, th); th = np.sort(th)
        T, Y = np.meshgrid(th, ys, indexing='ij'); g = np.stack([T.ravel(), Y.ravel()], 1)
        # seam copies at +-pi
        seam = np.concatenate([[(-np.pi, y), (np.pi, y)] for y in ys]); g = np.vstack([g[np.abs(np.abs(g[:, 0]) - np.pi) > .02], seam])
        gx = surf_t(g[:, 0], g[:, 1])[:, :2]; front = np.abs(g[:, 0]) < np.pi / 2
        d, _ = cKDTree(sp).query(gx); inside = np.zeros(len(g), bool)
        for s in (1, -1):
            e = (gx - [s * EX, EY]) / [HW * 1.52, .0218]; inside |= (e ** 2).sum(1) < 1
        inside |= (((gx - [0, MY - .0005]) / [.0135, .0052]) ** 2).sum(1) < 1
        g = g[~(front & (inside | (d < .0016)))]
        dom = np.vstack([np.stack([theta(sp[:, 0], sp[:, 1]), sp[:, 1]], 1), g]); sc = np.array([.075, 1.0])
        q = dom * sc; r = delaunay_2d_cdt([tuple(p) for p in q], edges, [], 0, 1e-7); V2 = np.array([tuple(v) for v in r[0]]); F = np.array(r[2])
        assert len(V2) == len(q), (len(V2), len(q))
        c = V2[F].mean(1); bad = np.zeros(len(F), bool)
        for hl in holes: bad |= inpoly(c, np.stack([theta(hl[:, 0], hl[:, 1]), hl[:, 1]], 1) * sc)
        F = F[~bad]; h.dom = V2 / sc; h.F = F; h.P0 = h.pos(ZERO)
        m = Mesh(h.P0, F); fn = np.cross(h.P0[F[:, 1]] - h.P0[F[:, 0]], h.P0[F[:, 2]] - h.P0[F[:, 0]])
        if ((h.P0[F].mean(1) - [0, 1.47, 0]) * fn).sum() < 0: h.F = F[:, ::-1]
    def pos(h, P):
        V = surf_t(h.dom[:, 0], h.dom[:, 1]); xy = V[:h.ns, :2].copy()
        for i, (k, s, t, up, w) in enumerate(h.info):
            a = lidxy(P, s, t, up) if k == 'eye' else mouth(P, t, up); b = lidxy(ZERO, s, t, up) if k == 'eye' else mouth(ZERO, t, up)
            xy[i] += (np.array(a) - np.array(b)) * w
        V[:h.ns] = surf(xy[:, 0], xy[:, 1])
        if P['md'] > 0:                                     # carry the skin below the lip along so nothing folds
            g = np.arange(len(V)) >= h.ns; x, y = V[:, 0], V[:, 1]; w = P['mw'] * 1.9; k = smooth(MY + .001, MY - .004, y) * smooth(MY - .031, MY - .006, y) * np.maximum(1 - (x / w) ** 2, 0) ** .8 * (V[:, 2] > 0) * g
            y2 = y - P['md'] * .86 * k; q = surf_t(h.dom[g, 0], y2[g]); V[g] = np.where((k[g] > 0)[:, None], q, V[g])
        # jaw drop
        x, y = V[:, 0], V[:, 1]; j = P['md'] * .42
        if j > 0:
            k = smooth(MY + .004, MY - .012, y) * np.exp(-(x / .045) ** 2) * (V[:, 2] > 0); V[:, 1] -= j * k; V[:, 2] -= j * .35 * k
        return V

def strip(P, path, below, above, uvrect, rows=3, off=.0006, mat='face_decal'):
    """ribbon along a 2-D face path [(x,y)...]; v runs across it. below/above in metres"""
    path = np.asarray(path, float); d = nrm(np.gradient(path, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1); n *= np.sign(n[:, 1:2] + 1e-9)
    hs = np.linspace(0, 1, rows); u0, v0, u1, v1 = uvrect
    Q = np.array([path + n * (-below + (below + above) * h) for h in hs]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; L /= L[-1]
    uv = np.stack(np.broadcast_arrays(u0 + (u1 - u0) * L[None], (v1 + (v0 - v1) * hs)[:, None]), -1)
    m = grid(surf(Q[..., 0], Q[..., 1], np.full(Q.shape[:2], off)), uv, mat=mat)
    fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
    if fn[:, 2].sum() < 0: m.flip()
    return m

# texture cells (u0, v0, u1, v1), v down
CELL = dict(iris=(0, 0, .25, .5), sclera=(.25, 0, .5, .5), mouth=(.5, 0, .75, .5), hi=(.75, 0, 1, .5), lash=(0, .5, 1, .75), low=(0, .75, .5, .875), crease=(.5, .75, 1, .875), brow=(0, .875, .5, 1), mline=(.5, .875, .75, 1), shade=(.75, .875, 1, 1))
def cell(n, m=.004): u0, v0, u1, v1 = CELL[n]; return (u0 + m, v0 + m, u1 - m, v1 - m)
def patch(cx, cy, rx, ry, off, c, n=9, mat='face_decal', flat=.25):
    a = np.linspace(-1, 1, n); X, Y = np.meshgrid(a, a); u0, v0, u1, v1 = cell(c)
    uv = np.stack([u0 + (u1 - u0) * (X + 1) / 2, v1 - (v1 - v0) * (Y + 1) / 2], -1)
    x, y = cx + X * rx, cy + Y * ry
    p = surf(x, y) ; p0 = surf(np.full_like(x, cx), np.full_like(x, cy))
    p = p * [1, 1, 1 - flat] + p0 * [0, 0, flat]; p[..., 2] += off          # flatter than the face
    m = grid(p, uv, mat=mat); return m if np.cross(m.V[m.F[0, 1]] - m.V[m.F[0, 0]], m.V[m.F[0, 2]] - m.V[m.F[0, 0]])[2] > 0 else m.flip()

IR, IRY, ICY = .0123, .0131, .0009
def decals(P):
    out = []; t = np.linspace(-1, 1, 25)
    for s in (1, -1):
        c = 1 - np.clip((P['oL' if s > 0 else 'oR']) * (1 - P['happy']), 0, 1)
        out.append(patch(s * EX, EY - .001, HW * 1.26, .0150, -.0034 - .007 * c, 'sclera', mat='face_in', flat=0.))
        ix, iy = s * (EX - .0009) + P['lx'] * .0056, EY + ICY + P['ly'] * .0042; k = 1 - .10 * P['wide']
        out.append(patch(ix, iy, IR * k, IRY * k, -.0024 - .007 * c, 'iris', flat=0.))
        T = np.linspace(-1, 1, 25); x, y = lidxy(P, s, T, True); sh = strip(P, np.stack([x, y], 1), .0062, .0008, cell('shade'), 2, -.0017 - .007 * c); out.append(sh)
        out.append(patch(ix, iy, IR * k, IRY * k, -.0010 - .007 * c, 'hi', flat=0.))
        x, y = lidxy(P, s, T, False); out.append(strip(P, np.stack([x, y], 1), .0042, .0010, cell('low'), 3, .0005) if True else None)
        x, y = lidxy(P, s, T, True); cr = np.stack([x, y + .0052 - .0030 * c + .0006 * T], 1); out.append(strip(P, cr[2:-1], .0010, .0010, cell('crease'), 2, .0005))
        # upper lash incl. wing
        x, y = lidxy(P, s, T, True); path = np.stack([x, y], 1); e = path[-1]; dy = (.0022 * (1 - c) - .0012 * c)
        wing = [e + np.array([s * .0082 * k, dy * k ** 1.3]) for k in (.2, .4, .6, .8, 1)]; path = np.vstack([path, wing])
        q = .72 * c; out.append(strip(P, path, .0014 + .0004 * c, .0098 * (1 - q * .55), cell('lash'), 5, .0011))
        # brow
        bx = np.linspace(.0165, .0535, 13); f = (bx - .0165) / .037
        by = 1.4885 + .0032 * np.sin(np.pi * f ** .8) - .0022 * f + P['brow'] + P['browa'] * (f - .45) * .012
        out.append(strip(P, np.stack([s * bx, by], 1), .0014, .0014, cell('brow'), 2, .0004))
    out.append(patch(0, MY - .0035 - P['md'] * .35, .0175, .0165 + P['md'] * .35, -.0070, 'mouth', mat='face_in'))
    T = tparam(21)
    for up in (False, True):
        x, y = mouth(P, T, up); out.append(strip(P, np.stack([x, y], 1), .0010, .0010, cell('mline'), 2, .0003))
    return out

EXPR = {
    'blink': dict(oL=0., oR=0.), 'blinkLeft': dict(oL=0.), 'blinkRight': dict(oR=0.),
    'happy': dict(happy=1., mw=.0135, mc=.0032, md=.0072, mu=.0002, brow=.0022), 'angry': dict(angry=1., mw=.0082, mc=-.0016, brow=-.0030, browa=1.),
    'sad': dict(sad=1., mc=-.0016, brow=.0012, browa=-.9, mw=.0080), 'relaxed': dict(relax=1., mc=.0022, mw=.0100, brow=.0010),
    'surprised': dict(wide=1., mw=.0066, mu=.0026, md=.0085, brow=.0042),
    'aa': dict(mw=.0098, mu=.0022, md=.0125), 'ih': dict(mw=.0118, mu=.0012, md=.0045), 'ou': dict(mw=.0052, mu=.0024, md=.0050), 'ee': dict(mw=.0122, mu=.0016, md=.0066), 'oh': dict(mw=.0074, mu=.0030, md=.0102),
    'lookUp': dict(ly=1.), 'lookDown': dict(ly=-1.), 'lookLeft': dict(lx=1.), 'lookRight': dict(lx=-1.)}
PRESET = {k: {k: 1.0} for k in EXPR}; PRESET['neutral'] = {}

SK_FACE = (0, 0, .5, .5)                                  # face cell of the skin texture: x +-.1, y 1.37..1.61
def face_uv(V):
    x = np.where(V[:, 2] > .004, V[:, 0], np.where(V[:, 0] >= 0, .0775, -.0775)); return np.stack([.25 + x / .2 * .5 * .98, .5 - (V[:, 1] - 1.365) / .24 * .5 * .98], 1)

def ear(s=1):
    """simple stylised ear: rim torus-like shell with an inner bowl"""
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False); rows = []
    ox, oy = np.sin(a), np.cos(a); shape = 1 + .10 * np.cos(a - .5); w = .0125 * shape; h = np.where(oy > 0, .0165, .0195) * shape
    w = w * np.where(oy < 0, 1 - .42 * oy ** 2, 1)
    for k, d in [(1.0, -.006), (1.08, .000), (1.0, .0045), (.82, .0040), (.62, -.0005), (.30, -.0015), (.02, -.0005)]:
        rows.append(np.stack([np.full(20, d), oy * h * k, ox * w * k], 1))
    m = grid(np.array(rows), wrap=True, mat='skin'); R = rot((0, 1, 0), -.42) @ rot((1, 0, 0), -.12); m.V = m.V @ R.T + [.0800, 1.4560, -.004]; m.orient([.06, 1.456, 0])
    fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
    if fn[-60:, 0].sum() < 0: m.flip()
    m.UV = np.full((len(m.V), 2), .02) + [0.0, 0.0]; m.UV[:, 0] = .52; m.UV[:, 1] = np.where(np.arange(len(m.V)) // 21 >= 4, .06, .02)
    return m if s > 0 else m.mirror()

def build():
    h = Head(); V = h.P0; sk = Mesh(V, h.F, face_uv(V), mat='skin'); N = sk.normals()
    px = nrm((V - [0, 1.462, -.02]) / np.array([.082, .125, .095]) ** 1.0); k = (smooth(-.03, .03, V[:, 2]) * .72)[:, None]
    sk.N = nrm(N * (1 - k) + px * k)
    dec = decals(ZERO)
    for d in dec: d.N = nrm(np.broadcast_to([0, .15, 1.0], d.V.shape).copy())
    for name, q in EXPR.items():
        P = {**ZERO, **q}; dv = h.pos(P) - V; dv[np.abs(dv) < 1e-6] = 0; sk.morphs[name] = dv
        for a, b in zip(dec, decals(P)): a.morphs[name] = b.V - a.V
    ms = [sk] + dec + [ear(1), ear(-1)]
    for m in ms: m.weight({'Head': 1.0})
    return ms
