"""Mesh helpers. Everything is modelled directly in glTF space:
x+ = character's left, y up, z+ = front, metres. The design pose is the A-pose of the
reference sheet; rig.py converts it to the T-pose VRM needs."""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

K = 1.62 / 466.0                       # metres per reference pixel (front panel)
def ref(px, py): return (px - 606) * K, (497 - py) * K

def nrm(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)
def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def table(rows):
    a = np.array(rows, float); a = a[np.argsort(a[:, 0])]
    fs = [PchipInterpolator(a[:, 0], a[:, i], extrapolate=True) for i in range(1, a.shape[1])]
    lo, hi = a[0, 0], a[-1, 0]
    return lambda y: [f(np.clip(y, lo, hi)) for f in fs]
def spline(P, n, closed=False, pow_=1.0):
    P = np.array(P, float)
    d = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-6) ** 0.7)]
    return CubicSpline(d / d[-1], P, bc_type='natural')(np.linspace(0, 1, n) ** pow_)
def spow(v, p): return np.sign(v) * np.abs(v) ** p

class Mesh:
    """V, F, UV, optional N, morphs {name: dV}, weights (n, bones) as dict name->array"""
    def __init__(s, V, F, UV=None, N=None, mat='outfit', name=''):
        s.V = np.asarray(V, float).reshape(-1, 3); s.F = np.asarray(F, int).reshape(-1, 3)
        s.UV = np.zeros((len(s.V), 2)) if UV is None else np.asarray(UV, float).reshape(-1, 2)
        s.N = N; s.mat = mat; s.name = name; s.morphs = {}; s.W = None
    def copy(s):
        m = Mesh(s.V.copy(), s.F.copy(), s.UV.copy(), None if s.N is None else s.N.copy(), s.mat, s.name)
        m.morphs = {k: v.copy() for k, v in s.morphs.items()}; m.W = None if s.W is None else dict(s.W); return m
    def normals(s, weld=1e-5):
        fn = np.cross(s.V[s.F[:, 1]] - s.V[s.F[:, 0]], s.V[s.F[:, 2]] - s.V[s.F[:, 0]])
        _, inv = np.unique(np.round(s.V / weld).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel()
        acc = np.zeros((inv.max() + 1, 3))
        for k in range(3): np.add.at(acc, inv[s.F[:, k]], fn)
        return nrm(acc[inv])
    def flip(s): s.F = s.F[:, ::-1]; return s
    def mirror(s):
        m = s.copy(); m.V[:, 0] *= -1; m.F = m.F[:, ::-1]
        if m.N is not None: m.N[:, 0] *= -1
        for k in m.morphs: m.morphs[k][:, 0] *= -1
        if m.W: m.W = {k.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right'): v for k, v in m.W.items()}
        return m
    def orient(s, c=None):
        """make faces point away from centroid (closed convex-ish parts)"""
        c = s.V.mean(0) if c is None else np.asarray(c)
        fn = np.cross(s.V[s.F[:, 1]] - s.V[s.F[:, 0]], s.V[s.F[:, 2]] - s.V[s.F[:, 0]])
        if ((s.V[s.F].mean(1) - c) * fn).sum() < 0: s.flip()
        return s
    def weight(s, w): s.W = {k: np.broadcast_to(np.asarray(v, float), (len(s.V),)).copy() for k, v in w.items()}; return s

def grid_faces(m, n, wrap=False):
    """m rows, n columns"""
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n if wrap else n - 1), indexing='ij')
    a = i * n + j; b = i * n + (j + 1) % n; c = a + n; d = b + n
    return np.stack([np.stack([a, b, d], -1), np.stack([a, d, c], -1)], 2).reshape(-1, 3)

def grid(P, uv=None, wrap=False, **kw):
    """P (m, n, 3). wrap duplicates the first column so UVs stay continuous"""
    P = np.asarray(P, float)
    if wrap:
        P = np.concatenate([P, P[:, :1]], 1)
        if uv is not None: uv = np.concatenate([uv, uv[:, :1]], 1)
    m, n = P.shape[:2]
    if uv is None:
        v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing='ij'); uv = np.stack([u, v], -1)
    return Mesh(P, grid_faces(m, n), uv, **kw)

def cap_fan(m, row, n, uvc=(0.5, 0.5)):
    """close a loft end: row = index of the first vertex of the ring (n verts)"""
    idx = np.arange(row, row + n); c = len(m.V)
    m.V = np.vstack([m.V, m.V[idx].mean(0)]); m.UV = np.vstack([m.UV, m.UV[idx].mean(0)])
    f = np.stack([idx[:-1], idx[1:], np.full(n - 1, c)], 1)
    m.F = np.vstack([m.F, f]); return m

def merge(ms):
    out = Mesh(np.vstack([m.V for m in ms]), np.zeros((0, 3), int), np.vstack([m.UV for m in ms]), mat=ms[0].mat)
    off = np.cumsum([0] + [len(m.V) for m in ms])
    out.F = np.vstack([m.F + o for m, o in zip(ms, off)])
    out.N = np.vstack([m.N if m.N is not None else m.normals() for m in ms])
    for k in {k for m in ms for k in m.morphs}:
        out.morphs[k] = np.vstack([m.morphs.get(k, np.zeros_like(m.V)) for m in ms])
    names = sorted({k for m in ms if m.W for k in m.W})
    out.W = {k: np.concatenate([m.W.get(k, np.zeros(len(m.V))) if m.W else np.zeros(len(m.V)) for m in ms]) for k in names}
    return out

def frames(C, up=(0, 0, 1)):
    """tangent / side / out frames along a centreline by parallel transport"""
    C = np.asarray(C, float); T = nrm(np.gradient(C, axis=0)); o = np.asarray(up, float)
    O = []
    for t in T:
        o = o - t * (o @ t); o = o / max(np.linalg.norm(o), 1e-9); O.append(o)
    O = np.array(O); return T, np.cross(T, O), O

def tube(C, rx, rz=None, k=24, up=(0, 0, 1), n=2.0, wrap_uv=True, **kw):
    """loft along centreline C. angle 0 = 'up' direction. returns mesh, (rows, cols)"""
    C = np.asarray(C, float); T, S, O = frames(C, up)
    rx = np.broadcast_to(rx, len(C)); rz = rx if rz is None else np.broadcast_to(rz, len(C))
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    s, c = spow(np.sin(a), 2 / n), spow(np.cos(a), 2 / n)
    P = C[:, None] + S[:, None] * (s[None, :, None] * rx[:, None, None]) + O[:, None] * (c[None, :, None] * rz[:, None, None])
    return grid(P, wrap=True, **kw)

def box(c, size, bevel=0.15, **kw):
    """rounded box as superellipsoid-ish 3-ring loft (cheap, soft corners)"""
    sx, sy, sz = np.array(size) / 2; b = min(sx, sy, sz) * bevel * 2
    prof = [(-sy, 1), (-sy + b, 0), (sy - b, 0), (sy, 1)]
    ring = []
    for y, e in prof:
        x, z = sx - b * e, sz - b * e
        cs = [(-x, -z + b), (-x + b, -z), (x - b, -z), (x, -z + b), (x, z - b), (x - b, z), (-x + b, z), (-x, z - b)]
        ring.append([(px, y, pz) for px, pz in cs])
    m = grid(np.array(ring), wrap=True, **kw); n = 9
    cap_fan(m, 0, n); cap_fan(m, 3 * n, n)
    # fix cap winding individually
    m = m; fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
    bad = (m.V[m.F].mean(1) * fn).sum(1) < 0; m.F[bad] = m.F[bad][:, ::-1]
    m.V += np.asarray(c); return m

def rot(axis, a):
    x, y, z = nrm(np.asarray(axis, float)); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])

def solidify(m, t, rim=True):
    """turn an open shell into a thick one; the inner side is a second mesh so it can use other UVs/material"""
    N = m.normals(); inner = m.copy(); inner.V = m.V - N * t; inner.F = m.F[:, ::-1]; inner.N = None
    e = np.sort(np.vstack([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]]), 1)
    d = np.vstack([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]])
    _, idx, cnt = np.unique(e, axis=0, return_index=True, return_counts=True); b = d[idx[cnt == 1]]
    # ignore UV-seam borders: an edge whose welded copy also is a border
    if not rim: return m, inner, None
    n = len(b); V = np.vstack([m.V[b[:, 0]], m.V[b[:, 1]], inner.V[b[:, 0]], inner.V[b[:, 1]]])
    uv = np.vstack([m.UV[b[:, 0]], m.UV[b[:, 1]]] * 2); i = np.arange(n)
    F = np.vstack([np.stack([i + n, i, i + 2 * n], 1), np.stack([i + n, i + 2 * n, i + 3 * n], 1)])
    return m, inner, Mesh(V, F, uv, mat=m.mat)
