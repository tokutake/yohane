"""Implicit-surface modelling: smooth unions meshed with marching cubes, then cut cleanly by scalar functions."""
import numpy as np
from skimage.measure import marching_cubes
from core import *

def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def ell(P, c, r):
    r = np.asarray(r, float); q = (P - np.asarray(c)) / r; k0 = np.linalg.norm(q, axis=1); k1 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
def column(P, tab, n=2.0):
    """vertical limb: tab(y) -> cx, cz, rx, rzfront, rzback"""
    cx, cz, rx, rf, rb = tab(P[:, 1]); dx, dz = np.abs(P[:, 0] - cx) / rx, P[:, 2] - cz; rz = np.where(dz > 0, rf, rb)
    g = (dx ** n + np.abs(dz / rz) ** n) ** (1 / n); return (g - 1) * np.minimum(rx, rz)
def limb(P, pts, rad):
    """round cone chain through pts with radii"""
    d = np.full(len(P), 9.); pts = np.asarray(pts, float)
    for a, b, ra, rb in zip(pts[:-1], pts[1:], rad[:-1], rad[1:]):
        ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); d = np.minimum(d, np.linalg.norm(P - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t * t * (3 - 2 * t)))
    return d
def slab(P, y0, y1): return np.maximum(y0 - P[:, 1], P[:, 1] - y1)

def march(f, lo, hi, h, mat='skin'):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); h = np.broadcast_to(h, 3)
    lo[0] = np.round(lo[0] / h[0]) * h[0]; n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[i] + np.arange(n[i]) * h[i] for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); v = f(G).reshape(n)
    V, F, _, _ = marching_cubes(v, 0.0, spacing=tuple(h)); V = V + lo
    for _ in range(3):                                      # project onto the true surface + even out triangles
        V = relax(V, F, .5); N = grad(f, V); V = V - N * f(V)[:, None]
    m = Mesh(V, F, mat=mat); m.N = grad(f, V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * m.N[F[:, 0]]).sum() < 0: m.flip()
    return m
def relax(V, F, k):
    n = len(V); e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.vstack([e, e[:, ::-1]]); s = np.zeros((n, 3)); c = np.zeros(n)
    np.add.at(s, e[:, 0], V[e[:, 1]]); np.add.at(c, e[:, 0], 1)
    es = np.sort(e, 1); _, ix, ct = np.unique(es, axis=0, return_inverse=True, return_counts=True); fix = np.zeros(n, bool); fix[e[ct[ix.ravel()] == 2].ravel()] = True   # borders stay
    L = s / np.maximum(c, 1)[:, None] - V; L[fix] = 0; return V + L * k
def grad(f, V, e=6e-4):
    return nrm(np.stack([f(V + np.eye(3)[i] * e) - f(V - np.eye(3)[i] * e) for i in range(3)], 1))

def clip(m, val, eps=1e-7):
    """keep val > 0, splitting triangles exactly along the zero line"""
    val = np.where(np.abs(val) < eps, eps, val); F = m.F; s = val[F] > 0; c = s.sum(1); keep = [F[c == 3]]
    new, cache = [], {}; n0 = len(m.V); pairs = []
    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache: cache[k] = n0 + len(pairs); t = val[k[0]] / (val[k[0]] - val[k[1]]); pairs.append((k[0], k[1], t))
        return cache[k]
    for tri, sg, cc in zip(F[(c > 0) & (c < 3)], s[(c > 0) & (c < 3)], c[(c > 0) & (c < 3)]):
        i = int(np.argmax(sg)) if cc == 1 else int(np.argmin(sg)); a, b, d = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]; p, q = cut(a, b), cut(a, d)
        new += [(a, p, q)] if cc == 1 else [(p, b, d), (p, d, q)]
    out = m.copy(); out.F = np.vstack(keep + ([np.array(new)] if new else []))
    if pairs:
        A = np.array(pairs); a, b, t = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2:3]; L = lambda X: np.vstack([X, X[a] * (1 - t) + X[b] * t])
        out.V, out.UV = L(m.V), L(m.UV); out.N = nrm(L(m.N)) if m.N is not None else None
        if m.W: out.W = {k: np.concatenate([w, w[a] * (1 - t[:, 0]) + w[b] * t[:, 0]]) for k, w in m.W.items()}
    return prune(out)
def prune(m):
    u = np.unique(m.F); re = np.full(len(m.V), -1); re[u] = np.arange(len(u)); m.F = re[m.F]; m.V = m.V[u]; m.UV = m.UV[u]
    if m.N is not None: m.N = m.N[u]
    if m.W: m.W = {k: w[u] for k, w in m.W.items()}
    return m
def faces(m, mask): m = m.copy(); m.F = m.F[mask]; return prune(m)
def border(m):
    """directed boundary edges (geometry-welded)"""
    _, inv = np.unique(np.round(m.V / 1e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel()
    d = np.vstack([m.F[:, [0, 1]], m.F[:, [1, 2]], m.F[:, [2, 0]]]); e = np.sort(inv[d], 1); _, ix, ct = np.unique(e, axis=0, return_inverse=True, return_counts=True); return d[ct[ix.ravel()] == 1]
def shell(m, t, skip_x0=True, inner=True, taper=None):
    """returns [outer, rim, inner]; rim normals point outwards so edges look like thick cloth"""
    N = m.N; tt = t if taper is None else t * taper[:, None]; inn = m.copy(); inn.V = m.V - N * tt; inn.F = m.F[:, ::-1]; inn.N = -N; b = border(m)
    if skip_x0: b = b[~((np.abs(m.V[b[:, 0], 0]) < 1e-5) & (np.abs(m.V[b[:, 1], 0]) < 1e-5))]
    i0, i1 = b[:, 0], b[:, 1]; n = len(b); V = np.vstack([m.V[i0], m.V[i1], inn.V[i0], inn.V[i1]]); i = np.arange(n)
    F = np.vstack([np.stack([i + n, i, i + 2 * n], 1), np.stack([i + n, i + 2 * n, i + 3 * n], 1)]); r = Mesh(V, F, np.vstack([m.UV[i0], m.UV[i1]] * 2), mat=m.mat); r.N = r.normals()
    if m.W: r.W = {k: np.concatenate([w[i0], w[i1]] * 2) for k, w in m.W.items()}
    return [m, r] + ([inn] if inner else [])
def cylwrap(m, u, period=1.0):
    """give every face continuous u by duplicating vertices across the seam"""
    uf = u[m.F]; ref_ = uf[:, :1]; uf = uf - np.round((uf - ref_) / period) * period
    key = np.round((uf - u[m.F]) / period).astype(int).ravel(); vi = m.F.ravel(); K_ = np.stack([vi, key], 1); uq, inv = np.unique(K_, axis=0, return_inverse=True)
    out = m.copy(); out.V = m.V[uq[:, 0]]; out.UV = m.UV[uq[:, 0]]; out.N = m.N[uq[:, 0]]; out.F = inv.reshape(-1, 3)
    if m.W: out.W = {k: w[uq[:, 0]] for k, w in m.W.items()}
    return out, u[uq[:, 0]] + uq[:, 1] * period
