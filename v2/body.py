import numpy as np
from core import *
from sdf import *
import rig
from rig import S, E, W, HD

TORSO = table([(.80, 0, -.004, .098, .070, .088), (.86, 0, -.006, .112, .078, .098), (.92, 0, -.006, .113, .078, .096), (.97, 0, -.004, .102, .074, .080), (1.03, 0, 0, .083, .068, .064), (1.085, 0, 0, .0735, .063, .058),
               (1.13, 0, -.002, .0755, .066, .060), (1.18, 0, -.005, .083, .070, .068), (1.23, 0, -.010, .092, .070, .072), (1.265, 0, -.014, .097, .062, .066), (1.29, 0, -.017, .096, .046, .054), (1.306, 0, -.020, .082, .032, .044), (1.330, 0, -.020, .046, .026, .034)])
NECK = table([(1.28, 0, -.014, .034, .034, .036), (1.32, 0, -.014, .0290, .030, .032), (1.36, 0, -.010, .0265, .029, .030), (1.42, 0, -.004, .0265, .028, .034)])
LEG = table([(.13, .087, -.020, .0225, .028, .030), (.20, .087, -.018, .0205, .026, .028), (.285, .087, -.016, .0258, .028, .034), (.337, .0865, -.014, .0300, .030, .044), (.407, .0855, -.012, .0385, .034, .055), (.476, .084, -.006, .0380, .038, .050), (.546, .082, .004, .0318, .040, .040),
             (.615, .080, .004, .0400, .046, .044), (.685, .0785, .002, .0490, .055, .053), (.76, .0765, .000, .0570, .064, .063), (.83, .072, -.002, .0620, .070, .072), (.90, .064, -.004, .0600, .070, .080)])
def torso(P):
    d = column(P, TORSO, 2.25); d = np.maximum(d, slab(P, .872, 1.327))
    ax = np.abs(P[:, 0]); Q = np.stack([ax, P[:, 1], P[:, 2]], 1)
    br = ell(Q, (.043, 1.210, .056), (.047, .052, .054)); d = smin(d, br, .022)
    d = smin(d, np.maximum(column(P, NECK), slab(P, 1.27, 1.418)), .028)
    nav = .004 * np.exp(-((P[:, 0] / .0035) ** 2 + ((P[:, 1] - 1.066) / .007) ** 2)) * (P[:, 2] > 0); mid = .0014 * np.exp(-((P[:, 0] / .006) ** 2)) * smooth(1.07, 1.10, P[:, 1]) * smooth(1.18, 1.15, P[:, 1]) * (P[:, 2] > 0)
    col = .0032 * np.exp(-(((P[:, 1] - (1.298 + .05 * ax)) / .006) ** 2)) * smooth(.012, .028, ax) * smooth(.105, .07, ax) * (P[:, 2] > 0)
    return d + nav + mid - col
AP = np.array([S + [-.014, -.008, 0], S + (E - S) * .20 + [-.004, 0, 0], S + (E - S) * .6, E, E + (W - E) * .3, E + (W - E) * .75, W, W + HD * .03]); AR = [.036, .0345, .0295, .0255, .0270, .0205, .0165, .0170]
_L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(AP, axis=0), axis=1))]; _q = np.linspace(0, _L[-1], 90); AC = np.stack([PchipInterpolator(_L, AP[:, k])(_q) for k in range(3)], 1); ARR = PchipInterpolator(_L, AR)(_q)
def arm(P):
    """smooth tapered tube: dense centreline, no creases between segments"""
    from scipy.spatial import cKDTree
    P = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1); t = cKDTree(AC); d, i = t.query(P); i = np.clip(i, 1, 88); ab = AC[i + 1] - AC[i - 1]; k = np.clip(((P - AC[i - 1]) * ab).sum(1) / (ab ** 2).sum(1), 0 , 1); return np.linalg.norm(P - AC[i - 1] - k[:, None] * ab, axis=1) - (ARR[i - 1] + (ARR[i + 1] - ARR[i - 1]) * k)
def leg(P): return np.maximum(column(np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1), LEG, 2.1), slab(P, .10, .92))
def body(P):
    return smin(smin(torso(P), arm(P), .042), leg(P), .018)
def body_weights(P):
    aw = smooth(-.022, .022, torso(P) - arm(P) + .004) * smooth(.06, .02, arm(P)) * smooth(.93, .96, P[:, 1]); a = rig.arm_weights(P); sp = rig.spine_weights(P); lw = smooth(.99, .90, P[:, 1])
    w = {}; keep = 1 - sum(v for k, v in a.items() if k not in ('UpperChest',)) * aw
    for k, v in a.items():
        if k != 'UpperChest': w[k] = v * aw
    for k, v in sp.items(): w[k] = w.get(k, 0) + v * keep * (1 - lw)
    for k, v in rig.leg_weights(P).items(): w[k] = w.get(k, 0) + v * keep * lw
    return w
def skin_uv(V, N):
    u = .25 + V[:, 0] / .80 * .5; return np.stack([np.where(N[:, 2] >= 0, u, 1 - u), .5 + .5 * np.clip(1 - V[:, 1] / 1.42, .002, .998)], 1)
def planar(m):
    """front/back planar split with duplicated verts at the side line"""
    ms = []
    fz = m.N[m.F][:, :, 2].mean(1) >= 0
    for k in (True, False):
        q = faces(m, fz == k); q.UV = skin_uv(q.V, np.where(k, 1, -1) * np.ones((len(q.V), 3))); ms.append(q)
    return ms

def hand():
    pts = {n: rig.finger(n) for n in rig.FING}; th = rig.thumb(); side = np.array([1.0, .1, 0])
    R = {'Index': .0076, 'Middle': .0079, 'Ring': .0075, 'Little': .0066}
    Ax = nrm(np.cross(HD, [0, 0, 1.0])); Az = nrm(np.cross(Ax, HD))
    def f(P):
        q = np.stack([(P - W) @ Ax, (P - W) @ HD, (P - W) @ Az], 1)
        d = ell(q, (0, .041, .001), (.0115, .040, .0275)); d = smin(d, limb(P, [W - HD * .03, W + HD * .012], [.0170, .0165]), .012)
        for n, p in pts.items(): d = smin(d, limb(P, [p[0] - HD * .02, *p], [R[n] * .95, R[n], R[n] * .92, R[n] * .84, R[n] * .66]), .0045)
        return smin(d, limb(P, [th[0], *th[1:]], [.0125, .0098, .0085, .0066]), .009)
    m = march(f, W - [.055, .165, .055], W + [.045, .02, .075], .0042); own = {}
    # weights by nearest segment
    d = []; nm = []
    for n, p in list(pts.items()) + [('Thumb', th)]:
        for seg, a, b in zip(('Proximal', 'Intermediate', 'Distal') if n != 'Thumb' else ('Metacarpal', 'Proximal', 'Distal'), p[:-1], p[1:]): d.append(limb(m.V, [a, b], [0, 0])); nm.append('Left' + n + seg)
    d.append(limb(m.V, [W + HD * .0, W + HD * .055], [0, 0]) - .016); nm.append('LeftHand'); d = np.array(d); w = np.exp(-(d - d.min(0)) / .0028); w /= w.sum(0); m.W = {}
    for n, x in zip(nm, w): m.W[n] = x
    lo = smooth(.004, -.012, (m.V - W) @ HD)[:]; m.W = {k: v * (1 - lo) for k, v in m.W.items()}; m.W['LeftLowerArm'] = lo
    ms = planar(m)
    # nails
    for n, p in list(pts.items()) + [('Thumb', th)]:
        d_ = nrm(p[-1] - p[-2]); o = Ax if n != 'Thumb' else nrm(np.array([.5, .1, .8])); o = nrm(o - d_ * (o @ d_)); s_ = np.cross(d_, o); c = p[-1] - d_ * .0035; r = (R.get(n, .0085)) * .70
        a = np.linspace(-1, 1, 5); X, Y = np.meshgrid(a, a); sq = np.sqrt(1 - X ** 2 / 2), np.sqrt(1 - Y ** 2 / 2); x, y = X * sq[1], Y * sq[0]
        q = grid(c + s_ * (x * r * .78)[..., None] + d_ * (y * r * 1.05)[..., None] + o * (r * (1.26 - .38 * x ** 2 - .10 * (y + 1)))[..., None], mat='skin'); q.orient(c - o); q.UV[:] = (.60, .03); q.weight({'Left' + n + 'Distal': 1.}); ms.append(q)
    return ms

def build(images):
    m = march(body, (-.02, .15, -.16), (.36, 1.43, .16), .0115); 
    for _ in range(5): m.N = nrm(relax(m.N, m.F, .7))
    m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
    s = (m.V - S) @ nrm(E - S); inarm = (arm(m.V) < torso(m.V) - .004) & ((m.V[:, 1] > .98) | (m.V[:, 0] > .185))
    cut = np.where(inarm, .262 - s, 1.); m = clip(m, cut)
    y = m.V[:, 1]; m = clip(m, np.maximum(y - .985, .87 - y)); y = m.V[:, 1]; m = clip(m, y - .20)
    m.W = body_weights(m.V); ms = planar(m) + hand(); ms += [q.mirror() for q in ms]
    for q in ms: q.mat = 'skin'
    return {'Body': ms}, {}, [], []
