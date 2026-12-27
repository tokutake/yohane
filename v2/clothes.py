import numpy as np
from core import *
from sdf import *
import rig, body
from rig import S, E, W, HD
from atlas import uv, sol

def paint(m, c, u, v): m.UV = uv(c, u, v); m.mat = 'outfit'; return m
def solid(m, n): m.UV = np.tile(sol(n), (len(m.V), 1)); m.mat = 'outfit'; return m

# ------------------------------------------------------------------ jacket
JB = table([(.74, 0, -.004, .176, .136, .144), (.775, 0, -.004, .180, .140, .148), (.790, 0, -.004, .181, .141, .149), (.806, 0, -.004, .194, .154, .164), (.85, 0, -.004, .197, .157, .168), (.95, 0, -.005, .184, .146, .158), (1.05, 0, -.008, .170, .134, .146),
            (1.15, 0, -.012, .163, .126, .134), (1.21, 0, -.016, .166, .118, .120), (1.25, 0, -.018, .168, .104, .104), (1.29, 0, -.018, .160, .092, .092)])
SP = np.array([(.142, 1.236, -.016), (.183, 1.176, -.017), (.206, 1.065, -.018), (.246, .985, -.012), (.280, .925, -.004), (.297, .884, .000), (.302, .862, .002), (.307, .832, .005), (.312, .784, .008)])
SR = np.array([.0475, .0655, .056, .0610, .0665, .0575, .0390, .0390, .0380]); SLEN = np.r_[0, np.cumsum(np.linalg.norm(np.diff(SP, axis=0), axis=1))]
SX = table([(l, *p, r) for l, p, r in zip(SLEN, SP, SR)])
_l = np.linspace(0, SLEN[-1], 160); _c = np.stack(SX(_l), 1); _t = nrm(np.gradient(_c[:, :3], axis=0))
def sleeve_param(P):
    from scipy.spatial import cKDTree
    d, i = cKDTree(_c[:, :3]).query(P); s = _l[i] + ((P - _c[i, :3]) * _t[i]).sum(1); x, y, z, r = SX(s); s = np.where(i == 0, np.minimum(_l[0] + ((P - _c[0, :3]) @ _t[0]), 0) + np.where(i == 0, 0, 0), s)
    C = np.stack([x, y, z], 1); q = P - C; q = q - (q * _t[i]).sum(1, keepdims=True) * _t[i]; out = np.cross([0, 0, 1.], _t[i]) * -1; out = nrm(out * np.sign(out[:, :1] + 1e-9)); a = np.arctan2(q[:, 2], (q * out).sum(1)); return s, a, np.linalg.norm(q, axis=1), r
def folds(s, a):
    pf = smooth(.24, .33, s) * smooth(.405, .37, s); f = .0060 * pf * np.sin(s * 118 + 1.5 * np.sin(a * 2 + .6) + a) ; f += .0045 * smooth(.12, .20, s) * smooth(.33, .25, s) * np.sin(s * 95 - 2.2 * np.cos(a - .5)) * (.5 + .5 * np.sin(a * 1.0 + 2.0))
    f += .0040 * pf * np.sin(a * 5 + s * 30); f += .0032 * smooth(.02, .06, s) * smooth(.16, .10, s) * np.sin(a * 4 + s * 60); return f
def sleeve(P):
    s, a, r, R = sleeve_param(P); d = r - R - folds(s, a); return np.maximum(d, s - SLEN[-1])
def jbody(P):
    d = column(P, JB, 2.35); a = np.arctan2(P[:, 0], P[:, 2] + .01); y = P[:, 1]
    f = .0055 * smooth(.80, .83, y) * smooth(.93, .85, y) * np.sin(a * 13 + 2 * np.sin(y * 40)) + .0045 * smooth(.86, .95, y) * smooth(1.20, 1.10, y) * np.sin(a * 6 + y * 34 + 1.3 * np.sin(a * 3)) + .0035 * smooth(.85, .9, y) * np.sin(y * 62 + a * 3.0) * smooth(1.15, 1.0, y)
    return d - f
def jacket_f(P): return smin(jbody(P), sleeve(P), .020)
def fe(y): return .083 + .004 * np.sin(np.minimum(y, 1.10) * 21) * smooth(1.13, 1.08, y) + .85 * np.maximum(y - 1.205, 0)      # front opening: nearly closed over the chest, then a V to the shoulder
def top_y(P): return 1.278 - .28 * np.maximum(np.abs(P[:, 0]) - .140, 0) - .044 * smooth(.0, -.09, P[:, 2]) * smooth(.165, .12, np.abs(P[:, 0])) - .004 * smooth(.02, .08, P[:, 2])
def arm_share(P):
    """how much of the arm motion the cloth takes: one function of position for sleeve AND body, so the armhole seam never opens"""
    return .10 + .90 * smooth(-.05, .15, sleeve_param(P)[0])
def sleeve_w(P): return jacket_w(P, arm_share(P))
def jacket_w(P, t=None):
    if t is None: t = arm_share(P) * smooth(.050, .012, sleeve(P)) * smooth(1.05, 1.14, P[:, 1])
    a = rig.arm_weights(P, soft=.06, torso=False); sp = rig.spine_weights(P); w = {k: v * t for k, v in a.items()}; w['LeftLowerArm'] = w['LeftLowerArm'] + w.pop('LeftHand')
    for k, v in sp.items():
        k = 'UpperChest' if k in ('Neck', 'Head') else k; w[k] = w.get(k, 0) + v * (1 - t)
    return w
def jacket():
    """body and sleeve are separate surfaces so the arm can lift without webbing"""
    # body
    m = march(jbody, (-.02, .735, -.20), (.24, 1.31, .20), .0155, 'outfit'); m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
    m = clip(m, m.V[:, 1] - .770); m = clip(m, np.where(m.V[:, 2] > 0, m.V[:, 0] - fe(m.V[:, 1]), 1)); m = clip(m, top_y(m.V) - m.V[:, 1]); m = clip(m, np.maximum(sleeve(m.V) + .022, 1.13 - m.V[:, 1])); m.W = jacket_w(m.V)
    ang_ = lambda V: np.arctan2(V[:, 0], V[:, 2] + .01) / np.pi; q = paint(m, 'jbody', ang_(m.V), (1.29 - m.V[:, 1]) / .54); sh = shell(q, .0065); solid(sh[1], 'ink'); L = paint(sh[2], 'lining', ang_(m.V), (1.29 - m.V[:, 1]) / .54); c = L.V[L.F].mean(1); hid = (sleeve(c) < .058) & (c[:, 1] > 1.09) & (c[:, 2] < .06); out = sh[:2] + [faces(L, ~hid), solid(faces(L, hid), 'ink')]      # the lining is dark around the armhole: that part shows when the arm is raised
    # sleeve
    m = march(sleeve, (.09, .735, -.10), (.41, 1.31, .10), .0135, 'outfit'); s = sleeve_param(m.V)[0]; m = clip(m, SLEN[-1] - .006 - s); m = clip(m, top_y(m.V) - m.V[:, 1]); s = sleeve_param(m.V)[0]; m = clip(m, np.where(s < .10, jbody(m.V) + .016, 1)); m.W = sleeve_w(m.V)
    s, a, _, _ = sleeve_param(m.V); q, u = cylwrap(m, a / (2 * np.pi) + .5); s = sleeve_param(q.V)[0]; paint(q, 'sleeve', u, (s + .03) / (SLEN[-1] + .03)); out.append(q); sh = shell(m, .0065); solid(sh[1], 'ink'); solid(sh[2], 'ink'); sm = s_ = sleeve_param(sh[2].V)[0]; f = sm[sh[2].F].mean(1); out += [sh[1], faces(sh[2], (f < .06) | (f > SLEN[-1] - .06))]
    return out + lapel()

def on_jacket(p, off, it=8):
    p = np.asarray(p, float).reshape(-1, 3)
    for _ in range(it): p = p - grad(jacket_f, p) * (jacket_f(p) - off)[:, None]
    return p
def lapel():
    """front edge folded outwards: a black facing along the opening, then the purple lining that flares to a point on the shoulder"""
    k = np.linspace(0, 1, 18); ys = 1.280 + (1.105 - 1.280) * k; wt = PchipInterpolator([1.10, 1.13, 1.165, 1.21, 1.240, 1.258, 1.28], [.001, .018, .042, .078, .086, .072, .052])(ys); rows = []; jj = np.linspace(0, 1, 10)
    for y, wi, t in zip(ys, wt, k):
        e = np.array([fe(np.array([y]))[0] - .004, y, .10]); P = e + np.stack([wi * jj, -.020 * jj ** 1.5 * (1 - t), -.6 * wi * jj], 1); n = min(wi / .05, 1.)
        lift = (.001 + n * np.interp(jj, [0, .15, .4, .75, 1], [0, .008, .011, .013, .017])); q = on_jacket(P, 0.); rows.append(q + grad(jacket_f, q) * lift[:, None])
    from scipy.ndimage import gaussian_filter1d as gf; R = gf(gf(np.array(rows), 1.3, axis=0, mode='nearest'), .7, axis=1, mode='nearest'); m = grid(R); m.N = m.normals()
    if (m.N * grad(jacket_f, m.V)).sum() < 0: m.flip(); m.N = -m.N
    U = m.UV.copy(); m.W = jacket_w(m.V); col = np.round(m.UV[m.F].mean(1)[:, 0] * 9 - .5).astype(int) if np.ptp(U[:10, 0]) > .5 else np.round(m.UV[m.F].mean(1)[:, 1] * 9 - .5).astype(int); m.L0 = None
    m.UV = U; sh = shell(m, .004, False); a = sh[0]; f = col < 4; b = solid(faces(a, f), 'black'); a = faces(a, ~f); a = paint(a, 'lining', .25 + .2 * a.UV[:, 0], .15 + .3 * a.UV[:, 1]); solid(sh[1], 'ink'); solid(sh[2], 'black'); return [a, b] + sh[1:]

def hood():
    """draped hood on the back: lavender lining roll on top, black pouch below"""
    n = 33; u = np.linspace(-1, 1, n); au = np.abs(u); ca = np.sqrt(np.maximum(1 - au ** 2.4, 0))
    rim = np.stack([.186 * np.sin(u * np.pi / 2) , 1.290 - .030 * ca - .062 * (1 - ca) ** 1.5, .020 - .158 * ca], 1)
    att = np.stack([.176 * np.sin(u * np.pi / 2) * (1 - .10 * ca), 1.225 - .215 * ca ** 1.6, .016 - .161 * ca], 1)
    inn = np.stack([.150 * np.sin(u * np.pi / 2), 1.262 - .045 * ca - .020 * (1 - ca) ** 2, .016 - .096 * ca], 1)
    rows = []; vv = np.linspace(0, 1, 12); outd = nrm(np.stack([np.sin(u * np.pi / 2) * .9, np.zeros(n), -ca - .05], 1))
    for v in np.linspace(1, 0, 6)[:-1]: rows.append(rim * (1 - v) + inn * v + np.array([0, .010, 0]) * np.sin(v * np.pi))
    for v in vv:
        b = np.sin(v * np.pi) ** .8 * (.012 + .034 * ca) + .004 * np.sin(v * 13 + 3 * u) * np.sin(v * np.pi); p = rim * (1 - v) + att * v + outd * b[:, None] + np.array([0, -.012, 0]) * (np.sin(v * np.pi) * ca)[:, None]; rows.append(p)
    R = np.array(rows); d = jacket_f((R.reshape(-1, 3)) * [1, 1, 1] * np.where(R.reshape(-1, 3)[:, :1] < 0, [-1, 1, 1], [1, 1, 1])).reshape(R.shape[:2])
    m = grid(R); m.N = m.normals();
    if (m.N[-n * 6:] @ [0, 0, -1.]).sum() < 0: m.flip(); m.N = -m.N
    q = m.V * np.where(m.V[:, :1] < 0, [-1, 1, 1], [1, 1, 1]); V = q
    for _ in range(3):
        f = jacket_f(V); lo = .004 - .016 * np.tile(au, len(R)) ** 6; V = V + grad(jacket_f, V) * np.maximum(lo - f, 0)[:, None] * (np.arange(len(V)) >= n * 6)[:, None]
    m.V = V * np.where(m.V[:, :1] < 0, [-1, 1, 1], [1, 1, 1]); m.N = nrm(m.normals())
    paint(m, 'hood', m.UV[:, 0], m.UV[:, 1]); L = jacket_w(np.abs(m.V) * [1, 0, 0] + m.V * [0, 1, 1]); m.W = {}
    for k, v in L.items():
        if k.startswith('Left'): m.W[k] = v * (m.V[:, 0] > 0); m.W[k.replace('Left', 'Right')] = v * (m.V[:, 0] <= 0)
    rest = 1 - sum(m.W.values()); m.W['UpperChest'] = rest * smooth(1.02, 1.14, m.V[:, 1]); m.W['Chest'] = rest - m.W['UpperChest']; return [m]

# ------------------------------------------------------------------ top
CROP = table([(1.11, 0, -.002, .0935, .120, .074), (1.15, 0, -.002, .0945, .1235, .076), (1.20, 0, -.004, .0965, .1255, .080), (1.24, 0, -.006, .095, .100, .078), (1.27, 0, -.008, .06, .05, .05)])
def crop_f(P):
    ax = np.abs(P[:, 0]); a = np.arctan2(P[:, 0], P[:, 2]); f = .0035 * smooth(1.21, 1.14, P[:, 1]) * np.sin(a * 9 + 1.0 * np.sin(P[:, 1] * 50)) + .0015 * smooth(1.25, 1.2, P[:, 1]) * np.sin(ax * 90 - P[:, 1] * 70)
    c = np.maximum(column(P, CROP, 2.2), P[:, 1] - 1.262); return smin(body.torso(P) - .0055, c, .024) - f
def top():
    m = march(crop_f, (-.012, 1.10, -.12), (.125, 1.345, .16), .0105, 'outfit'); m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
    V = m.V; x, y, z = V.T; m = clip(m, y - (1.139 + .024 * np.exp(-(x / .035) ** 2) * (z > 0) + .0035 * np.sin(x * 160) * (z > 0)))
    x, y, z = m.V.T; hi = np.where(z > 0, 1.279 + .62 * np.maximum(x - .012, 0) , 1.292 + .25 * x); arm = 1.232 + 2.6 * np.maximum(.094 - x, 0) ** 1.0; m = clip(m, np.minimum(hi - y, arm - y)); m = clip(m, .110 - m.V[:, 0])
    m.W = {k: v for k, v in rig.spine_weights(m.V).items()}; fz = m.N[m.F][:, :, 2].mean(1) > -.05; res = []
    for k in (True, False):
        q = faces(m, fz == k); u = .25 + (q.V[:, 0]) / .23 * .5 * (1 if k else 1) + (0 if k else .5); paint(q, 'crop', u, (1.345 - q.V[:, 1]) / .22); res.append(q)
    sh = shell(m, .0035); solid(sh[1], 'lav'); inn = solid(sh[2], 'lav'); return res + [sh[1], inn]
def bib():
    f = lambda P: smin(body.torso(P), body.arm(P), .042) - .0032; m = march(f, (-.012, 1.20, -.12), (.15, 1.375, .12), .0105, 'outfit'); m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
    x, y, z = m.V.T; bw = np.minimum(.030 + 1.6 * np.maximum(1.328 - y, 0), .060); m2 = clip(m, np.minimum(1.350 - y, np.minimum(y - 1.255, bw - x)))
    solid(m2, 'dark'); m2.W = rig.spine_weights(m2.V)
    g = lambda P: smin(body.torso(P), body.arm(P), .042) - .0105; s = march(g, (-.012, 1.13, -.12), (.15, 1.375, .14), .0105, 'outfit'); x, y, z = s.V.T; c = .078 + .30 * np.maximum(1.29 - y, 0); s = clip(s, .0085 - np.abs(x - c)); s = clip(s, s.V[:, 1] - 1.215)
    s.W = body.body_weights(s.V); s = shell(s, .004, inner=False); [solid(q, 'black') for q in s]; return [m2] + s

# ------------------------------------------------------------------ shorts + belt
SH = table([(.80, .0735, -.004, .0725, .083, .086), (.84, .073, -.004, .0705, .081, .086), (.88, .068, -.005, .0680, .080, .090), (.92, .058, -.006, .066, .079, .092)])
def shorts_f(P):
    ax = np.abs(P[:, 0]); Q = np.stack([ax, P[:, 1], P[:, 2]], 1); y = P[:, 1]; a = np.arctan2(P[:, 0], P[:, 2])
    hip = np.maximum(column(P, body.TORSO, 2.2) - .010, slab(P, .843, 1.05) + .4 * np.maximum(ax - .03, 0) * (y < .895)); lg = np.maximum(column(Q, SH, 2.2), slab(P, .79, .93)); d = smin(hip, lg, .016)
    return d - .0028 * np.sin(np.abs(a) * 11 + 1.2 * np.sin(y * 30)) * smooth(1.0, .93, y) - .0018 * np.sin(y * 85 + ax * 60) * np.exp(-((ax - .03) / .03) ** 2) * smooth(.95, .90, y)
def hw(P): return {k: v for k, v in body.body_weights(P).items() if not k.startswith(('LeftU', 'LeftS', 'LeftH')) or k == 'LeftUpperLeg'}
def shorts():
    m = march(shorts_f, (-.012, .785, -.13), (.17, 1.06, .13), .0115, 'outfit'); m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
    m = clip(m, 1.036 - m.V[:, 1]); m = clip(m, m.V[:, 1] - (.824 + .10 * np.maximum(m.V[:, 0] - .06, 0))); m.W = hw(m.V); fz = m.N[m.F][:, :, 2].mean(1) >= 0; res = []
    for k in (True, False):
        q = faces(m, fz == k); paint(q, 'shorts', (.0 if k else .5) + q.V[:, 0] / .16 * .49, (1.04 - q.V[:, 1]) / .225); res.append(q)
    sh = shell(m, .005, inner=True); solid(sh[1], 'ink'); solid(sh[2], 'ink'); return res + sh[1:]
def belt():
    out = []
    for y0, tilt, off, w in ((1.0145, .04, .0050, .0115),):
        f = lambda P: shorts_f(np.stack([P[:, 0], np.maximum(P[:, 1], .94), P[:, 2]], 1)) - off; m = march(f, (-.012, .97, -.13), (.17, 1.05, .13), .0115, 'outfit'); m = clip(m, m.V[:, 0]); m.V[np.abs(m.V[:, 0]) < 1e-6, 0] = 0
        m = clip(m, w - np.abs(m.V[:, 1] - y0)); m.W = hw(m.V); a = np.arctan2(m.V[:, 0], m.V[:, 2]) / np.pi; paint(m, 'band', a, (y0 + w - m.V[:, 1]) / (2 * w)); sh = shell(m, .004, inner=False); solid(sh[1], 'ink'); out += [q for q in sh]
    return out

def build(images):
    half = jacket() + top() + bib() + shorts() + belt(); ms = half + [q.mirror() for q in half] + hood()
    import outfit_tex; return {'Outfit': ms}, {'outfit': outfit_tex.sheet()}, [dict(name='cloth', tex='outfit'), ][:0] + [dict(name='outfit', tex='outfit', shade=[.62, .56, .74], shift=-.10, toony=.90, outline=.0011, ocolor=[.05, .035, .08], rim=[.09, .07, .13], rimpow=5.)], []
