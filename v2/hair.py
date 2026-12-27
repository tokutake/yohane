"""Hair as overlapping lens-shaped locks laid on guide surfaces (skull in front, a falling curtain behind)."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator
from scipy.ndimage import gaussian_filter, minimum_filter1d
from core import *
import rig, face, tex
from tex import *
Y0, YH = 1.62, .92; NC = 8
rng = np.random.default_rng(11)
def huv(u, y, cell): return np.stack(np.broadcast_arrays((cell % NC + .03 + .94 * np.clip(u, 0, 1)) / NC, np.clip((Y0 - y) / YH, .002, .998)), -1)
AR = .080
def skull(a, y, off):
    """a = arc length from the front centre, positive to the character's left"""
    th = a / AR; w, f, b, c = face.SEC(np.minimum(y, 1.594)); s, co = np.sin(th), np.cos(th); d = np.where(co > 0, f - c, c - b); n = 2.12
    x = w * spow(s, 2 / n); z = c + d * spow(co, 2 / n); N = nrm(np.stack([s, .10 + 0 * s + np.maximum(y - 1.50, 0) * 6, co], -1)); return np.stack(np.broadcast_arrays(x, y, z), -1) + N * np.asarray(off)[..., None], N
# ---- curtain behind the back
CT = table([(.70, .115, -.170, -.268), (.80, .138, -.165, -.258), (.90, .134, -.165, -.250), (1.05, .124, -.150, -.230), (1.17, .112, -.115, -.204), (1.27, .110, -.080, -.156), (1.35, .100, -.046, -.112), (1.42, .087, -.030, -.096), (1.485, .083, -.026, -.0935), (1.52, .077, -.016, -.086), (1.55, .066, -.012, -.074), (1.60, .036, -.01, -.045)])
_H = None
def backz():
    """lowest z the hair may take so it always lies on top of the hood and jacket"""
    global _H
    if _H is None:
        import clothes
        h = clothes.hood()[0]; q = h.V[33 * 5:]; ff = LinearNDInterpolator(q[:, :2] * [1, 1], q[:, 2]); xs, ys = np.linspace(-.24, .24, 49), np.linspace(.68, 1.45, 78); X, Y = np.meshgrid(xs, ys, indexing='ij'); Z = np.nan_to_num(ff(X, Y), nan=.1)
        cx, cz, rx, rf, rb = clothes.JB(np.clip(Y, .75, 1.25)); J = np.where((np.abs(X) < rx) & (Y < 1.25), cz - rb * np.maximum(1 - np.abs(X / rx) ** 2.3, 0) ** (1 / 2.3) - .008, .1); Z = np.minimum(Z, J); Z = minimum_filter1d(Z, 5, axis=1); Z = minimum_filter1d(Z, 3, axis=0); Z = gaussian_filter(Z, (1.0, 1.6)); _H = RegularGridInterpolator((xs, ys), Z, bounds_error=False, fill_value=.1)
    return _H
def curtain(s, y, off):
    """s in -1.1..1.1 across the back"""
    X, zs, zb = CT(y); off = off * (1 - .75 * smooth(1.47, 1.505, y)); ph = s * np.pi / 2; x = X * np.sin(ph); z = zs + (zb - zs) * np.cos(ph); N = nrm(np.stack([np.sin(ph) * .8, np.full_like(ph, .08), -np.cos(ph) - .25], -1)); P = np.stack(np.broadcast_arrays(x, y, z), -1) + N * np.asarray(off)[..., None]
    lim = backz()(P[..., [0, 1]]) - .007 - np.asarray(off) * .8; d = lim - P[..., 2]; P[..., 2] = np.where(d > -.02, P[..., 2] + np.where(d > 0, d, 0) * 1 - .0, P[..., 2]) if False else np.minimum(P[..., 2], lim); return P, N
def lens(P, N, off_t, cell, yv, blend=.55, u=None):
    """P (rows, k, 3) front surface; closed with a flat back. off_t = thickness per row"""
    r, k = P.shape[:2]; j = np.linspace(-1, 1, k); back = P - N * (off_t[:, None] * (1 - .75 * np.abs(j) ** 3))[..., None]; Q = np.concatenate([P, back[:, ::-1]], 1); uu = np.r_[(j + 1) / 2, (j[::-1] + 1) / 2]
    m = grid(Q, huv(np.broadcast_to(uu, (r, 2 * k)), np.repeat(yv[:, None], 2 * k, 1), cell), wrap=True); m.mat = 'hair'; f = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]); mid = np.repeat(Q.mean(1), 2 * k + 1, 0)
    # orient by front face
    fr = m.F[:, 0] % (2 * k + 1) < k - 1; Nf = np.concatenate([N, -N[:, ::-1], N[:, :1]], 1).reshape(-1, 3)
    if (f[fr] * Nf[m.F[fr, 0]]).sum() < 0: m.flip()
    n = m.normals(); m.N = nrm(n * (1 - blend) + Nf * blend); return m
def prof(t, tip=.55, root=.7):
    """relative width: quick opening, long taper into a point"""
    return np.minimum(root + (1 - root) * smooth(0, .25, t), 1) * np.clip((1 - t) / tip, 0, 1) ** .72 + 1e-3
def front_lock(pts, w, off, cell, rows=13, k=7, tip=.55, th=.0045, puff=.0035, root=.8):
    """pts: (arc, y) 2-D path on the skull"""
    C_ = spline(pts, rows); t = np.linspace(0, 1, rows); d = nrm(np.gradient(C_, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1); n *= np.sign(n[:, :1]); wd = w * prof(t, tip, root); j = np.linspace(-1, 1, k)
    A = C_[:, None] + n[:, None] * (j[None, :, None] * wd[:, None, None] / 2); o = off + puff * (1 - j[None] ** 2) * np.minimum(wd / w * 1.4, 1)[:, None] - .001 * np.abs(j[None]); o = o + .004 * np.maximum(t - .6, 0)[:, None]
    P, N = skull(A[..., 0], A[..., 1], o); tx = nrm(np.gradient(P, axis=1)); m = lens(P, nrm(N + .35 * tx * j[None, :, None]), th * np.clip(wd / w * 1.5, .15, 1), cell, C_[:, 1]); m.weight({'Head': 1.}); return m
def free_lock(pts, w, out, cell, rows=24, k=5, tip=.6, th=.005, puff=.004, root=.6, twist=0.):
    C_ = spline(pts, rows); t = np.linspace(0, 1, rows); T, X, O = frames(C_, out); a = twist * t[:, None]; X, O = X * np.cos(a) + O * np.sin(a), O * np.cos(a) - X * np.sin(a); wd = w * prof(t, tip, root); j = np.linspace(-1, 1, k)
    P = C_[:, None] + X[:, None] * (j[None, :, None] * wd[:, None, None] / 2) + O[:, None] * ((puff * (1 - j ** 2))[None, :, None] * np.minimum(wd / w * 1.4, 1)[:, None, None]); N = nrm(O[:, None] + .5 * X[:, None] * j[None, :, None]); return lens(P, np.broadcast_to(N, P.shape), th * np.clip(wd / w * 1.5, .15, 1), cell, C_[:, 1])
def back_lock(s0, w, y1, off, cell, ph, amp=.095, rows=28, k=7, y0=1.575, tip=.42, drift=0., wl=.235):
    y = np.linspace(y0, y1, rows); t = np.linspace(0, 1, rows); wave = np.sin((1.38 - y) / wl * 2 * np.pi + ph) * amp * smooth(1.38, 1.05, y); c = s0 + wave + drift * smooth(1.4, .9, y); W = CT(y)[0] * np.pi / 2; wd = w * prof(t, tip, .8) / W; j = np.linspace(-1, 1, k)
    S_ = c[:, None] + j[None] * wd[:, None] / 2; o = off + .009 * (1 - j[None] ** 2) * np.minimum(prof(t, tip) * 1.4, 1)[:, None] + (.022 * smooth(.6, 1, t) * np.sin(ph * 2 + 1))[:, None] + .006 * np.sin((1.38 - y) / wl * 2 * np.pi + ph + 1.4)[:, None] * smooth(1.35, 1.05, y)[:, None]
    P, N = curtain(S_, np.repeat(y[:, None], k, 1), np.maximum(o, .001)); return lens(P, nrm(N + .35 * np.stack([np.cos(S_ * np.pi / 2), 0 * S_, np.sin(S_ * np.pi / 2)], -1) * j[None, :, None]), .006 * np.clip(prof(t, tip) * 1.5, .12, 1), cell, y)

BY = np.array([1.43, 1.32, 1.20, 1.07, .94, .80]); BS = np.array([-.85, -.42, 0, .42, .85])
def back_w(m):
    x, y = m.V[:, 0], m.V[:, 1]; s = np.arcsin(np.clip(x / CT(y)[0], -1, 1)) / (np.pi / 2); sw = np.maximum(1 - np.abs(s[:, None] - BS) / .43, 0); sw[s < BS[0], 0] = 1; sw[s > BS[-1], -1] = 1; sw /= sw.sum(1, keepdims=True); m.W = {}
    ks = np.interp(-y, -BY, np.arange(len(BY))); h = smooth(1.46, 1.40, y); lo = np.clip(ks - .5, 0, len(BY) - 2)
    for i in range(5):
        for k in range(len(BY) - 1): m.W[f'HairBack{i}_{k}'] = sw[:, i] * np.maximum(1 - np.abs(lo - k), 0) * h
    m.W['Head'] = 1 - h; return m
SIDE = [(.0745, 1.512, .036), (.0785, 1.455, .038), (.0790, 1.405, .038), (.0900, 1.360, .044), (.1040, 1.315, .058), (.1060, 1.265, .084), (.0960, 1.215, .110), (.0860, 1.170, .126)]
SJ = [1, 3, 5, 7]
def side_w(m, s):
    J = np.array([SIDE[i] for i in SJ]) * [s, 1, 1]; y = m.V[:, 1]; ks = np.interp(-y, -J[:, 1], np.arange(4)); lo = np.clip(ks - .4, 0, 2); h = smooth(1.465, 1.425, y); n = 'HairSide' + ('L' if s > 0 else 'R'); m.W = {f'{n}_{k}': np.maximum(1 - np.abs(lo - k), 0) * h for k in range(3)}; m.W['Head'] = 1 - h; return m

def build(images):
    ms = []; ch = []
    # scalp cap so no skin shows between locks (starts at the hairline)
    a = np.linspace(-np.pi, np.pi, 49) * AR; v = np.linspace(0, 1, 12); hl = lambda a: 1.522 - .092 * smooth(.060, .105, np.abs(a)); Y = hl(a)[None] + (1.592 - hl(a))[None] * v[:, None]; P, N = skull(np.repeat(a[None], 12, 0), Y, np.full(Y.shape, .0035)); m = grid(P, huv(np.repeat((np.linspace(0, 6, 49) % 1)[None], 12, 0), Y, 7), mat='hair'); m.orient([0, 1.5, 0]); m.N = nrm(N.reshape(-1, 3)); m.weight({'Head': 1.}); ms.append(m)
    F = lambda *k, **q: ms.append(front_lock(*k, **q))
    # ---- bangs. second layer (under) first
    for s in (1, -1):
        F([(s * .030, 1.565), (s * .040, 1.520), (s * .055, 1.484), (s * .066, 1.456)], .022, .0060, 5)
        F([(s * .064, 1.560), (s * .080, 1.510), (s * .086, 1.455), (s * .084, 1.425), (s * .080, 1.400)], .036, .0060, 6, rows=20)
    F([(.004, 1.568), (.003, 1.520), (.001, 1.482), (-.0015, 1.4475)], .037, .0105, 0, tip=.62)                                  # centre
    F([(-.013, 1.566), (-.0175, 1.515), (-.0145, 1.480), (-.0065, 1.4500)], .017, .0085, 1)
    F([(.017, 1.566), (.0195, 1.515), (.0200, 1.485), (.0170, 1.4610)], .013, .0085, 2)
    F([(-.022, 1.564), (-.027, 1.520), (-.032, 1.487), (-.031, 1.466)], .011, .0070, 3)
    F([(.027, 1.566), (.036, 1.522), (.0600, 1.482), (.0712, 1.447), (.0735, 1.4300)], .029, .0120, 3, rows=18)                    # swept to the left
    F([(-.030, 1.566), (-.040, 1.522), (-.0600, 1.482), (-.0720, 1.445), (-.0725, 1.4230)], .029, .0120, 4, rows=18)
    F([(.048, 1.566), (.064, 1.520), (.078, 1.470), (.0800, 1.437), (.0745, 1.4110)], .035, .0110, 1, rows=20)
    F([(-.048, 1.566), (-.064, 1.520), (-.077, 1.470), (-.0790, 1.434), (-.0730, 1.4060)], .035, .0110, 2, rows=20)
    for s in (1, -1): F([(s * .066, 1.562), (s * .087, 1.515), (s * .098, 1.470), (s * .101, 1.435)], .030, .0125, 6, rows=16)
    for s in (1, -1): F([(s * .092, 1.558), (s * .104, 1.505), (s * .1055, 1.450), (s * .1000, 1.398)], .032, .0095, 5, rows=18)
    for p, w in (([(.010, 1.56), (.021, 1.50), (.027, 1.478), (.027, 1.460)], .0045), ([(-.024, 1.56), (-.042, 1.50), (-.046, 1.478), (-.047, 1.462)], .0045), ([(.040, 1.56), (.058, 1.50), (.069, 1.45), (.066, 1.425)], .0040)): F(p, w, .0150, 4, k=5, puff=.0015, th=.002)
    # ---- side locks in front of the ears
    B = np.array(SIDE)
    for s in (1, -1):
        def L(d, w, end, cell, out=(1, 0, .8), **q):
            q_ = np.linspace(0, 1, len(B)); g = q_ * min(end, 1.); p = np.stack([PchipInterpolator(q_, B[:, k])(g) for k in range(3)], 1) + np.outer(g ** .8, d); p[-1] += [-.006, 0, -.004]      # cut the path short instead of squashing it
            if end > 1: p[-1, 1] -= (end - 1) * .3
            p = p * [s, 1, 1]; ms.append(side_w(free_lock(p, w, np.array(out) * [s, 1, 1], cell, rows=30, **q), s))
        L((.012, 0, -.010), .040, .88, 1, th=.006, puff=.008); L((.000, 0, .000), .042, .80 if s > 0 else .92, 5 if s > 0 else 0, th=.007, puff=.009, tip=.7); L((-.010, 0, .012), .018, .56, 2, th=.004); L((.026, 0, -.016), .026, 1.04, 6, th=.005, puff=.006, tip=.7); L((.010, 0, .014), .010, 1.08, 3, th=.003); L((-.002, 0, .010), .006, .50, 4, th=.002)
        n = 'HairSide' + ('L' if s > 0 else 'R'); ch.append((n, 'Head', [B[i] * [s, 1, 1] for i in SJ], dict(stiff=1.0, grav=.12, drag=.45, r=.014, col=['body', 'arms'])))
    # ---- back: inner sheet, then two layers of locks
    s = np.linspace(-1.02, 1.02, 41); y = np.linspace(1.585, 1.33, 26); Sg, Yg = np.meshgrid(s, y); jag = .10 * np.abs(((s + 1.02) * 4.2) % 1 - .5); Yg = Yg - (np.linspace(0, 1, 26) ** 3)[:, None] * jag[None]; P, N = curtain(Sg, Yg, np.full(Sg.shape, .001)); m = grid(P, huv(np.repeat(((s + 1) * 2.5 % 1)[None], 26, 0), Yg, 7), mat='hair'); m.N = N.reshape(-1, 3).copy()
    if (np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]) * m.N[m.F[:, 0]]).sum() < 0: m.flip()
    inn = m.copy(); inn.F = inn.F[:, ::-1]; inn.N = -inn.N; inn.V = inn.V - m.N * .002; inn.UV = huv(np.full(len(inn.V), .5), np.full(len(inn.V), 1.60), 7); ms += [back_w(m), back_w(inn)]
    # upper layer: short overlapping locks that end on the hood
    for i, s0 in enumerate(np.linspace(-.93, .93, 10)): ms.append(back_w(back_lock(s0, .066, 1.300 - .075 * abs(s0) + .015 * np.sin(i * 2.1), .009, i % 7, 1.0 + i * .9, rows=18, tip=.38)))
    # long hair gathers into separate waving clumps, so the hood shows between them
    for c, (s0, y1, dr, ph) in enumerate(((-.74, .84, -.08, .4), (-.24, .76, -.06, 1.6), (.66, .82, .04, 4.4))):
        for k, (ds, w, dy, off, dp) in enumerate(((0, .074, 0, .006, 0), (-.15, .052, .10, .011, -.35), (.15, .050, .06, .013, .30), (.05, .030, -.03, .020, .55), (-.23, .014, .17, .018, -.8), (.24, .013, .13, .020, .8))):
            ms.append(back_w(back_lock(s0 + ds, w, y1 + dy, off, (c * 2 + k) % 7, ph + dp, amp=.12 + .015 * k, y0=1.56, tip=.50, drift=dr + ds * .12, k=7 if w > .02 else 5, wl=.31)))
    ms.append(back_w(back_lock(.22, .034, 1.02, .008, 3, 3.0, amp=.12, y0=1.55, tip=.6, wl=.31)))
    # ---- flyaway curls at the sides
    for s in (1, -1):
        for i, p in enumerate(([(.088, 1.500, -.030), (.108, 1.440, -.030), (.120, 1.385, -.034), (.112, 1.360, -.036), (.103, 1.372, -.036)], [(.086, 1.45, -.050), (.112, 1.360, -.062), (.146, 1.300, -.080), (.150, 1.262, -.090), (.138, 1.255, -.092)], [(.088, 1.42, -.060), (.128, 1.325, -.085), (.172, 1.280, -.120), (.186, 1.225, -.140), (.172, 1.185, -.145)],
                               [(.10, 1.33, -.085), (.158, 1.24, -.155), (.190, 1.150, -.190), (.178, 1.075, -.205), (.200, 1.02, -.212)], [(.10, 1.20, -.165), (.165, 1.08, -.215), (.170, .97, -.232), (.200, .89, -.240), (.190, .84, -.238)], [(.09, 1.05, -.215), (.120, .92, -.262), (.100, .80, -.285), (.135, .73, -.300), (.160, .72, -.296)])):
            p = np.array(p) * [s, 1, 1] + rng.normal(0, .004, (5, 3)); ms.append(back_w(free_lock(p, (.007, .008, .010, .014, .015, .014)[i], np.array([s, .1, -.8]), (i + 2) % 7, rows=26, tip=.8, th=.0025, puff=.002, root=.5, twist=s * .6)))
    for i, s0 in enumerate(BS): ch.append((f'HairBack{i}', 'Head', [curtain(np.array([s0]), np.array([q]), np.array([.006]))[0][0] for q in BY], dict(stiff=1.1, grav=.10, drag=.42, r=.016, col=['body'])))
    return {'Hair': ms}, {'hair': tex.img(sheet())}, [dict(name='hair', tex='hair', shade=[.74, .67, .82], shift=-.12, toony=.90, outline=.0009, ocolor=[.13, .09, .20], rim=[.20, .16, .28], rimpow=4.5)], ch

def sheet(S=2048):
    u, v = uvgrid(S, S); y = Y0 - v * YH; stops = [(.70, 0xb4c2fb), (.80, 0xc0bbf7), (.92, 0xd2b8f1), (1.05, 0xdac8f0), (1.20, 0xd2c8e8), (1.38, 0xc6bddc), (1.47, 0xbab1d0), (1.62, 0xaba1c2)]
    col = np.stack([np.interp(y, [s[0] for s in stops], [hx(s[1])[k] for s in stops]) for k in range(3)], -1); r = np.random.default_rng(5); lu = (u * NC) % 1
    im = Image.new('L', (S * 2, S * 2)); hi = Image.new('L', (S * 2, S * 2)); d, h = ImageDraw.Draw(im), ImageDraw.Draw(hi)
    for c in range(NC):
        for i in range(16):
            u0 = r.uniform(.05, .95); y0, ln = r.uniform(-.1, .8), r.uniform(.12, .45); k = np.linspace(0, 1, 40); du = r.uniform(-.10, .10); uu = (c + np.clip(u0 + du * k + .02 * np.sin(k * 9 + i), .02, .98)) / NC; vv = y0 + ln * k; wd = r.uniform(3, 9) * np.sin(np.pi * k) + .6; P = np.stack([uu, vv], 1) * S * 2; q = np.vstack([P + np.stack([wd / 2, 0 * wd], 1), (P - np.stack([wd / 2, 0 * wd], 1))[::-1]]); (d if i % 3 else h).polygon([tuple(x) for x in q], fill=int(r.uniform(110, 235)))
        for e in (.035, .965): d.line([((c + e) / NC * S * 2, 0), ((c + e) / NC * S * 2, S * 2)], fill=150, width=9)
    L = np.asarray(im.resize((S, S), Image.BOX), float) / 255; Hh = np.asarray(hi.resize((S, S), Image.BOX), float) / 255; dark = lerp(hx(0x685a94), hx(0x7a62bd), smooth(1.3, .9, y)[..., None])
    col = lerp(col, dark, (L * .62)[..., None]); col = lerp(col, hx(0xf0eafb), (Hh * .5)[..., None]); col = lerp(col, dark, (.28 * smooth(.30, .02, np.minimum(lu, 1 - lu)))[..., None])
    # angel ring just under the brim shadow
    zz = .0065 * np.abs(((lu * 7.0) % 1) * 2 - 1) + .004 * np.sin(lu * 31); a = smooth(1.4925 + zz, 1.4945 + zz, y) * smooth(1.508 - .4 * zz, 1.505 - .4 * zz, y); col = lerp(col, hx(0xf3edfd), (a * .72 * smooth(.02, .10, np.minimum(lu, 1 - lu)))[..., None])
    sh = smooth(1.512, 1.517, y); col = lerp(col, col * hx(0xb3a4c9), sh[..., None]); return col
