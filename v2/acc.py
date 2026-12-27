"""Cap, headphones, belt hardware, dangling straps (with bones), garter, plasters, earrings."""
import numpy as np
from core import *
from sdf import *
import rig, body, clothes
from atlas import uv, sol
from clothes import solid, paint
from shoes import frame, bar
CC = np.array([0, 1.518, -.006]); RX, RF, RB = .0935, .0985, .1040; H = .098
def cap_pt(t, v, g=0.):
    """v 0 crown .. 1 base"""
    c, s = np.cos(t), np.sin(t); e = np.sin(v * np.pi / 2) ** .92; y = H * np.cos(v * np.pi / 2) ** .82; rz = np.where(c > 0, RF, RB); seam = 1 + .010 * (np.abs(np.sin(3 * t)) ** .5 - .7) * np.sin(v * np.pi) ** .7
    tilt = -.016 * smooth(.3, 1, v) * (-c) + .010 * smooth(.3, 1, v) * np.maximum(c, 0) - .004
    P = np.stack([(RX + g) * e * s * seam, y + g * np.cos(v * np.pi / 2) + tilt, (rz + g) * e * c * seam + .010 * np.maximum(c, 0) * np.sin(np.pi * v ** 1.5) ], -1); return CC + P
def cap():
    ms = []; t = np.linspace(0, 2 * np.pi, 61); v = np.linspace(.02, 1, 15); T, V = np.meshgrid(t, v); m = grid(cap_pt(T, V)); u_, v_ = m.UV[:, 0], np.repeat(v, 61); paint(m, 'cap', u_, v_); m.orient(CC)
    m.N = m.normals(); back = clip(m, np.where(m.V[:, 2] < CC[2] - .04, np.hypot(m.V[:, 0] / .034, (m.V[:, 1] - CC[1] + .016) / .034) - 1, 1.)); sh = shell(back, .003, False); solid(sh[1], 'ink'); solid(sh[2], 'ink'); ms += sh
    ms.append(solid(grid(np.array([CC + [0, H + .0025, 0] + np.array([np.stack([.0075 * r * np.sin(a), y * np.ones(12), .0075 * r * np.cos(a)], 1)])[0] for r, y in ((1, -.006), (1., -.001), (.75, .002), (.01, .003)) for a in [np.linspace(0, 2 * np.pi, 12, endpoint=False)]]), wrap=True).orient(CC + [0, H, 0]), 'black'))
    # back strap
    a = np.linspace(np.pi - .42, np.pi + .42, 11); P = np.array([[cap_pt(np.array(x), np.array(w), .0015) for x in a] for w in (.90, 1.0)]); q = grid(P).orient(CC); q.N = q.normals(); sh = shell(q, .003, False); [solid(x, 'black') for x in sh]; ms += sh; ms += frame(cap_pt(np.array(np.pi), np.array(.95), .003), (1, 0, 0), (0, 1, 0), .012, .010, .0012)
    # brim
    a = np.linspace(-1.12, 1.12, 27); k = np.linspace(0, 1, 9); R = []
    for r in k:
        e = cap_pt(a, np.full_like(a, 1.0), .0005); w = np.cos(a / 1.12 * np.pi / 2) ** .62; L = .074 * w; d = nrm(np.stack([np.sin(a) * .42, 0 * a, np.ones_like(a)], 1)); p = e + d * (L * r)[:, None]; x = p[:, 0]; p[:, 1] += -.008 * r * w * (.45 + .55 * r) - 4.2 * x ** 2 * r + .004 * np.sin(r * np.pi) * w; R.append(p)
    b = grid(np.array(R)); b.N = b.normals()
    if b.N[:, 1].sum() < 0: b.flip(); b.N = -b.N
    paint(b, 'brim', b.UV[:, 0], b.UV[:, 1]); sh = shell(b, .0035, False); solid(sh[1], 'dark'); solid(sh[2], 'ink'); ms += sh; br = np.array(R)
    # rings through the brim edge (character's right) and pins
    for i, s in ((5, 1), (7, 1), (21, 1)):
        c = br[-1, i] * .75 + br[-3, i] * .25; ex = nrm(br[-1, i] - br[-4, i]); ey = np.array([0, 1., 0]); ms += frame(c + [0, -.001, 0], ex, ey, .017, .015, .0011, pin=False)
    ms.append(bar(br[-2, 5] + [0, .008, 0], br[-2, 9] + [0, .009, 0], .0010))
    for i in (19, 20, 22): p = br[-2, i] + [0, .003, 0]; ms.append(solid(tube([p, p + [0, .002, 0], p + [0, .003, 0]], [.0022, .0020, .0003], k=8, up=(0, 0, 1)).orient(), 'metal'))
    # original emblem on the front (raised): a crowned Y-shaped sigil
    def onc(x, y): t = np.arcsin(np.clip(x / RX, -1, 1)); return cap_pt(np.asarray(t), np.asarray(1 - y), .0034)
    G = [[(-.016, .55), (-.0105, .555), (.000, .42), (.0105, .555), (.016, .55), (.0028, .375), (.0028, .27), (-.0028, .27), (-.0028, .375)], [(-.021, .42), (-.012, .30), (-.0085, .315), (-.0165, .435)], [(.021, .42), (.012, .30), (.0085, .315), (.0165, .435)], [(-.010, .265), (.010, .265), (.0085, .235), (-.0085, .235)], [(0, .60), (.0035, .555), (0, .515), (-.0035, .555)]]
    from mathutils.geometry import delaunay_2d_cdt
    for g in G:
        g = np.array(g); g[:, 1] = (g[:, 1] - .40) * 1.35 + .40; g[:, 0] *= 1.45; g = np.vstack([g[i] + (g[(i + 1) % len(g)] - g[i]) * np.linspace(0, 1, 5)[:-1, None] for i in range(len(g))]); sc = np.array([1, .11]); r = delaunay_2d_cdt([tuple(p) for p in g * sc], [], [list(range(len(g)))], 1, 1e-7); q2 = np.array([tuple(p) for p in r[0]]) / sc; m = Mesh(onc(q2[:, 0], q2[:, 1]), r[2]).orient(CC); m.N = m.normals(); sh = shell(m, .0025, False, inner=False); solid(sh[0], 'white'); solid(sh[1], 'steel'); ms += sh
    for m in ms: m.weight({'Head': 1.})
    return ms
def ear_cup(c, n):
    """headphone cup: lathe around axis n"""
    n = nrm(np.array(n, float)); up = nrm(np.array([0, 1., 0]) - n * n[1]); sx = np.cross(up, n); out = []; a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    def lathe(pr, col=None):
        P = np.array([[c + n * h + (sx * np.sin(x) + up * np.cos(x)) * r for x in a] for h, r in pr]); m = grid(P, wrap=True); f = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]); pc = c + n * np.mean([p[0] for p in pr])
        if ((m.V[m.F].mean(1) - pc) * f).sum() < 0: m.flip()
        return solid(m, col) if col else m
    out.append(lathe([(-.024, .004), (-.024, .020), (-.022, .028), (-.016, .0315), (-.010, .030), (-.009, .0275)], 'ink')); out.append(lathe([(-.009, .0275), (-.008, .0345), (-.004, .0365), (.001, .0365), (.004, .035)], 'black')); out.append(lathe([(.002, .0345), (.004, .0362), (.0065, .0352), (.0068, .031)], 'glow'))
    out.append(lathe([(.0062, .032), (.010, .0305), (.0135, .0265), (.0145, .022)], 'black')); out.append(lathe([(.0145, .022), (.0165, .0205), (.0165, .0185), (.0150, .0178)], 'dark'))
    P = np.array([[c + n * .0152 + (sx * np.sin(x) + up * np.cos(x)) * r for x in a] for r in (.0002, .0178)]); m = grid(P, wrap=True); r = np.r_[np.zeros(29), np.ones(29)]; an = np.r_[a, 2 * np.pi]; an = np.r_[an, an]; paint(m, 'spoke', .5 + .5 * r * np.sin(an), .5 - .5 * r * np.cos(an)); f = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
    if (f @ n).sum() < 0: m.flip()
    out.append(m); return out
def phones():
    ms = []
    for s in (1, -1):
        c = np.array([s * .058, 1.322, .072]); n = nrm(np.array([s * .62, -.12, .78])); ms += ear_cup(c, n)
        ms += frame(c + [s * .021, .019, -.015], nrm([s * .5, .5, -.45]), nrm([s * .5, -.6, .2]), .020, .013, .002, 'metal', pin=False)
    # band round the back of the neck
    p = spline([(.082, 1.342, .052), (.094, 1.350, .015), (.086, 1.356, -.040), (.050, 1.358, -.078), (0, 1.358, -.090), (-.050, 1.358, -.078), (-.086, 1.356, -.040), (-.094, 1.350, .015), (-.082, 1.342, .052)], 33); m = tube(p, .0070, .0150, k=12, up=(0, 1, 0), n=2.8); ms.append(solid(m, 'black')); 
    for i, j in ((3, 6), (27, 30)): ms.append(solid(tube(p[i:j], .0082, .0162, k=12, up=(0, 1, 0), n=2.8), 'metal'))
    f = [q for q in ms]
    for m in f: 
        c = m.V.mean(0)
        t = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]])
        m.weight({'UpperChest': .65, 'Neck': .35})
    return ms
def strap(name, parent, pts, w, chains, flat=(0, 0, 1), end='buckle', buckles=(.35,), stiff=.6, tw=0.):
    """flat ribbon with 3 bones; first point sits on the clothes"""
    C_ = spline(pts, 17); T, X, O = frames(C_, flat); a = np.linspace(0, tw, 17)[:, None]; X, O = X * np.cos(a) + O * np.sin(a), O * np.cos(a) - X * np.sin(a); j = np.array([-1, 0, 1]); t = .0013; R = []
    for i in range(17): R.append([C_[i] + X[i] * w / 2 * x + O[i] * t * y for x, y in ((-1, 0), (-.9, 1), (.9, 1), (1, 0), (.9, -1), (-.9, -1))])
    m = grid(np.array(R), wrap=True); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_, axis=0), axis=1))]; L = L / L[-1]; paint(m, 'strap', np.repeat(L, 7), np.tile([0, .08, .92, 1, .92, .08, 0], 17)); m.orient(); fn = np.cross(m.V[m.F[:, 1]] - m.V[m.F[:, 0]], m.V[m.F[:, 2]] - m.V[m.F[:, 0]]); mid = np.repeat(C_, 7, 0)[m.F[:, 0]]
    if (fn * (m.V[m.F].mean(1) - mid)).sum() < 0: m.flip()
    cap_fan(m, 16 * 7, 7); ms = [m]; at = lambda k: int(round(k * 16))
    for b in buckles: i = at(b); ms += frame(C_[i], X[i], T[i], w * 1.45, w * 1.15, .0015); 
    if end == 'buckle': ms += frame(C_[16] + T[16] * w * .45, X[16], T[16], w * 1.5, w * 1.6, .0019)
    else:
        i = 16; ms.append(solid(box((0, 0, 0), (w * 1.15, w * .9, .004)), 'metal')); q = ms[-1]; M = np.stack([X[i], T[i], O[i]], 1); q.V = q.V @ M.T + C_[i]; q.orient()
    n = 3; J = [C_[at(k)] for k in (0, .34, .68, 1.)]; chains.append((name, parent, J, dict(stiff=stiff, grav=.35, drag=.45, r=.008, col=['legs'])))
    for q in ms:
        d = np.array([limb(q.V, [J[k], J[k + 1]], [0, 0]) for k in range(3)]); e = np.exp(-(d - d.min(0)) / .010); e /= e.sum(0); q.W = {f'{name}_{k}': e[k] for k in range(3)}
    return ms
def build(images):
    ch = []; ms = cap() + phones()
    # belt buckle + hanging tabs (character's left)
    def front(x, y, off):
        z = np.linspace(.16, .02, 200); P = np.stack([np.full(200, x), np.full(200, y), z], 1); d = clothes.shorts_f(P); i = int(np.argmax(d < off)); return np.array([x, y, z[i]])
    c = front(0, 1.0145, .010); q = frame(c, (1, 0, 0), (0, 1, 0), .026, .024, .0019) + [solid(box(c + [.020, 0, -.001], (.006, .025, .005)), 'metal')]; [m.weight({'Hips': .7, 'Spine': .3}) for m in q]; ms += q
    for i, (x, l, w, e) in enumerate(((.048, .105, .011, 'tip'), (.066, .150, .011, 'tip'), (.030, .058, .008, 'tip'))):
        P = [front(x + .006 * k, 1.004 - l * k, .012 + .006 * k) for k in (0, .33, .66, 1.)]; P[-1][2] = max(P[-1][2], P[-2][2] - .004); ms += strap(f'StrapBelt{i}', 'Hips', P, w, ch, end=e, buckles=(.45,) if i == 1 else (), stiff=1.2)
    # sleeve strap + buckles lying on the outer sleeve
    for s in (1, -1):
        k = np.linspace(.045, .335, 15); X, Y, Z, R = clothes.SX(k); p = np.stack([X, Y, Z], 1); t = nrm(np.gradient(p, axis=0)); o = nrm(np.cross([0, 0, 1.], t)); o *= np.sign(o[:, :1]); p = p + o * (R + .004)[:, None]
        for _ in range(5): p = p - o * (clothes.jacket_f(p) - .0035)[:, None] * .8
        b = np.array([[p[i] + np.array([0, 0, 1.]) * x + o[i] * y for x, y in ((-.010, -.004), (-.009, .001), (.009, .001), (.010, -.004))] for i in range(15)]); m = grid(b)
        if (m.normals() @ o[7]).sum() < 0: m.flip()
        solid(m, 'black'); q = [m] + frame(p[3] + o[3] * .002, (0, 0, 1), t[3], .030, .022, .0019) + frame(p[13] + o[13] * .002, (0, 0, 1), t[13], .028, .022, .0019)
        for z in (6, 7, 8, 9, 10): q.append(solid(tube([p[z] + o[z] * .001, p[z] + o[z] * .0026, p[z] + o[z] * .003], [.0024, .0022, .0003], k=8, up=(0, 0, 1)).orient(), 'metal'))
        for m in q: m.W = clothes.sleeve_w(m.V)
        ms += q if s > 0 else [m.mirror() for m in q]
    # long dangling straps from the jacket
    def jk(x, y, z, off=.006): return clothes.on_jacket([(abs(x), y, z)], off)[0] * [np.sign(x), 1, 1]
    D = [('StrapSideL', (.188, .800, .045), (.030, .235, .02), .019, 'buckle', (.30,)), ('StrapSideR', (-.188, .800, .045), (-.030, .235, .02), .019, 'buckle', (.30,)), ('StrapBackL', (.165, .800, -.10), (.045, .27, -.035), .019, 'tip', (.42,)), ('StrapBackR', (-.165, .800, -.10), (-.045, .27, -.035), .019, 'tip', (.42,)), ('StrapFrontR', (-.135, .84, .12), (-.012, .20, .012), .017, 'buckle', ())]
    for n, a, d, w, e, bk in D:
        a = jk(*a); hem = a + [0, -(a[1] - .764), 0]; hem = hem * [1.0, 1, 1]; hem2 = jk(hem[0], .800, hem[2], .010); hem2[1] = .764; end = np.array([hem2[0] + d[0], a[1] - d[1] - .05, hem2[2] + d[2]]); mid = hem2 * .45 + end * .55 + [d[0] * .25, 0, 0]
        ms += strap(n, 'Hips', [a, jk(hem2[0], .790, hem2[2], .012), hem2 * [1, 1, 1], mid, end], w, ch, flat=nrm(np.array([a[0], 0, a[2] + 1e-3])), end=e, buckles=bk, stiff=.5)
    # drawcords / thin straps down the jacket front
    for s in (1, -1):
        y = np.linspace(1.17, .83, 9); p = np.array([jk(s * (.128 - .008 * np.sin(k * 9)), k, .13, .004) for k in y]); m = tube(p, .0036, .0016, k=6, up=(0, 0, 1)); solid(m, 'ink'); q = [m] + frame(p[0], (1, 0, 0), (0, 1, 0), .013, .013, .0014, pin=False) + [solid(box(p[-1] + [0, -.006, .001], (.008, .016, .005)), 'metal')]
        for m in q:
            m.V[:, 0] = np.abs(m.V[:, 0]); m.W = clothes.jacket_w(m.V); m.V[:, 0] *= s
            if s < 0: m.W = {k.replace('Left', 'Right'): v for k, v in m.W.items()}
        ms += q
    # garter on the left thigh
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    def ring(y, h, off, col):
        rows = []
        for yy, g in ((y - h, off * .4), (y - h, off), (y + h, off), (y + h, off * .4)):
            cx, cz, rx, rf, rb = [q * np.ones(32) for q in body.LEG(np.full(32, y))]; co = np.cos(a); rows.append(np.stack([cx + np.sin(a) * (rx + g), yy + .004 * np.sin(a), cz + co * (np.where(co > 0, rf, rb) + g)], 1))
        m = solid(grid(np.array(rows), wrap=True).orient(), col); m.W = rig.leg_weights(m.V); return m
    gy = .752; ms.append(ring(gy, .0085, .0045, 'ink')); cx, cz, rx, rf, rb = [float(q[0]) for q in body.LEG(np.array([gy]))]; g = frame((cx, gy, cz + rf + .0062), (1, 0, 0), (0, 1, 0), .020, .020, .0018, pin=False) + frame((cx + .032, gy + .001, cz + rf * .86 + .004), nrm([.8, 0, -.5]), (0, 1, 0), .014, .020, .0014, pin=False)
    for m in g: m.W = rig.leg_weights(m.V)
    ms += g
    # plasters
    def plaster(y, side, a0, tilt, L=.020, col='bandage'):
        X, Y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 3)); yy = y + Y * .0055 + X * tilt * .010; cx, cz, rx, rf, rb = body.LEG(yy); th = a0 + X * L / .036; co = np.cos(th); P = np.stack([cx + np.sin(th) * (rx + .0012), yy, cz + co * (np.where(co > 0, rf, rb) + .0012)], -1); m = grid(P)
        if (m.normals() @ [np.sin(a0), 0, np.cos(a0)]).sum() < 0: m.flip()
        solid(m, col); m.W = rig.leg_weights(m.V); n = grid(P[:, 3:6] + np.array([np.sin(a0), 0, np.cos(a0)]) * .0008); n.F = m.F[:len(n.F)] * 0 + n.F
        if (n.normals() @ [np.sin(a0), 0, np.cos(a0)]).sum() < 0: n.flip()
        solid(n, 'lav'); n.W = rig.leg_weights(n.V); r = [m, n]; return r if side > 0 else [q.mirror() for q in r]
    ms += plaster(.352, 1, .25, .35) + plaster(.690, 1, .75, .3) + plaster(.300, -1, -.1, -.3, .017)
    # earrings
    for s in (1, -1):
        c = np.array([s * .0862, 1.4335, .0005]); q = [solid(tube([c, c + [0, -.002, 0], c + [0, -.004, 0]], [.0008, .0022, .0008], k=8).orient(), 'metal')] + frame(c + [0, -.011, 0], (0, 0, 1), (0, 1, 0), .009, .011, .0009, pin=False) + [bar(c + [0, -.016, 0], c + [0, -.026, 0], .0007)] + [solid(tube([c + [0, -.025, 0], c + [0, -.031, 0], c + [0, -.039, 0]], [.0004, .0030, .0003], k=6).orient(), 'violet')]
        for m in q: m.weight({'Head': 1.})
        ms += q
    return {'Outfit': ms}, {}, [], ch
