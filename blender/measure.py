"""Landmarks of the generated model, in the same terms as the reference sheet
measurements (front orthographic view). Called from build.py before the meshes
are joined; writes blender/measure.json. compare.py turns both into ratios."""
import json, os
import numpy as np
from mathutils import Vector
import head as headmod

def _co(objs):
    out = []
    for o in objs:
        out += [o.matrix_world @ v.co for v in o.data.vertices]
    return np.array([tuple(p) for p in out]) if out else np.zeros((0, 3))

def _section_x(obj, z):
    """x coordinates where the mesh's edges cross the plane at height z"""
    co = _co([obj]); e = np.array([tuple(ed.vertices) for ed in obj.data.edges])
    a, b = co[e[:, 0]], co[e[:, 1]]
    m = (a[:, 2] - z) * (b[:, 2] - z) < 0
    a, b = a[m], b[m]
    t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
    return a[:, 0] + (b[:, 0] - a[:, 0]) * t

def dump(path, *, body, head, strands, cap, top, shorts, socks, jacket, belt, garter, bandage, straps, shoes, choker):
    H = headmod.HC
    m = {}
    capv = _co(cap); hv = _co([head]); shoe = _co(shoes[1] + shoes[-1])
    m['cap_top'] = float(capv[:, 2].max())
    m['floor'] = float(shoe[:, 2].min())
    front = hv[(np.abs(hv[:, 0]) < 0.01) & (hv[:, 1] < H.y - 0.03)]
    m['chin'] = float(front[:, 2].min())
    m['cap_w'] = float(capv[:, 0].max() - capv[:, 0].min())
    # face parts (exact 2D layout = front view)
    P = headmod.face_layers({})
    def ext(k):
        a = np.array(P[k][0]); return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()
    wl = ext('whiteL'); ul = ext('ulashL'); il = ext('irisL'); ml = ext('mouthLine'); ns = ext('nose'); wr = ext('whiteR')
    X = headmod.HEAD_XF; sx, sz = X['sx'], X['sz']
    Z = lambda zr: X['pivot'] + (H.z + zr - X['pivot']) * sz
    m['eye_z'] = float(Z((ul[3] + wl[2]) / 2))
    m['eye_w'] = float((wl[1] - wl[0]) * sx)
    m['eye_h'] = float((ul[3] - wl[2]) * sz)
    m['eye_dx'] = float(((wl[0] + wl[1]) / 2 - (wr[0] + wr[1]) / 2) * sx)
    m['iris_d'] = float((il[1] - il[0]) * sx)
    m['nose_z'] = float(Z((ns[2] + ns[3]) / 2))
    m['mouth_z'] = float(Z((ml[2] + ml[3]) / 2))
    m['mouth_w'] = float((ml[1] - ml[0]) * sx)
    def face_w(f):          # head silhouette width at a fraction of head height from the top
        z = m['cap_top'] - f * (m['cap_top'] - m['chin'])
        s = hv[(np.abs(hv[:, 2] - z) < 0.004) & (hv[:, 1] < H.y + 0.02)]
        return float(2 * np.abs(s[:, 0]).max()) if len(s) else 0.0
    m['face_w_861'] = face_w(0.861); m['face_w_934'] = face_w(0.934)
    jv = _co([jacket])
    # jacket top over the shoulder, front half only (the hood sits behind), at the same
    # lateral position as the reference line (x = 0.096 * total height from centre)
    T = m['cap_top'] - m['floor']; xs = np.abs(jv[:, 0])
    sel = jv[(np.abs(xs - 0.096 * T) < 0.006) & (jv[:, 1] < 0.0) & (jv[:, 2] > m['chin'] - 0.3)]
    m['shoulder_z'] = float(sel[:, 2].max())
    m['crop_hem_z'] = float(_co([top])[:, 2].min())
    m['belt_z'] = float(_co(belt)[:, 2].mean())
    sv = _co([shorts]); m['shorts_hem_z'] = float(sv[:, 2].min())
    m['jacket_hem_z'] = float(jv[:, 2].min())
    hem = jv[jv[:, 2] < m['jacket_hem_z'] + 0.03]
    m['jacket_hem_w'] = float(hem[:, 0].max() - hem[:, 0].min())
    m['garter_z'] = float(_co(garter)[:, 2].mean())
    m['strap_end_z'] = float(_co(straps)[:, 2].min())
    m['bandage_z'] = float(_co(bandage)[:, 2].mean())
    m['sock_top_z'] = float(_co([socks])[:, 2].max())
    m['shoe_top_z'] = float(shoe[:, 2].max())
    m['choker_z'] = float(_co(choker)[:, 2].mean())
    bv = _co([body]); xs = _section_x(body, 0.35)
    m['leg_dx'] = float(xs[xs > 0].mean() - xs[xs < 0].mean())
    # right-leg silhouette width (front view) every centimetre
    prof = []
    for z in np.arange(0.20, 0.80, 0.01):
        xs = _section_x(body, z); xs = xs[xs < -0.02]
        prof.append([float(z), float(xs.max() - xs.min()) if len(xs) else 0.0])
    m['leg_w_prof'] = prof
    m['sock_w_prof'] = []
    for z in np.arange(0.18, 0.30, 0.01):
        xs = _section_x(socks, z); xs = xs[xs < -0.02]
        m['sock_w_prof'].append([float(z), float(xs.max() - xs.min()) if len(xs) else 0.0])
    tv = _co([strands]); m['hair_bottom_z'] = float(tv[tv[:, 1] > 0][:, 2].min())
    with open(path, 'w') as f: json.dump(m, f, indent=1)
    return m
