"""Skeleton in the design (A) pose, and the exact conversion to the T-pose."""
import numpy as np
from core import *

S = np.array([0.112, 1.302, -0.012]); E = np.array([0.216, 1.082, -0.018]); W = np.array([0.297, 0.868, 0.004])
HD = nrm(np.array([0.10, -1.0, 0.03])); HAND = W + HD * 0.012
FING = {'Index': (0.022, 0.070), 'Middle': (0.007, 0.077), 'Ring': (-0.008, 0.071), 'Little': (-0.021, 0.056)}
HEADC = np.array([0, 1.475, -0.005])

def bones():
    """name -> (parent, position in the design pose)"""
    B = {'Hips': (None, (0, 0.945, 0)), 'Spine': ('Hips', (0, 1.03, 0)), 'Chest': ('Spine', (0, 1.115, -0.004)),
         'UpperChest': ('Chest', (0, 1.205, -0.010)), 'Neck': ('UpperChest', (0, 1.318, -0.018)), 'Head': ('Neck', (0, 1.385, -0.008))}
    for s, L in ((1, 'Left'), (-1, 'Right')):
        f = lambda p: tuple(np.asarray(p) * [s, 1, 1])
        B[L + 'Shoulder'] = ('UpperChest', f((0.022, 1.300, -0.012)))
        B[L + 'UpperArm'] = (L + 'Shoulder', f(S)); B[L + 'LowerArm'] = (L + 'UpperArm', f(E)); B[L + 'Hand'] = (L + 'LowerArm', f(W))
        for n, (dz, ln) in FING.items():
            b = finger(n); p = L + 'Hand'
            for seg, q in zip(('Proximal', 'Intermediate', 'Distal'), b): B[L + n + seg] = (p, f(q)); p = L + n + seg
        p = L + 'Hand'
        for seg, q in zip(('Metacarpal', 'Proximal', 'Distal'), thumb()): B[L + 'Thumb' + seg] = (p, f(q)); p = L + 'Thumb' + seg
        B[L + 'UpperLeg'] = ('Hips', f((0.070, 0.905, 0.0))); B[L + 'LowerLeg'] = (L + 'UpperLeg', f((0.080, 0.520, 0.004)))
        B[L + 'Foot'] = (L + 'LowerLeg', f((0.086, 0.125, -0.022))); B[L + 'Toes'] = (L + 'Foot', f((0.090, 0.040, 0.075)))
    return B
def finger(n):
    dz, ln = FING[n]; o = W + HD * 0.066 + np.array([0, 0, dz])
    d = nrm(HD + np.array([-0.05, 0, dz * 4.0])); return [o, o + d * ln * 0.42, o + d * ln * 0.72, o + d * ln]
def thumb():
    o = W + HD * 0.014 + np.array([-0.004, 0, 0.018]); d = nrm(np.array([-0.22, -0.80, 0.62]))
    return [o, o + d * 0.028, o + d * 0.056, o + d * 0.080]

def ang(d): return np.arctan2(-d[1], d[0])          # angle below horizontal
A_UP, A_LO = ang(E - S), ang(W - E)

def unpose_mats():
    """4x4 design->T per bone (left+right); everything not listed is identity"""
    M = {}
    for s, L in ((1, 'Left'), (-1, 'Right')):
        m = np.array([s, 1, 1.0]); Sh, El = S * m, E * m
        Ru, Rl = rot((0, 0, 1), s * A_UP), rot((0, 0, 1), s * A_LO)
        Mu = np.eye(4); Mu[:3, :3] = Ru; Mu[:3, 3] = Sh - Ru @ Sh
        ElT = Ru @ El + Mu[:3, 3]; Ml = np.eye(4); Ml[:3, :3] = Rl; Ml[:3, 3] = ElT - Rl @ El
        M[L + 'UpperArm'] = Mu
        for b in bones():
            if b.startswith(L) and (b[len(L):] in ('LowerArm', 'Hand') or any(b[len(L):].startswith(f) for f in ('Index', 'Middle', 'Ring', 'Little', 'Thumb'))): M[b] = Ml
    return M
UN = unpose_mats()

def unpose_points(P, bone):
    return P if bone not in UN else P @ UN[bone][:3, :3].T + UN[bone][:3, 3]

def unpose(m):
    """linear-blend un-skinning: posing the result back gives the modelled shape"""
    V = np.zeros_like(m.V); N = np.zeros_like(m.V); tot = sum(m.W.values()); mo = {k: np.zeros_like(m.V) for k in m.morphs}
    for b, w in m.W.items():
        w = (w / tot)[:, None]; R = UN[b][:3, :3] if b in UN else np.eye(3); t = UN[b][:3, 3] if b in UN else 0
        V += w * (m.V @ R.T + t); N += w * (m.N @ R.T)
        for k in mo: mo[k] += w * (m.morphs[k] @ R.T)
    m.V, m.N, m.morphs = V, nrm(N), mo; return m

def arm_weights(P, s=1, soft=0.05, torso=True):
    """weights for arm-following geometry from distance along the arm"""
    L = 'Left' if s > 0 else 'Right'; q = P * [s, 1, 1]
    du, dl = nrm(E - S), nrm(W - E); bis = nrm(du + dl)
    e = smooth(-soft, soft, (q - E) @ bis); h = smooth(-0.012, 0.012, (q - W) @ dl)
    w = {L + 'UpperArm': (1 - e), L + 'LowerArm': e * (1 - h), L + 'Hand': e * h}
    if torso:
        a = smooth(-0.035, 0.05, (q - S) @ nrm(du + np.array([0.9, 0, 0])))
        w = {k: v * a for k, v in w.items()}; sh = smooth(0.0, 0.10, q[:, 0]) * 0.6
        w[L + 'Shoulder'] = (1 - a) * sh; w['UpperChest'] = (1 - a) * (1 - sh)
    return w
def spine_weights(P):
    y = P[:, 1]; c = [('Hips', 0.945), ('Spine', 1.03), ('Chest', 1.115), ('UpperChest', 1.205), ('Neck', 1.325), ('Head', 1.392)]
    st = [smooth(y0 - 0.035 if n != 'Head' else y0 - 0.015, y0 + 0.035 if n != 'Head' else y0 + 0.02, y) for n, y0 in c[1:]]
    st = [np.ones(len(y))] + st + [np.zeros(len(y))]
    return {n: np.clip(st[i] - st[i + 1], 0, 1) for i, (n, _) in enumerate(c)}
def leg_weights(P, s=1):
    L = 'Left' if s > 0 else 'Right'; y = P[:, 1]
    k = smooth(0.565, 0.475, y); f = smooth(0.165, 0.115, y); h = smooth(0.83, 0.95, y)
    return {'Hips': h, L + 'UpperLeg': (1 - h) * (1 - k), L + 'LowerLeg': k * (1 - f), L + 'Foot': f}
