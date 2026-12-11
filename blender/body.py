"""Base body mesh (T-pose, Blender Z-up, character faces -Y) built with the
Skin modifier so the result is one connected quad mesh, then sculpted by
falloff displacements. Also exports the joint table used for the rig."""
import bpy, bmesh, math
from mathutils import Vector
from common import *

# ---- joint table (meters). x>0 = character's LEFT ----
J = {
    'hips': (0, 0, 0.905), 'spine': (0, 0, 1.0), 'chest': (0, 0, 1.12), 'upperChest': (0, 0, 1.22),
    'neck': (0, 0.008, 1.325), 'head': (0, 0.006, 1.41), 'headTop': (0, 0, 1.585),
    'shoulder': (0.03, 0.0, 1.30), 'upperArm': (0.135, 0.008, 1.30), 'lowerArm': (0.385, 0.012, 1.30),
    'hand': (0.605, 0.0, 1.30), 'handEnd': (0.68, 0.0, 1.30),
    'upperLeg': (0.082, 0.0, 0.875), 'lowerLeg': (0.092, -0.012, 0.475), 'foot': (0.098, 0.012, 0.085),
    'toes': (0.102, -0.09, 0.025), 'toesEnd': (0.104, -0.14, 0.02),
}

# Proportion remap measured against the reference front view: higher waist and
# longer legs (old z -> new z, piecewise linear; identity above the shoulders), and
# legs/hips drawn slightly towards the centre line.  Applied to every mesh and joint
# after the parts are built, so all fitting/collision done earlier stays valid
# (it is one smooth bijection of space).
BODY_ZMAP = [(0.0, 0.0), (0.2, 0.2), (0.287, 0.275), (0.334, 0.35), (0.661, 0.745), (0.734, 0.82),
             (0.941, 1.03), (1.092, 1.13), (1.30, 1.30)]
BODY_LEG_IN = 0.0095

BODY_SHOULDER_IN = 0.018     # narrower shoulders (reference: slim, sloping shoulders)

def _smooth(t):
    t = min(1.0, max(0.0, t)); return t * t * (3 - 2 * t)

def body_xf_point(p):
    p = _shoulder_xf(p)
    z = p.z
    if z >= BODY_ZMAP[-1][0]: return Vector(p)
    for (a0, b0), (a1, b1) in zip(BODY_ZMAP, BODY_ZMAP[1:]):
        if z <= a1:
            nz = b0 + (b1 - b0) * (z - a0) / (a1 - a0); break
    w = min(1.0, max(0.0, (0.95 - z) / 0.17))
    w = w * w * (3 - 2 * w)
    x = p.x - BODY_LEG_IN * w * math.tanh(p.x / 0.03)
    return Vector((x, p.y, nz))

def _shoulder_xf(p):
    # band around the shoulders/arms (z 1.12..1.46); only outside the neck/face (|x| > 0.08)
    wz = _smooth((p.z - 1.1) / 0.1) * (1 - _smooth((p.z - 1.4) / 0.06))
    if wz == 0: return Vector(p)
    wx = _smooth((abs(p.x) - 0.08) / 0.08)
    return Vector((p.x - math.copysign(BODY_SHOULDER_IN * wz * wx, p.x), p.y, p.z))

def apply_body_xf(objs):
    for o in objs:
        me = o.data
        mw = o.matrix_world.copy(); mi = mw.inverted()
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                for d in kb.data: d.co = mi @ body_xf_point(mw @ d.co)
            for v, d in zip(me.vertices, me.shape_keys.key_blocks[0].data): v.co = d.co
        else:
            for v in me.vertices: v.co = mi @ body_xf_point(mw @ v.co)
        me.update()

def L(name, side=1):
    x, y, z = J[name]
    return Vector((x * side, y, z))

def build_body():
    verts, edges, radii = [], [], []
    def V(p, r):
        verts.append(Vector(p)); radii.append(r); return len(verts) - 1
    # torso chain (radius = (x, y))
    pelvis = V((0, 0.0, 0.9), (0.135, 0.095))
    waist = V((0, 0.0, 1.02), (0.098, 0.072))
    ribs = V((0, 0.0, 1.12), (0.118, 0.082))
    chest = V((0, 0.0, 1.21), (0.128, 0.083))
    shtop = V((0, 0.01, 1.285), (0.1, 0.068))
    neck = V((0, 0.012, 1.34), (0.03, 0.03))
    neckT = V((0, 0.008, 1.43), (0.028, 0.028))
    edges += [(pelvis, waist), (waist, ribs), (ribs, chest), (chest, shtop), (shtop, neck), (neck, neckT)]
    for s in (1, -1):
        cl = V((0.085 * s, 0.01, 1.295), (0.05, 0.045))
        sh = V((0.15 * s, 0.01, 1.295), (0.045, 0.043))
        ua = V((0.26 * s, 0.01, 1.298), (0.036, 0.036))
        el = V((0.385 * s, 0.012, 1.3), (0.028, 0.03))
        fa = V((0.47 * s, 0.01, 1.3), (0.029, 0.027))
        wr = V((0.595 * s, 0.0, 1.3), (0.02, 0.016))
        pa = V((0.64 * s, 0.0, 1.3), (0.032, 0.012))
        edges += [(shtop, cl), (cl, sh), (sh, ua), (ua, el), (el, fa), (fa, wr), (wr, pa)]
        # fingers
        for k, (dy, ln) in enumerate([(-0.022, 0.068), (-0.007, 0.075), (0.008, 0.07), (0.022, 0.058)]):
            b = V((0.665 * s, dy * 0.9, 1.3), (0.0065, 0.006))
            m = V(((0.665 + ln * 0.5) * s, dy * 1.05, 1.298), (0.006, 0.0055))
            t = V(((0.665 + ln) * s, dy * 1.1, 1.294), (0.0045, 0.0045))
            edges += [(pa, b), (b, m), (m, t)]
        tb = V((0.625 * s, -0.022, 1.296), (0.009, 0.009))
        tm = V((0.655 * s, -0.045, 1.29), (0.007, 0.007))
        tt = V((0.678 * s, -0.058, 1.288), (0.0055, 0.0055))
        edges += [(wr, tb), (tb, tm), (tm, tt)]
        # legs
        hp = V((0.075 * s, 0.0, 0.83), (0.075, 0.078))
        # leg profile measured on the reference front view: thigh -> slim knee ->
        # calf bulge just below the knee -> slender lower leg and ankle
        th = V((0.088 * s, -0.004, 0.68), (0.064, 0.065))
        kn = V((0.093 * s, -0.012, 0.48), (0.026, 0.032))
        cf = V((0.095 * s, 0.006, 0.4), (0.043, 0.046))
        lw = V((0.097 * s, 0.008, 0.28), (0.02, 0.025))
        an = V((0.098 * s, 0.012, 0.09), (0.021, 0.023))
        ft = V((0.1 * s, -0.03, 0.04), (0.035, 0.03))
        to = V((0.103 * s, -0.12, 0.022), (0.03, 0.016))
        edges += [(pelvis, hp), (hp, th), (th, kn), (kn, cf), (cf, lw), (lw, an), (an, ft), (ft, to)]
    obj = mesh_obj('Body', verts, edges=edges)
    obj.modifiers.new('skin', 'SKIN')
    sv = obj.data.skin_vertices[0].data
    for i, r in enumerate(radii):
        sv[i].radius = r
    sv[pelvis].use_root = True
    sub = obj.modifiers.new('sub', 'SUBSURF'); sub.levels = 2
    apply_mods(obj)
    dec = obj.modifiers.new('dec', 'DECIMATE'); dec.ratio = 0.40; dec.use_symmetry = True; dec.symmetry_axis = 'X'
    apply_mods(obj)
    sculpt(obj)
    smooth(obj)
    return obj

def gauss(p, c, r):
    return math.exp(-((p - c).length_squared) / (r * r))

def sculpt(obj):
    me = obj.data
    for v in me.vertices:
        p = v.co.copy()
        d = Vector()
        # bust
        for s in (1, -1):
            c = Vector((0.058 * s, -0.06, 1.19))
            w = gauss(p, c, 0.06)
            if p.y < -0.02:
                d += Vector((0.01 * s, -0.045, -0.006)) * w
        # butt
        for s in (1, -1):
            w = gauss(p, Vector((0.06 * s, 0.07, 0.86)), 0.07)
            if p.y > 0.02: d += Vector((0, 0.03, 0)) * w
        # flatten belly slightly / shape waist
        w = gauss(p, Vector((0, -0.06, 1.0)), 0.06)
        d += Vector((0, 0.008, 0)) * w
        # shoulder blades / back flat
        # thigh inner fullness
        for s in (1, -1):
            w = gauss(p, Vector((0.05 * s, 0.0, 0.76)), 0.06)
            d += Vector((-0.006 * s, 0, 0)) * w
            # calf bulge back
            w = gauss(p, Vector((0.096 * s, 0.035, 0.36)), 0.06)
            d += Vector((0, 0.012, 0)) * w
        v.co = p + d
    me.update()
