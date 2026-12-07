"""Cap (original star emblem), neck headphones, chunky sneakers."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
from common import *
from head import HC, make_image
from clothes import solidify, box

def grid_mesh(name, fn, nu, nv, uvfn=None, closed_u=False):
    V, F, UV = [], [], []
    for i in range(nu + 1):
        for j in range(nv + 1):
            V.append(fn(i / nu, j / nv)); UV.append(uvfn(i / nu, j / nv) if uvfn else (i / nu, j / nv))
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j; b = a + 1; c = a + nv + 1; d = c + 1
            F.append((a, c, d, b))
    o = mesh_obj(name, V, F)
    uv = o.data.uv_layers.new(name='UVMap')
    for l in o.data.loops: uv.data[l.index].uv = UV[l.vertex_index]
    smooth(o)
    if closed_u:
        select_only(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.object.mode_set(mode='OBJECT')
    return o

def poly_mask(S, pts):
    from PIL import Image, ImageDraw
    im = Image.new('L', (S, S), 0)
    ImageDraw.Draw(im).polygon([(x * S, (1 - y) * S) for x, y in pts], fill=255)
    return np.array(im) > 127

# ---------------- cap ----------------
CAP_A, CAP_B, CAP_TOP = 0.102, 0.111, 0.11   # snug fit (reference: cap ~11% of height wide)

def cap_rim_z(th):
    return 0.015 + 0.037 * math.cos(th)   # worn high at the front (forehead/bangs show), low at the back

def cap_point(th, e):
    zr = cap_rim_z(th)
    ce = math.cos(e)
    return HC + Vector((math.sin(th) * CAP_A * ce, -math.cos(th) * CAP_B * ce + 0.004, zr + (CAP_TOP - zr) * math.sin(e)))

def cap_image():
    S = 1024
    img = np.zeros((S, S, 3)); img[:] = [0.1, 0.095, 0.125]
    rng = np.random.default_rng(9); img *= (0.93 + 0.07 * rng.random((S, S)))[..., None]
    yy, xx = np.mgrid[0:S, 0:S]; u = xx / S; v = 1 - yy / S   # u = theta/2pi (0 = front), v = elevation
    # panel seams (6 panels, one seam at the front centre like a real 6-panel cap)
    for k in range(6):
        c = (k / 6 + 1 / 12) % 1
        d = np.minimum(np.abs(u - c), 1 - np.abs(u - c))
        img[(d < 0.0025) & (v < 0.97)] *= 0.55
        img[(np.abs(d - 0.006) < 0.0012) & ((yy % 8) < 4)] = [0.32, 0.3, 0.36]
        # eyelets
        ey = (np.abs(d - 1 / 12) < 0.012) & (np.abs(v - 0.72) < 0.012)
        img[ey] = [0.04, 0.04, 0.05]
    # rim stitching
    img[(np.abs(v - 0.06) < 0.003) & ((xx % 8) < 4)] = [0.32, 0.3, 0.36]
    # original emblem: a slanted 5-point star with a crescent, front panel
    star = []
    cx, cy = 0.0, 0.36
    for k in range(10):
        r = 0.055 if k % 2 == 0 else 0.022
        a = math.pi / 2 + k * math.pi / 5 + 0.15
        star.append((cx + math.cos(a) * r * 0.55, cy + math.sin(a) * r))
    for sh in (0, 1):  # draw around u=0 and u=1 (wrap)
        pts = [((x + sh) % 1 if sh else (x + 1) % 1 if x < 0 else x, y) for x, y in star]
        pts = [(x + sh * 1.0, y) for x, y in star] if sh else [(x, y) for x, y in star]
        m = poly_mask(S, [((x) % 1 if not sh else x - 0 + 1, y) for x, y in star]) if False else None
    # simpler: draw star centred at u=0 by drawing it twice (u and u+1)
    for off in (0.0, 1.0):
        m = poly_mask(S, [(x + off, y) for x, y in star])
        img[m] = [0.95, 0.94, 0.98]
    # crescent accent
    d1 = np.sqrt(((np.minimum(u, 1 - u)) / 0.55) ** 2 * 0 + ((np.where(u > 0.5, u - 1, u)) / 0.55 - 0.0) ** 2 + (v - 0.36) ** 2 * 0)
    return make_image('cap_tex', np.clip(img, 0, 1))

def build_cap():
    mt = material('cap', 0xffffff, 0.8, image=cap_image())
    crown = grid_mesh('CapCrown', lambda i, j: cap_point(2 * math.pi * i, (math.pi / 2) * 0.96 * j), 40, 12,
                      uvfn=lambda i, j: (i, j), closed_u=False)
    set_mat(crown, mt)
    crown.data.materials.append(material('cap_inner', 0x15131a, 0.9))
    solidify(crown, 0.004, offset=-1, mat_offset=1, rim=1)
    # brim
    T = 1.15
    def brim_fn(i, w):
        th = -T + 2 * T * i
        base = cap_point(th, 0.0)
        L = 0.08 * max(0.0, math.cos(th / T * math.pi / 2)) ** 0.55 + 0.002
        fwd = Vector((math.sin(th) * 0.35, -1, 0)).normalized()
        p = base + fwd * (L * w)
        p.z -= 0.012 * w * L / 0.088 + 0.03 * (th / T) ** 2 * w * (L / 0.088)
        return p
    brim = grid_mesh('CapBrim', brim_fn, 28, 5)
    set_mat(brim, material('cap_brim', 0x17151c, 0.75))
    brim.data.materials.append(material('cap_brim_under', 0x231f2b, 0.8))
    solidify(brim, 0.006, offset=0, mat_offset=1, rim=0)
    # brim stitch lines (thin raised rings)
    btn = bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.011, location=HC + Vector((0, 0.004, CAP_TOP + 0.001)))
    b = bpy.context.active_object; b.name = 'CapButton'; b.scale = (1, 1, 0.45); set_mat(b, mt); smooth(b)
    select_only(b); bpy.ops.object.transform_apply(scale=True)
    # side pins + ring (street detail)
    metal = material('metal', 0xc4c4cf, 0.3, 0.9)
    p = cap_point(math.pi / 2 - 0.5, 0.3)
    bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=6, major_radius=0.009, minor_radius=0.0016, location=p, rotation=(math.pi / 2, 0, math.pi / 2 - 0.5 + math.pi / 2))
    r = bpy.context.active_object; r.name = 'CapRing'; set_mat(r, metal)
    pins = []
    for k in range(2):
        q = cap_point(math.pi / 2 - 0.25 - 0.12 * k, 0.18 + 0.1 * k)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.0016, depth=0.022, location=q, rotation=(0.3, math.pi / 2 - 0.2, 0))
        pn = bpy.context.active_object; pn.name = f'CapPin{k}'; set_mat(pn, metal); pins.append(pn)
    return [crown, brim, b, r] + pins

# ---------------- headphones ----------------
def build_headphones():
    blk = material('phones_black', 0x18161d, 0.45)
    soft = material('phones_pad', 0x2a2731, 0.9)
    pur = material('phones_purple', 0x7a4fd8, 0.35, 0.2)
    out = []
    # neck band: arc behind the neck
    def band(i, j):
        ang = -0.12 * math.pi + 1.24 * math.pi * i   # behind the neck, open at the front
        a = ang
        r = 0.083
        c = Vector((math.cos(ang) * r, 0.012 + math.sin(ang) * r * 0.95, 1.292 + 0.03 * math.sin(ang) * 0.0 - 0.012 * math.cos(2 * a)))
        k = 2 * math.pi * j
        return c + Vector((0, 0, math.cos(k) * 0.009)) + Vector((math.cos(ang), math.sin(ang), 0)) * math.sin(k) * 0.006
    out.append(grid_mesh('PhonesBand', band, 48, 10))
    set_mat(out[-1], blk)
    for s in (1, -1):
        c = Vector((0.092 * s, -0.022, 1.272))
        n = Vector((0.9 * s, -0.45, 0.05)).normalized()     # cup faces outward-forward
        rot = Vector((0, 0, 1)).rotation_difference(n).to_euler()
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.042, depth=0.032, location=c + n * 0.006, rotation=rot)
        shell = bpy.context.active_object; shell.name = 'PhonesCup'
        b = shell.modifiers.new('bev', 'BEVEL'); b.width = 0.008; b.segments = 4; apply_mods(shell); set_mat(shell, blk); smooth(shell)
        bpy.ops.mesh.primitive_torus_add(major_segments=24, minor_segments=6, major_radius=0.03, minor_radius=0.0055, location=c + n * 0.022, rotation=rot)
        ring = bpy.context.active_object; ring.name = 'PhonesRing'; set_mat(ring, pur); smooth(ring)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.024, depth=0.004, location=c + n * 0.022, rotation=rot)
        plate = bpy.context.active_object; plate.name = 'PhonesPlate'; set_mat(plate, pur); smooth(plate)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.009, depth=0.006, location=c + n * 0.024, rotation=rot)
        dot = bpy.context.active_object; dot.name = 'PhonesHub'; set_mat(dot, blk)
        bpy.ops.mesh.primitive_torus_add(major_segments=28, minor_segments=8, major_radius=0.034, minor_radius=0.009, location=c - n * 0.012, rotation=rot)
        pad = bpy.context.active_object; pad.name = 'PhonesPad'; set_mat(pad, soft); smooth(pad)
        # yoke connecting cup to band
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.004, depth=0.05, location=c + Vector((0.015 * s, 0.03, 0.0)), rotation=(math.pi / 2, 0, 0.5 * s))
        yk = bpy.context.active_object; yk.name = 'PhonesYoke'; set_mat(yk, blk)
        out += [shell, ring, plate, dot, pad, yk]
    return out

# ---------------- sneakers ----------------
def sneaker_image():
    """black high-top with white toe cap / side panels / heel, purple only as accents
    (reference sheet colour balance)."""
    S = 1024
    img = np.zeros((S, S, 3)); img[:] = [0.1, 0.095, 0.12]
    yy, xx = np.mgrid[0:S, 0:S]; u = xx / S; v = 1 - yy / S   # u: around (0 inner .. 1 outer via top), v: heel(0)->toe(1)
    white = [0.94, 0.93, 0.96]; purple = [0.48, 0.31, 0.85]; grey = [0.55, 0.53, 0.6]; dark = [0.18, 0.17, 0.22]
    side = np.minimum(u, 1 - u)          # 0 at sole edge, 0.5 on top centreline
    img[(v > 0.74)] = white                                         # toe cap
    img[(v > 0.72) & (v < 0.745)] = grey
    img[(side < 0.1) & (v > 0.16) & (v < 0.72)] = white             # low side panels
    img[(side < 0.115) & (side > 0.1) & (v > 0.18) & (v < 0.7)] = grey
    zz = (np.abs(((v * 12) % 1) - 0.5) * 0.12 + 0.19)               # zig-zag overlay (original pattern)
    img[(side < zz) & (side > zz - 0.02) & (v > 0.22) & (v < 0.66)] = white
    img[(v < 0.16) & (side < 0.14)] = white                          # heel counter (low)
    wedge = (side < 0.08 + (v - 0.42) * 0.9) & (v > 0.42) & (v < 0.72) & (side < 0.36)
    img[wedge] = white                                                # big white forefoot overlay
    sw = np.abs(side - (0.05 + (v - 0.2) * 0.55)) < 0.022              # black diagonal swoosh
    img[sw & (v > 0.22) & (v < 0.62)] = [0.07, 0.065, 0.09]
    img[(v < 0.3) & (side < 0.2) & (side > 0.16 + (0.3 - v) * 0.2)] = white   # heel wing
    img[(v < 0.05) & (side > 0.3)] = purple                          # collar accent
    img[(np.abs(v - 0.3) < 0.03) & (np.abs(side - 0.27) < 0.035)] = purple   # small side badge
    img[(side > 0.44) & (v > 0.35) & (v < 0.74)] = dark              # lace zone
    for k in range(7):
        vc = 0.37 + k * 0.05
        img[(np.abs(v - vc) < 0.008) & (side > 0.41)] = white          # laces
    return make_image('sneaker_tex', np.clip(img, 0, 1))

def sole_image():
    """side wall of the chunky sole: white with a dark tread strip, a wavy
    accent line and moulded pockets (original pattern)."""
    W, H = 512, 128
    img = np.zeros((H, W, 3)); img[:] = [0.95, 0.94, 0.97]
    yy, xx = np.mgrid[0:H, 0:W]; u = xx / W; v = 1 - yy / H        # v: 0 bottom .. 1 top (z/0.07)
    img[v < 0.17] = [0.12, 0.11, 0.15]                                # tread
    img[(v >= 0.17) & (v < 0.2)] = [0.55, 0.53, 0.6]
    wave = 0.42 + 0.09 * np.sin(u * 2 * np.pi * 6)
    img[np.abs(v - wave) < 0.035] = [0.16, 0.15, 0.2]                 # wavy accent
    pk = (((u * 14) % 1 - 0.5) ** 2 / 0.09 + (v - 0.62) ** 2 / 0.006) < 1   # pockets above the wave
    img[pk & (v > wave + 0.06)] = [0.78, 0.76, 0.84]
    img[(v > 0.86) & (v < 0.9)] = [0.7, 0.68, 0.76]                   # top welt line
    return make_image('sole_tex', np.clip(img, 0, 1))

def _bar(name, p, q, w, h, mat):
    d = (q - p); L = d.length; d.normalize()
    up = Vector((0, 0, 1)); sd = d.cross(up).normalized(); up = sd.cross(d).normalized()
    V = []
    for e in (p, q):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(e + sd * (a * w / 2) + up * (b * h / 2))
    F = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    o = mesh_obj(name, V, F); set_mat(o, mat)
    uv = o.data.uv_layers.new(name='UVMap')
    return o

def build_sneaker(side, ankle):
    sx = 1 if side > 0 else -1
    ax, ay = ankle.x, ankle.y
    heel, toe = ay + 0.075, ay - 0.185
    mt = bpy.data.materials.get('sneaker_upper') or material('sneaker_upper', 0xffffff, 0.7, image=sneaker_image())
    def width(t):  # t 0 heel -> 1 toe; rounded toe
        w = 0.036 + 0.016 * math.sin(math.pi * min(1, t * 1.25)) ** 0.7
        if t > 0.78: w *= math.sqrt(max(0.0, 1 - 0.8 * ((t - 0.78) / 0.22) ** 2))
        return w
    def height(t):
        return np.interp(t, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 1.0], [0.15, 0.17, 0.155, 0.12, 0.085, 0.07, 0.055])
    def upper(i, j):
        t = i; y = heel + (toe - heel) * t
        a = math.pi * j                        # 0 = inner edge, pi = outer edge, over the top
        w = width(t) * (1.0 if t > 0.03 else 0.8)
        h = height(t) - 0.045
        x = -math.cos(a) * w
        z = 0.045 + math.sin(a) ** 0.8 * h
        bulge = 1 + 0.06 * math.sin(a)
        return Vector((ax + 0.004 * sx + x * bulge * sx * -1 if False else ax + 0.004 * sx + x * bulge, y, z))
    up = grid_mesh('SneakerUpper', upper, 24, 16, uvfn=lambda i, j: (j, i))
    set_mat(up, mt)
    up.data.materials.append(material('sneaker_lining', 0x2a2731, 0.9))
    solidify(up, 0.004, offset=-1, mat_offset=1, rim=1)
    # chunky sole: rounded outline extruded
    pts = []
    n = 48
    for k in range(n):
        a = 2 * math.pi * k / n
        t = 0.5 - 0.5 * math.cos(a)            # heel->toe
        w = width(t) + 0.011 + 0.004 * math.exp(-(t / 0.15) ** 2)    # flared heel
        pts.append((ax + 0.004 * sx + math.sin(a) * w, heel + 0.004 + (toe - heel - 0.012) * t + 0.006, t))
    top_z = lambda t: 0.05 + 0.016 * max(0.0, 1 - t / 0.45) ** 1.5    # chunky raised heel
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, 0.004)) for x, y, _ in pts]
    f = bm.faces.new(vs)
    top = f
    for k, zl in enumerate((0.013, 0.032, None)):
        r = bmesh.ops.extrude_face_region(bm, geom=[top])
        nv = [e for e in r['geom'] if isinstance(e, bmesh.types.BMVert)]
        for vv in nv:
            tt = (heel + 0.01 - vv.co.y) / (heel - toe)
            vv.co.z = zl if zl is not None else top_z(min(1, max(0, tt)))
        top = [e for e in r['geom'] if isinstance(e, bmesh.types.BMFace)][0]
    bmesh.ops.delete(bm, geom=[fc for fc in bm.faces if abs(fc.normal.z) > 0.9 and 0.005 < fc.calc_center_median().z < 0.045], context='FACES_ONLY')
    uvl = bm.loops.layers.uv.new('UVMap')
    cx = ax + 0.004 * sx
    for fc in bm.faces:
        flat = abs(fc.normal.z) > 0.7
        fside = (fc.calc_center_median().x - cx) * sx >= 0     # per face: no stretched seam faces
        for lp in fc.loops:
            co = lp.vert.co
            tt = min(1, max(0, (heel - co.y) / (heel - toe)))
            u = 0.5 * tt if fside else 1 - 0.5 * tt
            lp[uvl].uv = (u, 0.5 if flat else min(0.99, co.z / 0.07))
    me = bpy.data.meshes.new('Sole'); bm.to_mesh(me); bm.free()
    sole = link(bpy.data.objects.new('SneakerSole', me))
    bv = sole.modifiers.new('bev', 'BEVEL'); bv.width = 0.007; bv.segments = 2
    bv.limit_method = 'ANGLE'
    apply_mods(sole)
    ms = bpy.data.materials.get('sneaker_sole') or material('sneaker_sole', 0xffffff, 0.7, image=sole_image())
    set_mat(sole, ms)
    smooth(sole)
    # tongue + pull tab
    tg = box('SneakerTongue', (0.044, 0.014, 0.075), (ax + 0.004 * sx, ay - 0.03, 0.17), material('sneaker_black', 0x1d1b24, 0.8), rot=(-0.3, 0, 0), bevel=0.007)
    # 3D laces criss-crossing the throat
    lm = material('lace_white', 0xf1eff6, 0.8)
    laces = []
    for k in range(5):
        t0 = 0.36 + k * 0.07; t1 = t0 + 0.06
        for a0, a1 in ((0.36, 0.64), (0.64, 0.36)):
            p = upper(t0, a0); q = upper(t1, a1)
            lift = Vector((0, 0, 0.004))
            laces.append(_bar('SneakerLace', p + lift, q + lift, 0.007, 0.003, lm))
    tab = box('SneakerHeelTab', (0.022, 0.008, 0.04), (ax + 0.004 * sx, heel + 0.004, 0.165), material('purple', 0x7a4fd8, 0.6), rot=(0.2, 0, 0), bevel=0.003)
    # toe spring: the front of the shoe curves up (reads as a sneaker, not a box)
    for o in [up, sole, tg] + laces:
        for vv in o.data.vertices:
            p = o.matrix_world @ vv.co
            tt = (heel - p.y) / (heel - toe)
            if tt > 0.72:
                vv.co.z += 0.018 * ((tt - 0.72) / 0.28) ** 2
        o.data.update()
    return [up, sole, tg, tab] + laces


def tuck_hair_under_cap(hair_obj, margin=0.006):
    """pull hair vertices that poke through the crown back inside it (radial
    scaling from the rim centre, so nothing collapses onto the axis)"""
    for v in hair_obj.data.vertices:
        d = v.co - HC
        th = math.atan2(d.x, -(d.y - 0.004))
        zr = cap_rim_z(th)
        if d.z <= zr:
            # just below the rim: let the hair flare out gradually instead of
            # jutting out sideways like a shelf
            k = (zr - d.z) / 0.06
            if k < 1 and d.y < 0:
                ex, ey = d.x, d.y - 0.004
                rh = math.sqrt((ex / CAP_A) ** 2 + (ey / CAP_B) ** 2)
                lim = 0.97 + 0.3 * k
                if rh > lim:
                    nr = lim + (rh - lim) * 0.55 if k > 0.5 else lim   # hard right under the rim (brim dips at the sides)
                    v.co = HC + Vector((ex * nr / rh, ey * nr / rh + 0.004, d.z))
            continue
        ex, ey, ez = d.x, d.y - 0.004, d.z - zr
        rho = math.sqrt((ex / (CAP_A - margin)) ** 2 + (ey / (CAP_B - margin)) ** 2 + (ez / (CAP_TOP - zr - margin)) ** 2)
        if rho > 1:
            v.co = HC + Vector((ex / rho, ey / rho + 0.004, zr + ez / rho))
    hair_obj.data.update()
