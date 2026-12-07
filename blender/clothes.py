"""Clothing: crop top, shorts, socks (derived from body surface), oversized
jacket (skin-modifier shell, cut open, solidified with purple lining)."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
from common import *
from head import make_image

P = dict(black=0x1d1b24, blackSoft=0x34303d, purple=0x7a4fd8, lavender=0xc8b8f2, white=0xf1eff6, grey=0xa19eae, silver=0xc4c4cf)

def mats():
    return dict(
        black=material('jacket_black', P['black'], 0.85),
        rib=material('rib_black', P['blackSoft'], 0.95),
        purple=material('purple', P['purple'], 0.6),
        lining=material('jacket_lining', P['purple'], 0.8),
        white=material('white_fabric', P['white'], 0.85),
        grey=material('grey_fabric', P['grey'], 0.85),
        silver=material('metal', P['silver'], 0.3, 0.9),
        lavender=material('lavender', P['lavender'], 0.8),
    )

def region_copy(body, name, keep, inflate, extra=None):
    o = body.copy(); o.data = body.data.copy(); o.name = name
    bpy.context.scene.collection.objects.link(o)
    o.modifiers.clear()
    bm = bmesh.new(); bm.from_mesh(o.data)
    bm.normal_update()
    dele = [f for f in bm.faces if not keep(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=dele, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    for v in bm.verts:
        off = inflate(v.co) if callable(inflate) else inflate
        v.co += v.normal * off
        if extra: v.co = extra(v.co)
    bm.to_mesh(o.data); bm.free()
    smooth(o)
    return o

def solidify(o, th, offset=-1, mat_offset=0, rim=None):
    m = o.modifiers.new('solid', 'SOLIDIFY'); m.thickness = th; m.offset = offset
    m.material_offset = mat_offset; m.use_even_offset = True
    if rim is not None: m.material_offset_rim = rim
    apply_mods(o)

def planar_uv(o, fn):
    uv = o.data.uv_layers.new(name='UVMap') if not o.data.uv_layers else o.data.uv_layers[0]
    for loop in o.data.loops:
        uv.data[loop.index].uv = fn(o.data.vertices[loop.vertex_index].co)

# ---------------- crop top ----------------
def top_image():
    S = 512
    img = np.ones((S, S, 3)) * np.array([0.95, 0.94, 0.97])
    yy, xx = np.mgrid[0:S, 0:S]
    u = xx / S * 2 - 1; v = 1 - yy / S * 2   # front plane: u=x/0.16, v=(z-1.17)/0.1
    # gothic winged emblem (original design)
    def poly_mask(pts):
        from PIL import Image, ImageDraw
        im = Image.new('L', (S, S), 0)
        ImageDraw.Draw(im).polygon([((x + 1) / 2 * S, (1 - y) / 2 * S) for x, y in pts], fill=255)
        return np.array(im) > 127
    wing = []
    for s in (1, -1):
        wing.append([(0.0, 0.15), (0.12 * s, 0.05), (0.42 * s, 0.3), (0.62 * s, 0.22), (0.36 * s, 0.05), (0.55 * s, -0.05), (0.3 * s, -0.08), (0.42 * s, -0.25), (0.12 * s, -0.12), (0, -0.4)])
    m = np.zeros((S, S), bool)
    for w in wing: m |= poly_mask(w)
    d = np.sqrt(u ** 2 + (v + 0.02) ** 2)
    ring = (np.abs(d - 0.17) < 0.02)
    img[m] = [0.12, 0.11, 0.15]
    img[ring] = [0.12, 0.11, 0.15]
    img[(d < 0.08)] = [0.95, 0.94, 0.97]
    # distressed speckle
    rng = np.random.default_rng(3)
    sp = rng.random((S, S)) < 0.04
    img[sp & m] = [0.6, 0.58, 0.66]
    return make_image('top_print', np.clip(img, 0, 1))

def build_top(body, M):
    def keep(c):
        if abs(c.x) > 0.16: return False
        if 1.105 < c.z < 1.255: return True
        # tank straps / neckline: front & back panels up to the shoulders
        if 1.255 <= c.z < 1.31:
            return abs(c.x) < 0.105 and (abs(c.x) > 0.06 or (c.z < 1.27 and abs(c.y) > 0.04) or c.y > 0)
        return False
    o = region_copy(body, 'CropTop', keep, 0.0035)
    solidify(o, 0.003, offset=1)
    mt = material('top_white', 0xffffff, 0.85, image=top_image())
    set_mat(o, mt)
    planar_uv(o, lambda co: ((co.x / 0.16 + 1) / 2, ((co.z - 1.17) / 0.1 + 1) / 2) if co.y < 0 else (0.02, 0.98))
    return o

# ---------------- shorts ----------------
def build_shorts(body, M):
    def keep(c):
        return 0.745 < c.z < 0.985 and abs(c.x) < 0.2
    def infl(co):
        base = 0.006
        if co.z < 0.86:  # flare the legs
            base += (0.86 - co.z) * 0.14
        return base
    o = region_copy(body, 'Shorts', keep, infl)
    solidify(o, 0.004, offset=1)
    set_mat(o, M['black'])
    # belt loop band
    return o

def ring_mesh(name, center, rx, ry, h, th, mat, seg=48):
    verts, faces = [], []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for (dz, dr) in ((-h / 2, 0), (h / 2, 0), (h / 2, th), (-h / 2, th)):
            verts.append((center[0] + math.sin(a) * (rx + dr), center[1] - math.cos(a) * (ry + dr), center[2] + dz))
    for i in range(seg):
        j = (i + 1) % seg
        for k in range(4):
            faces.append((i * 4 + k, i * 4 + (k + 1) % 4, j * 4 + (k + 1) % 4, j * 4 + k))
    o = mesh_obj(name, verts, faces); set_mat(o, mat)
    return o

def box(name, size, loc, mat, rot=(0, 0, 0), bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object; o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        b = o.modifiers.new('bev', 'BEVEL'); b.width = bevel; b.segments = 2
        apply_mods(o)
    set_mat(o, mat)
    return o

def section_ry(body, z):
    """approximate body half-extents at height z (torso only)"""
    xs = [v.co for v in body.data.vertices if abs(v.co.z - z) < 0.025 and abs(v.co.x) < 0.2]
    return max(abs(c.x) for c in xs), max(-c.y for c in xs), max(c.y for c in xs)

def build_belt(body, M):
    hx, fy, by = section_ry(body, 0.965)
    belt = ring_mesh('Belt', (0, (by - fy) / 2, 0.965), hx + 0.01, (fy + by) / 2 + 0.01, 0.024, 0.005, M['rib'])
    buckle = box('Buckle', (0.036, 0.006, 0.03), (0, -fy - 0.018, 0.965), M['silver'], bevel=0.002)
    tongue = box('BeltTail', (0.022, 0.004, 0.15), (0.03, -fy - 0.02, 0.885), M['rib'], rot=(0.06, 0, 0.1), bevel=0.0015)
    tip = box('BeltTip', (0.022, 0.005, 0.012), (0.022, -fy - 0.026, 0.812), M['silver'], rot=(0.06, 0, 0.1))
    holes = [box(f'BeltHole{k}', (0.007, 0.006, 0.007), (0.03 - k * 0.003, -fy - 0.022, 0.93 - k * 0.03), M['silver'], rot=(0.06, 0, 0.1)) for k in range(4)]
    return [belt, buckle, tongue, tip] + holes

# ---------------- socks ----------------
def build_socks(body, M):
    # black crew socks, visible above the high-tops (reference: to ~0.26 m) with a ribbed top band
    o = region_copy(body, 'Socks', lambda c: c.z < 0.27 and abs(c.x) > 0.04, lambda co: 0.0018 + (0.0012 if co.z > 0.235 else 0))
    set_mat(o, M['black'])
    return o

def build_garter(body, M):
    x, z = 0.088, 0.66
    vs = [v.co for v in body.data.vertices if abs(v.co.z - z) < 0.008 and v.co.x > 0.02]
    cx = sum(c.x for c in vs) / len(vs); cy = sum(c.y for c in vs) / len(vs)
    rx = max(abs(c.x - cx) for c in vs); ry = max(abs(c.y - cy) for c in vs)
    g = ring_mesh('Garter', (cx, cy, z), rx + 0.002, ry + 0.002, 0.022, 0.004, M['black'])
    ring = bpy.data.objects.new('GarterRing', None)
    bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=6, major_radius=0.009, minor_radius=0.0018, location=(cx + rx * 0.75, cy - ry * 0.75, z + 0.0), rotation=(math.pi / 2, 0, -0.8))
    r = bpy.context.active_object; r.name = 'GarterRing'; set_mat(r, M['silver'])
    st = box('GarterStrap', (0.012, 0.003, 0.07), (cx + rx * 0.72, cy - ry * 0.78, z + 0.045), M['black'], rot=(0, 0, -0.8))
    return [g, r, st]

def build_bandage(body, M):
    # right shin (-x), front
    vs = [v for v in body.data.vertices if abs(v.co.z - 0.34) < 0.015 and -0.16 < v.co.x < -0.04]   # shin, as in the reference
    v = min(vs, key=lambda v: v.co.y)
    c = v.co + v.normal * 0.0025
    b = box('Bandage', (0.036, 0.003, 0.016), tuple(c), material('bandage', 0xe8c39e, 0.9), rot=(0, 0.35, 0), bevel=0.002)
    pad = box('BandagePad', (0.013, 0.003, 0.010), tuple(c + Vector((0, -0.0012, 0))), material('bandage_pad', 0xd6a882, 0.9), rot=(0, 0.35, 0))
    return [b, pad]

# ---------------- jacket ----------------
TH0 = 0.38          # half-angle of the front opening (rad)
ZC = 1.295          # sleeve axis height at the shoulder

def jacket_image():
    W = H = 1024
    img = np.zeros((H, W, 3)); img[:] = [0.105, 0.098, 0.13]
    rng = np.random.default_rng(5)
    img *= (0.94 + 0.06 * rng.random((H, W)))[..., None]       # fabric grain
    yy, xx = np.mgrid[0:H, 0:W]
    u = xx / W; v = 1 - yy / H
    white = np.array([0.93, 0.92, 0.96]); purple = np.array([0.48, 0.31, 0.85]); rib = np.array([0.17, 0.16, 0.2])
    def paint(mask, col): img[mask] = col
    # ---- body (u 0..0.5): u = angle from opening to opening, v = height
    B = u < 0.5; ub = u / 0.5
    hem = B & (v < 0.11)
    paint(hem, rib); img[hem & ((xx % 6) < 2)] *= 0.7
    paint(B & ((ub < 0.018) | (ub > 0.982)) & (v >= 0.11), purple)           # zipper tape
    for c in (0.12, 0.88):                                                    # front white panels
        paint(B & (np.abs(ub - c) < 0.016) & (v > 0.11) & (v < 0.8), white)
        paint(B & (np.abs(ub - c - (0.03 if c < 0.5 else -0.03)) < 0.004) & (v > 0.11) & (v < 0.75), purple)
    for c in (0.36, 0.64):                                                    # back side stripes
        paint(B & (np.abs(ub - c) < 0.012) & (v > 0.11), white)
    for c in (0.25, 0.75):                                                    # side seams
        img[B & (np.abs(ub - c) < 0.002)] *= 0.55
    st = B & (v > 0.11) & (np.abs(v - 0.115) < 0.002) & ((xx % 10) < 5)       # stitching above hem
    paint(st, [0.4, 0.38, 0.45])
    # ---- sleeves (u 0.5..1): u = angle around arm (0.5 bottom seam .. top at 0.75), v = along arm
    S = u >= 0.5; us = (u - 0.5) / 0.5            # phi = (us*2-1)*pi; front at us=0.75
    phi = (us * 2 - 1) * np.pi
    paint(S & (phi > 0.2) & (phi < 0.62) & (v < 0.88), white)
    paint(S & (phi > 0.7) & (phi < 0.78) & (v < 0.88), purple)
    paint(S & (phi > -0.5) & (phi < -0.42) & (v < 0.88), purple)
    cuff = S & (v > 0.9); paint(cuff, rib); img[cuff & ((xx % 6) < 2)] *= 0.7
    band = S & (np.abs(v - 0.62) < 0.022); paint(band, rib)
    img[S & (np.abs(v - 0.62) < 0.022) & (np.abs(phi - 1.3) < 0.18)] = [0.75, 0.75, 0.8]   # buckle plate
    img[S & (np.abs(v - 0.895) < 0.002) & ((xx % 10) < 5)] = [0.4, 0.38, 0.45]
    # soft fold shading baked into the sleeves
    img[S] *= (0.94 + 0.06 * np.sin(v[S] * 38))[..., None]
    # ---- painted creases (anime-style: dark fold line + light ridge beside it)
    def crease(x0, y0, x1, y1, w=3.0, k=0.45, hl=0.6):
        x0, x1 = x0 * W, x1 * W; y0, y1 = (1 - y0) * H, (1 - y1) * H
        pad = int(4 * w) + 2
        xa, xb = int(max(0, min(x0, x1) - pad)), int(min(W, max(x0, x1) + pad))
        ya, yb = int(max(0, min(y0, y1) - pad)), int(min(H, max(y0, y1) + pad))
        if xa >= xb or ya >= yb: return
        Y, X = np.mgrid[ya:yb, xa:xb].astype(float)
        dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy + 1e-9
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
        px, py = x0 + t * dx - X, y0 + t * dy - Y
        side = np.sign(px * dy - py * dx)
        d = np.sqrt(px * px + py * py)
        fade = np.sin(np.pi * t) ** 0.6                    # strokes taper at both ends
        dark = np.exp(-(d / w) ** 2) * fade * k
        light = np.exp(-((d - 2.2 * w) / (1.4 * w)) ** 2) * fade * hl * (side > 0)
        reg = img[ya:yb, xa:xb]
        reg *= (1 - dark)[..., None]
        reg += (np.array([0.36, 0.33, 0.47]) - reg) * light[..., None]
    cr = np.random.default_rng(17)
    # body: drape folds falling from the chest / shoulder blades to the hem
    for c in (0.07, 0.2, 0.3, 0.44, 0.56, 0.7, 0.8, 0.93):
        top = 0.55 + cr.uniform(-0.1, 0.12)
        crease(c * 0.5, top, (c + cr.uniform(-0.03, 0.03)) * 0.5, 0.13, w=2.6, k=0.38)
    # armpit folds pulling diagonally toward the sleeves
    for c, sgn in ((0.25, -1), (0.75, 1)):
        for k2 in range(3):
            crease(c * 0.5, 0.72 - k2 * 0.07, (c + sgn * 0.07) * 0.5, 0.9 - k2 * 0.05, w=2.4, k=0.4)
    # bunching just above the rib hem
    for c in np.linspace(0.03, 0.97, 22):
        crease(c * 0.5, 0.115, (c + cr.uniform(-0.012, 0.012)) * 0.5, 0.17 + cr.uniform(0, 0.04), w=1.8, k=0.35, hl=0.4)
    # sleeves: zig-zag accordion folds above the cuff and at the elbow
    for v0, v1, n in ((0.7, 0.89, 4), (0.4, 0.52, 2)):
        for r in range(n):
            vv = v0 + (v1 - v0) * (r + 0.5) / n
            for q in range(6):
                ua = 0.5 + 0.5 * q / 6; ub = 0.5 + 0.5 * (q + 1) / 6
                off = 0.012 * (1 if q % 2 else -1)
                crease(ua + 0.01, vv - off, ub - 0.01, vv + off, w=2.2, k=0.42)
    # shoulder pull folds (sleeve top, near the cap of the arm)
    for q in range(5):
        crease(0.5 + 0.1 * q + 0.03, 0.08, 0.5 + 0.1 * q + 0.06, 0.28, w=2.4, k=0.35)
    return make_image('jacket_tex', np.clip(img, 0, 1))

def _grid(verts, uvs, rows, cols, faces, flip=False):
    base = len(verts)
    return base

def build_jacket(M):
    V, F, UV = [], [], []
    # ---------- body shell ----------
    R, C = 22, 56
    prof = [(0.715, 0.192, 0.148), (0.765, 0.195, 0.150), (0.80, 0.205, 0.156), (0.86, 0.215, 0.163), (0.96, 0.218, 0.166),
            (1.06, 0.212, 0.162), (1.16, 0.2, 0.153), (1.27, 0.188, 0.146)]
    def rad(z):
        for (z0, a0, b0), (z1, a1, b1) in zip(prof, prof[1:]):
            if z <= z1:
                t = (z - z0) / (z1 - z0); return a0 + (a1 - a0) * t, b0 + (b1 - b0) * t
        return prof[-1][1:]
    def ztop(th):
        return 1.135 + 0.135 * (1 - math.cos(th)) / 2
    for i in range(R + 1):
        for j in range(C + 1):
            th = TH0 + (2 * math.pi - 2 * TH0) * j / C
            zt = ztop(th)
            z = 0.715 + (zt - 0.715) * i / R
            rx, ry = rad(z)
            fold = 1 + 0.018 * math.sin(th * 11 + z * 9) * (1.2 - (z - 0.71) * 1.5)
            V.append((math.sin(th) * rx * fold, 0.012 - math.cos(th) * ry * fold, z))
            UV.append((0.5 * j / C, (z - 0.70) / 0.6))
    for i in range(R):
        for j in range(C):
            a = i * (C + 1) + j; b = a + 1; c = a + C + 1; d = c + 1
            F.append((a, b, d, c))
    # ---------- sleeves ----------
    N, K = 34, 24
    for s in (1, -1):
        base = len(V)
        x0, x1 = 0.135, 0.618
        for i in range(N + 1):
            t = i / N
            x = x0 + (x1 - x0) * t
            zc = ZC - 0.028 * t ** 1.5
            r = np.interp(t, [0, 0.2, 0.5, 0.78, 0.88, 0.92, 1.0], [0.062, 0.086, 0.106, 0.108, 0.096, 0.062, 0.056])
            for k in range(K + 1):
                phi = -math.pi + 2 * math.pi * k / K            # 0 = top, +pi/2 = front
                fold = 1 + ((0.026 * math.sin(t * 38 + 1.6 * math.sin(phi * 2 + t * 5)) + 0.014 * math.sin(t * 71 + phi * 3)) * math.sin(math.pi * (t - 0.1) / 0.8) if 0.1 < t < 0.9 else 0)
                rr = r * fold
                dz = math.cos(phi) * rr - (0.014 * max(0.0, -math.cos(phi)) * math.sin(math.pi * min(t / 0.9, 1)))
                dy = -math.sin(phi) * rr
                V.append((x * s, 0.006 + dy, zc + dz))
                UV.append((0.5 + 0.5 * k / K, t))
        for i in range(N):
            for k in range(K):
                a = base + i * (K + 1) + k; b = a + 1; c = a + K + 1; d = c + 1
                F.append((a, c, d, b) if s > 0 else (a, b, d, c))
    o = mesh_obj('Jacket', V, F)
    uv = o.data.uv_layers.new(name='UVMap')
    for loop in o.data.loops:
        uv.data[loop.index].uv = UV[loop.vertex_index]
    o.data.materials.append(material('jacket_outer', 0xffffff, 0.85, image=jacket_image()))
    o.data.materials.append(M['lining'])
    smooth(o)
    # make normals point outward
    select_only(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
    solidify(o, 0.007, offset=-1, mat_offset=1, rim=1)
    return o

def build_hood(M, body=None, jacket=None):
    """collapsed hood: a soft rolled rim around the back of the neck (light lining
    showing) and the hood itself hanging flat down the upper back with gentle
    vertical folds and a centre seam -> reads as fabric, not a balloon."""
    from accessories import grid_mesh
    def rim_pt(th):                        # th: 0 = centre back, +-pi/2 = over the shoulders
        s = math.sin(th)
        return Vector((0.158 * s, 0.02 + 0.112 * math.cos(th), 1.295 + 0.05 * s * s))
    TH = math.radians(86)
    def tube(u, a):
        th = (u * 2 - 1) * TH
        c = rim_pt(th)
        tng = (rim_pt(th + 1e-3) - rim_pt(th - 1e-3)).normalized()
        out = Vector((c.x, c.y - 0.006, 0)).normalized()
        up = tng.cross(out).normalized()
        if up.z < 0: up = -up
        e = min(1.0, (1 - abs(u * 2 - 1)) / 0.22) ** 0.6
        sl = 1 - 0.45 * math.sin(th) ** 2       # slimmer where it goes over the shoulders
        rw, rh = 0.033 * max(e, 0.25) * sl, 0.024 * max(e, 0.25) * sl
        rw *= 1 + 0.08 * math.sin(th * 9)            # soft gathers along the roll
        ang = a * 2 * math.pi
        return c + out * (math.cos(ang) * rw) + up * (math.sin(ang) * rh)
    # lift the roll's centre line so it rests on (not in) the shoulders
    cols = [o for o in (body, jacket) if o is not None]
    base_rim = rim_pt
    def _lift(th):
        c = base_rim(th); need = 0.0
        for o in cols:     # rest on top of whatever is below (shoulders / jacket)
            for dx in (-0.02, 0.0, 0.02):
                ok, loc, nrm, _i = o.ray_cast(Vector((c.x + dx, c.y, 1.6)), Vector((0, 0, -1)))
                if ok and loc.z < c.z + 0.03: need = max(need, loc.z + 0.016 - c.z)
        return need
    ths = np.linspace(-TH - 0.05, TH + 0.05, 61)
    lf = np.array([_lift(t) for t in ths])
    lf = np.array([lf[max(0, i - 3):i + 4].max() for i in range(len(lf))])          # widen
    for _ in range(4): lf = np.convolve(np.pad(lf, 2, mode='edge'), np.ones(5) / 5, 'valid')   # smooth
    def rim_pt(th, _b=base_rim):
        return _b(th) + Vector((0, 0, float(np.interp(th, ths, lf))))
    rim = grid_mesh('HoodRim', tube, 36, 10, closed_u=True)
    rim.data.materials.append(material("hood_lining_roll", 0xb9addf, 0.85))
    # hanging panel
    zc = lambda v: float(np.interp(v, [0, 0.15, 0.3, 0.6, 1.0], [1.29, 1.25, 1.205, 1.12, 1.0]))
    yc = lambda v: float(np.interp(v, [0, 0.15, 0.3, 0.6, 1.0], [0.13, 0.185, 0.205, 0.215, 0.2]))
    def panel(v, u):
        uu = u * 2 - 1
        top = rim_pt(uu * math.radians(80)) + Vector((0, 0.004, -0.008))
        w = 0.19 if v < 0.4 else 0.19 * math.sqrt(max(0.0, 1 - ((v - 0.4) / 0.62) ** 2)) + 0.012
        x = uu * w
        low = Vector((x, yc(v) - 2.4 * x * x, zc(v) + 0.05 * uu * uu * max(0.0, v - 0.4)))
        s = min(1.0, v / 0.22); s = s * s * (3 - 2 * s)
        p = top.lerp(low, s)
        p.y += (0.006 * math.sin(uu * math.pi * 3.5 + 0.4) * v - 0.004 * math.exp(-(x / 0.008) ** 2)) * s
        return p
    pn = grid_mesh('HoodPanel', panel, 14, 18)
    if pn.data.polygons[len(pn.data.polygons) // 2].normal.y < 0:
        select_only(pn); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.flip_normals(); bpy.ops.object.mode_set(mode='OBJECT')
    # keep the panel clear of the jacket / back
    for vv in pn.data.vertices:
        p = vv.co
        for o in cols:
            r = o.ray_cast(Vector((p.x, 1.0, p.z)), Vector((0, -1, 0)))
            if r[0] and p.y < r[1].y + 0.012: p.y = r[1].y + 0.012
    pn.data.update()
    pn.data.materials.append(material("hood_outer", 0xd6d0ea, 0.85)); pn.data.materials.append(M['lining'])
    solidify(pn, 0.006, offset=-1, mat_offset=1)
    for o in (rim, pn): smooth(o)
    select_only(pn); rim.select_set(True); bpy.ops.object.join()
    pn.name = 'Hood'
    return pn

def build_drawstrings(M):
    out = []
    for s in (1, -1):
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.0035, depth=0.19, location=(0.07 * s, -0.135, 1.07), rotation=(0.12, 0, 0))
        c = bpy.context.active_object; c.name = 'Drawstring'; set_mat(c, M['white']); out.append(c)
        out.append(box('Aglet', (0.008, 0.008, 0.02), (0.07 * s, -0.146, 0.97), M['silver']))
    return out

def build_straps(M):
    """dangling straps with buckles (spring-bone friendly: vertical strips)."""
    defs = [  # x, y, z(top), length, colour
        (0.47, -0.07, 1.25, 0.2, 'purple'), (0.47, 0.07, 1.24, 0.15, 'black'),
        (-0.47, -0.07, 1.25, 0.18, 'purple'), (-0.47, 0.07, 1.24, 0.17, 'rib'),
        (0.15, -0.13, 0.79, 0.27, 'purple'), (-0.19, -0.11, 0.79, 0.33, 'black'),
        (0.12, 0.17, 0.79, 0.3, 'purple'), (-0.08, 0.175, 0.79, 0.24, 'black'),
        (0.2, 0.02, 0.85, 0.24, 'purple'),
    ]
    out = []
    for i, (x, y, z, L, col) in enumerate(defs):
        st = box(f'Strap{i}', (0.018, 0.003, L), (x, y, z - L / 2), M[col], bevel=0.001)
        rot = math.atan2(x, -y) if abs(x) < 0.3 else 0
        st.rotation_euler = (0, 0, rot);
        bk = box(f'StrapBuckle{i}', (0.026, 0.005, 0.02), (x, y, z - L - 0.008), M['silver'], bevel=0.002)
        bk.rotation_euler = (0, 0, rot)
        for ob in (st, bk):
            select_only(ob); bpy.ops.object.transform_apply(rotation=True)
        out += [st, bk]
    return out

def build_choker(body):
    """black choker band fitted to the neck, with a small silver ring at the front."""
    from accessories import grid_mesh
    z = 1.355; cy = 0.01
    R = []
    for k in range(24):
        a = 2 * math.pi * k / 24
        d = Vector((math.sin(a), math.cos(a), 0))
        ok, loc, n, _i = body.ray_cast(Vector((0, cy, z)) + d * 0.3, -d)
        R.append((loc - Vector((0, cy, z))).length if ok else 0.035)
    def fn(u, v):
        a = 2 * math.pi * u
        k = u * 24; i0 = int(k) % 24; f = k - int(k)
        r = R[i0] * (1 - f) + R[(i0 + 1) % 24] * f + 0.0035
        ang = 2 * math.pi * v
        rr = r + 0.0025 * math.cos(ang)
        return Vector((math.sin(a) * rr, cy + math.cos(a) * rr, z + 0.007 * math.sin(ang)))
    ch = grid_mesh('Choker', fn, 48, 6, closed_u=True)
    set_mat(ch, material('choker', 0x16141c, 0.5))
    ok, loc, n, _i = body.ray_cast(Vector((0, -0.3, z - 0.012)), Vector((0, 1, 0)))
    bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=6, major_radius=0.006, minor_radius=0.0013, location=(0, (loc.y if ok else -0.03) - 0.006, z - 0.012), rotation=(math.pi / 2, 0, 0))
    ring = bpy.context.active_object; ring.name = 'ChokerRing'; set_mat(ring, material('silver', 0xc9c6d2, 0.3, 0.8))
    return [ch, ring]
