"""Anime head + face. Facial parts are thin decal meshes projected onto the
head surface; every part is generated from parameters so that expressions are
true shape keys (same topology, different parameters)."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from common import *

HC = Vector((0, 0.002, 1.468))  # head centre
# overall head proportions (reference: taller, narrower head). Applied after the
# head, face, cap and hair are built, about the chin line, fading out below it.
HEAD_XF = dict(sx=1.0, sy=1.0, sz=1.12, pivot=1.37, blend=0.12)

def head_xf_point(p):
    X = HEAD_XF
    z = p.z
    f = 1.0 if z >= X['pivot'] else max(0.0, 1 - (X['pivot'] - z) / X['blend'])
    x = p.x * (1 + (X['sx'] - 1) * f)
    y = HC.y + (p.y - HC.y) * (1 + (X['sy'] - 1) * f)
    if z > X['pivot']: z = X['pivot'] + (z - X['pivot']) * X['sz']
    return Vector((x, y, z))

def apply_head_xf(objs):
    for o in objs:
        me = o.data
        mw = o.matrix_world.copy(); mi = mw.inverted()
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                for d in kb.data: d.co = mi @ head_xf_point(mw @ d.co)
            for v, d in zip(me.vertices, me.shape_keys.key_blocks[0].data): v.co = d.co
        else:
            for v in me.vertices: v.co = mi @ head_xf_point(mw @ v.co)
        me.update()

def build_head_mesh():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.1, location=(0, 0, 0))
    h = bpy.context.active_object
    h.name = 'Head'
    for v in h.data.vertices:
        x, y, z = v.co
        if z < 0:
            k = (-z / 0.1) ** 2.0
            rj = max(0.0, (-z - 0.01) / 0.09)
            x *= 1 - 0.78 * rj ** 1.55         # soft jaw: full cheeks, narrowing near the chin
            x *= 1 - 0.15 * max(0.0, (rj - 0.68) / 0.32)   # small chin
            if y < 0:
                y *= 1 + 0.06 * k     # chin forward
            else:
                y *= 1 - 0.25 * k     # jaw back slimmer
            z *= 1 - 0.07 * k
        # flatten the face plane a touch, widen cranium
        if y < -0.05:
            y = -0.05 + (y + 0.05) * 0.82
        if z > 0:
            x *= 1 + 0.03 * (z / 0.1)
        v.co = Vector((x * 0.93, y * 0.97, z * 1.04)) + HC
    h.data.update()
    smooth(h)
    return h

class Projector:
    def __init__(self, head):
        dg = bpy.context.evaluated_depsgraph_get()
        self.bvh = BVHTree.FromObject(head, dg)
    def __call__(self, x, z, off):
        loc, n, _, _ = self.bvh.ray_cast(Vector((x, -1.0, HC.z + z)), Vector((0, 1, 0)))
        if loc is None:
            return Vector((x, -0.05, HC.z + z))
        return loc + n * off

# ---------------- 2D facial part generators (x: +left, z: up, relative to HC) ----------------
EYE_C = (0.040, -0.0267)
EYE_SX, EYE_SZ = 0.98, 1.0

def lid_curves(p, s):
    """upper/lower lid z(x) for eye on side s given params"""
    cx, cz = EYE_C
    cx *= s
    open_ = p.get('open', 1.0) * p.get('open_' + ('L' if s > 0 else 'R'), 1.0)
    wide = p.get('wide', 0.0)
    happy = p.get('happy', 0.0)
    angry = p.get('angry', 0.0)
    sad = p.get('sad', 0.0)
    x_in, x_out = cx - 0.021 * s, cx + 0.024 * s
    def upper(t):  # t 0 inner -> 1 outer
        top = 0.0056 + 0.01 * wide
        base = cz - 0.001
        # flat, heavy lid (cool half-lidded look); outer end droops a little
        h = top * math.sin(math.pi * (0.04 + 0.92 * t)) ** 0.35 + 0.0012 * t - 0.0035 * t ** 4
        # angry: inner corner lowered (slanted), sad: outer lowered
        h -= angry * 0.008 * (1 - t) + sad * 0.006 * t
        open_h = base + h * open_
        closed = base - 0.004 - 0.002 * math.sin(math.pi * t)       # gentle U
        happy_h = base - 0.004 + 0.005 * math.sin(math.pi * t)       # ^ arc
        z = open_h * 1 + 0 if open_ >= 1 else closed + (open_h - closed) * open_
        z = z * (1 - happy) + happy_h * happy
        return z
    def lower(t):
        l = cz - 0.001 + 0.003 * t - (0.0052 + 0.005 * wide) * math.sin(math.pi * t) ** 0.8
        # happy / fully closed: lower lid meets the closed upper lid
        return l * (1 - happy) + (upper(t) - 0.0006) * happy
    return x_in, x_out, upper, lower

def strip(path, widths):
    """path: list of (x,z); widths: list -> polygon strip vertices (2 per point)"""
    out = []
    n = len(path)
    for i, (x, z) in enumerate(path):
        a = path[max(0, i - 1)]; b = path[min(n - 1, i + 1)]
        dx, dz = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dz) or 1
        nx, nz = -dz / L, dx / L
        w = widths[i] / 2
        out.append((x + nx * w, z + nz * w)); out.append((x - nx * w, z - nz * w))
    return out

def strip_faces(n, base=0):
    return [(base + 2 * i, base + 2 * i + 1, base + 2 * i + 3, base + 2 * i + 2) for i in range(n - 1)]

N_LID = 17
def upper_lash_2d(p, s):
    x_in, x_out, up, _ = lid_curves(p, s)
    pts, ws = [], []
    for i in range(N_LID):
        t = i / (N_LID - 1)
        pts.append((x_in + (x_out - x_in) * t, up(t) + 0.0015))
        ws.append(0.0016 + 0.0042 * math.sin(math.pi * min(1, t * 1.1)) ** 0.4 if t < 0.87 else 0.0036 * (1 - (t - 0.87) / 0.13) + 0.001)
    # short blunt tail that turns down at the outer corner (reference: soft, slightly drooping eyes)
    wo = min(1.0, p.get('open', 1.0) * p.get('open_' + ('L' if s > 0 else 'R'), 1.0)) * (1 - p.get('happy', 0))
    pts += [(x_out + 0.0025 * s, up(1) + 0.0008 * wo - 0.002 * (1 - wo)), (x_out + 0.0042 * s, up(1) - 0.0012 * wo - 0.003 * (1 - wo))]
    ws += [0.0024, 0.0008]
    return strip(pts, ws)

def lower_lash_2d(p, s):
    x_in, x_out, _, lo = lid_curves(p, s)
    pts, ws = [], []
    for i in range(9):
        t = 0.3 + 0.7 * i / 8
        pts.append((x_in + (x_out - x_in) * t, lo(t) - 0.0008))
        ws.append(0.0011 * math.sin(math.pi * (i / 8)) + 0.0002)
    return strip(pts, ws)

GRID = 11
def eye_white_2d(p, s):
    x_in, x_out, up, lo = lid_curves(p, s)
    out = []
    for i in range(GRID):
        t = i / (GRID - 1)
        x = x_in + (x_out - x_in) * t
        u, l = up(t), lo(t)
        u = max(u, l)
        for j in range(GRID):
            out.append((x, l + (u - l) * j / (GRID - 1)))
    return out

def grid_faces(nx, ny):
    return [(i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1) for i in range(nx - 1) for j in range(ny - 1)]

IR = 14
def iris_2d(p, s):
    x_in, x_out, up, lo = lid_curves(p, s)
    cx = (EYE_C[0] + 0.0005) * s + p.get('look_x', 0) * 0.006
    cz = EYE_C[1] + 0.0015 + p.get('look_y', 0) * 0.003
    rx, rz = 0.0118, 0.013
    sc = 1 - 0.18 * p.get('wide', 0)
    out = []
    for i in range(IR):
        for j in range(IR):
            u, v = i / (IR - 1), j / (IR - 1)
            x = cx + (u - 0.5) * 2 * rx * sc
            z = cz + (v - 0.5) * 2 * rz * sc
            # squeeze each column into the lid opening (keeps faces non-degenerate)
            t = min(1, max(0, (x - x_in) / (x_out - x_in)))
            top, bot = up(t) - 0.0004, lo(t) + 0.0004
            z0 = cz - rz * sc; z1 = cz + rz * sc
            lo_z = max(z0, bot); hi_z = min(z1, top)
            if hi_z <= lo_z: z = top
            else: z = lo_z + (z - z0) / (z1 - z0) * (hi_z - lo_z)
            out.append((x, z))
    return out

def iris_uv(p, s):
    """texture coords of the (lid-clipped) iris grid: the image is cut by the
    lids instead of being squashed into the opening."""
    cx = (EYE_C[0] + 0.0005) * s + p.get('look_x', 0) * 0.006
    cz = EYE_C[1] + 0.0015 + p.get('look_y', 0) * 0.003
    rx, rz = 0.0118, 0.013
    return [((x - cx) / (2 * rx) + 0.5, (z - cz) / (2 * rz) + 0.5) for x, z in iris_2d(p, s)]

def brow_2d(p, s):
    pts, ws = [], []
    ang, sad = p.get('angry', 0), p.get('sad', 0)
    for i in range(9):
        t = i / 8
        x = (0.02 + 0.042 * t) * s
        z = 0.0083 + 0.003 * math.sin(math.pi * t * 0.9) - 0.002 * t
        z += ang * (-0.006 * (1 - t)) + sad * (0.006 * (1 - t) - 0.002 * t) + p.get('wide', 0) * 0.005
        pts.append((x, z)); ws.append(0.0016 * math.sin(math.pi * (0.15 + 0.8 * t)) + 0.0004)
    return strip(pts, ws)

def mouth_2d(p):
    """outer lip line + inner mouth (grid). returns (line_pts, inner_pts)"""
    w = 0.0105 + 0.004 * p.get('ee', 0) + 0.002 * p.get('happy', 0) + 0.003 * p.get('ih', 0) - 0.004 * p.get('ou', 0) - 0.002 * p.get('oh', 0)
    h = 0.012 * p.get('aa', 0) + 0.004 * p.get('ih', 0) + 0.006 * p.get('ou', 0) + 0.004 * p.get('ee', 0) + 0.009 * p.get('oh', 0) + 0.006 * p.get('happy', 0) + 0.009 * p.get('surprised', 0)
    smile = 0.004 * p.get('happy', 0) + 0.002 * p.get('relaxed', 0) - 0.003 * p.get('sad', 0) - 0.002 * p.get('angry', 0) + 0.0006
    cz = -0.066
    n = 11
    line, ws = [], []
    for i in range(n):
        t = i / (n - 1); x = (t - 0.5) * 2 * w
        z = cz + smile * ((2 * t - 1) ** 2) + 0.0006 * math.cos(math.pi * 2 * t) * 0  # corners up when smiling
        line.append((x, z + h * 0.5 * math.sin(math.pi * t) * 0.15)); ws.append(0.0013 * math.sin(math.pi * t) ** 0.4 + 0.0003)
    inner = []
    for i in range(n):
        t = i / (n - 1); x = (t - 0.5) * 2 * w * 0.92
        top = cz + smile * ((2 * t - 1) ** 2)
        depth = max(h, 0.0007) * math.sin(math.pi * t) ** 0.8 + 0.0002
        for j in range(5):
            inner.append((x, top - depth * j / 4))
    return strip(line, ws), inner

def nose_2d(p):
    return strip([(0.001, -0.0385), (0.0, -0.0415), (-0.0015, -0.043)], [0.0008, 0.0012, 0.0006])

# ---------------- textures ----------------
def iris_image():
    S = 256
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (xx + 0.5) / S * 2 - 1; v = 1 - (yy + 0.5) / S * 2   # v up
    r = np.sqrt(u * u + v * v)
    top = np.array([0.15, 0.16, 0.32]); bot = np.array([0.64, 0.70, 0.90]); mid = np.array([0.38, 0.42, 0.68])
    t = np.clip((v + 1) / 2, 0, 1)[..., None]
    col = bot * (1 - t) ** 1.2 + mid * 0 + top * t ** 0.8
    col = col * 0.8 + mid * 0.2
    # radial streaks
    ang = np.arctan2(v, u)
    col *= (0.92 + 0.08 * np.sin(ang * 22))[..., None]
    # dark rim
    rim = np.clip((r - 0.82) / 0.1, 0, 1)[..., None]
    col = col * (1 - rim) + np.array([0.12, 0.11, 0.25]) * rim
    # pupil
    pr = np.sqrt((u / 0.3) ** 2 + ((v - 0.05) / 0.42) ** 2)
    pm = np.clip((1.05 - pr) / 0.1, 0, 1)[..., None]
    col = col * (1 - pm) + np.array([0.08, 0.07, 0.18]) * pm
    # lower glow ring
    g = np.exp(-((np.sqrt(u * u + (v + 0.15) ** 2) - 0.55) ** 2) / 0.01) * (v < -0.2)
    col += (np.array([0.35, 0.25, 0.45]) * g[..., None])
    # highlights
    for (hx, hy, hr, a) in [(-0.3, 0.3, 0.16, 0.95), (0.36, -0.42, 0.08, 0.7)]:
        d = np.sqrt((u - hx) ** 2 + (v - hy) ** 2)
        m = np.clip((hr - d) / 0.03, 0, 1)[..., None] * a
        col = col * (1 - m) + 1.0 * m
    # outside circle -> eye white (geometry is a quad grid)
    out = np.clip((r - 0.98) / 0.03, 0, 1)[..., None]
    col = col * (1 - out) + np.array([1, 1, 1]) * out
    return make_image('iris_tex', np.clip(col, 0, 1))

def head_skin_image():
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # UV maps x in [-0.1, 0.1], z in [-0.12, 0.08] relative to HC (front projection)
    x = (xx + 0.5) / S * 0.2 - 0.1; z = 0.08 - (yy + 0.5) / S * 0.2
    skin = np.array(srgb_to_lin(0xf7e4dc)) ** (1 / 2.2)
    col = np.ones((S, S, 3)) * skin
    for s in (1, -1):
        d = ((x - 0.05 * s) / 0.02) ** 2 + ((z + 0.044) / 0.009) ** 2
        b = np.exp(-d * 1.2)[..., None] * 0.14
        col = col * (1 - b) + np.array([0.96, 0.66, 0.7]) * b
        # blush hatch lines
        for k in range(0):
            lx = 0.04 * s + k * 0.008 * s
            dline = np.abs((x - lx) + (z + 0.038) * 0.45 * s)
            m = (dline < 0.0008) & (np.abs(z + 0.038) < 0.004)
            col[m] = col[m] * 0.6 + np.array([0.92, 0.5, 0.56]) * 0.4
    # forehead in the shadow of the cap brim and bangs (reference: darker band above the brows)
    f = np.clip((z + 0.008) / 0.03, 0, 1); f = (f * f * (3 - 2 * f))[..., None]
    col = col * (1 - 0.5 * f) + np.array([0.74, 0.64, 0.74]) * (0.5 * f)
    # soft shadow under chin / neck area handled by lighting
    return make_image('face_skin_tex', np.clip(col, 0, 1))

def make_image(name, rgb):
    H, W, _ = rgb.shape
    img = bpy.data.images.new(name, W, H, alpha=False)
    px = np.ones((H, W, 4), dtype=np.float32)
    px[..., :3] = rgb[::-1]  # blender rows bottom-up
    # images.new is linear float storage for byte images? pixels are in image colourspace (sRGB) for byte images
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img

# ---------------- assemble ----------------
EXPR = {
    'blink': {'open': 0.0}, 'blink_L': {'open_L': 0.0}, 'blink_R': {'open_R': 0.0},
    'happy': {'happy': 1.0}, 'angry': {'angry': 1.0, 'open': 0.8}, 'sad': {'sad': 1.0, 'open': 0.75},
    'relaxed': {'open': 0.45, 'relaxed': 1.0}, 'surprised': {'wide': 1.0, 'surprised': 1.0},
    'aa': {'aa': 1.0}, 'ih': {'ih': 1.0}, 'ou': {'ou': 1.0}, 'ee': {'ee': 1.0}, 'oh': {'oh': 1.0},
    'lookUp': {'look_y': 1.0}, 'lookDown': {'look_y': -1.0}, 'lookLeft': {'look_x': 1.0}, 'lookRight': {'look_x': -1.0},
}

def face_layers(p):
    """returns dict part -> (list of 2D points, faces, offset)"""
    parts = {}
    for s, tag in ((1, 'L'), (-1, 'R')):
        # eyes drawn at a more mature size than the generators' defaults
        # (reference sheet: narrower, much less tall), scaled about the eye centre
        cx, cz = EYE_C[0] * s, EYE_C[1]
        E = lambda pts: [(cx + (x - cx) * EYE_SX, cz + (z - cz) * EYE_SZ) for x, z in pts]
        parts['white' + tag] = (E(eye_white_2d(p, s)), grid_faces(GRID, GRID), 0.0007)
        parts['iris' + tag] = (E(iris_2d(p, s)), grid_faces(IR, IR), 0.0011)
        ul = E(upper_lash_2d(p, s)); parts['ulash' + tag] = (ul, strip_faces(len(ul) // 2), 0.0016)
        ll = E(lower_lash_2d(p, s)); parts['llash' + tag] = (ll, strip_faces(len(ll) // 2), 0.0012)
        br = E(brow_2d(p, s)); parts['brow' + tag] = (br, strip_faces(len(br) // 2), 0.0012)
    line, inner = mouth_2d(p)
    parts['mouthLine'] = (line, strip_faces(len(line) // 2), 0.0012)
    parts['mouthIn'] = (inner, grid_faces(11, 5), 0.0008)
    ns = nose_2d(p); parts['nose'] = (ns, strip_faces(len(ns) // 2), 0.0008)
    return parts

def build_face(head):
    proj = Projector(head)
    M = {
        'white': material('eye_white', 0xfbfaff, 0.4),
        'iris': material('eye_iris', 0xffffff, 0.3, image=iris_image()),
        'lash': material('eye_lash', 0x2a1f38, 0.6),
        'llash': material('eye_lash_lower', 0x8a7a9e, 0.6),
        'brow': material('brow', 0x8f86a8, 0.7),
        'mouthLine': material('mouth_line', 0x9c4a5a, 0.6),
        'mouthIn': material('mouth_inner', 0x7a2f3f, 0.8),
        'nose': material('nose_line', 0xd9a89e, 0.8),
    }
    mat_of = lambda k: M['white'] if k.startswith('white') else M['iris'] if k.startswith('iris') else M['llash'] if k.startswith('llash') else M['lash'] if k.startswith('ulash') else M['brow'] if k.startswith('brow') else M[k]
    base = face_layers({})
    verts, faces, mats, uvs, order = [], [], [], [], []
    mat_list = []
    for k, (pts, fs, off) in base.items():
        o = len(verts)
        verts += [proj(x, z, off) for x, z in pts]
        m = mat_of(k)
        if m not in mat_list: mat_list.append(m)
        for f in fs:
            faces.append(tuple(o + i for i in f)); mats.append(mat_list.index(m))
        if k.startswith('iris'):
            uv = iris_uv({}, 1 if k.endswith('L') else -1)
        else:
            uv = [(0.5, 0.5)] * len(pts)
        uvs.append(uv); order.append(k)
    obj = mesh_obj('Face', verts, faces)
    for m in mat_list: obj.data.materials.append(m)
    for i, poly in enumerate(obj.data.polygons): poly.material_index = mats[i]
    uvl = obj.data.uv_layers.new(name='UVMap')
    flat_uv = [uv for part in uvs for uv in part]
    for loop in obj.data.loops:
        uvl.data[loop.index].uv = flat_uv[loop.vertex_index]
    smooth(obj)
    # shape keys
    obj.shape_key_add(name='Basis')
    for name, p in EXPR.items():
        sk = obj.shape_key_add(name=name, from_mix=False); sk.value = 0.0
        lay = face_layers(p)
        idx = 0
        for k in order:
            pts, _, off = lay[k]
            for x, z in pts:
                sk.data[idx].co = proj(x, z, off); idx += 1
    return obj

def uv_head(head):
    while head.data.uv_layers: head.data.uv_layers.remove(head.data.uv_layers[0])
    uvl = head.data.uv_layers.new(name='UVMap')
    me = head.data
    for loop in me.loops:
        co = me.vertices[loop.vertex_index].co - HC
        if co.y < 0.02:
            u = (co.x + 0.1) / 0.2; v = (co.z + 0.12) / 0.2
        else:
            u, v = 0.02, 0.98
        uvl.data[loop.index].uv = (min(max(u, 0), 1), min(max(v, 0), 1))

def build_head():
    head = build_head_mesh()
    uv_head(head)
    set_mat(head, material('skin_face', 0xffffff, 0.6, image=head_skin_image()))
    face = build_face(head)
    # ears
    ears = []
    for s in (1, -1):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.017, location=(HC.x + 0.086 * s, HC.y + 0.008, HC.z - 0.012))
        e = bpy.context.active_object; e.scale = (0.4, 0.75, 1.0); e.rotation_euler = (0, 0, -0.25 * s)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        set_mat(e, bpy.data.materials['skin_face']); smooth(e); ears.append(e)
        for d in e.data.uv_layers[0].data: d.uv = (0.02, 0.98)
    return head, face, ears
