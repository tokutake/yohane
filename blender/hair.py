"""Hair: scalp shell + ribbon strands generated from guide curves.
Strands use a radial 'out' frame so ribbons lie flat against the head/back.
UVs: v = normalised height (root->tip gradient), u = strand-local across."""
import bpy, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from common import *
from head import HC

def catmull(points, n):
    P = [Vector(p) for p in points]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    segs = len(P) - 3
    for i in range(n):
        u = i / (n - 1) * segs
        k = min(int(u), segs - 1); t = u - k
        p0, p1, p2, p3 = P[k:k + 4]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return out

class StrandBuilder:
    def __init__(self):
        self.V, self.F, self.UV, self.T = [], [], [], []
    def add(self, ctrl, width, thick, n=22, ring=6, tip=0.0, axis=None, twist=0.0):
        pts = catmull(ctrl, n)
        base = len(self.V)
        for i, p in enumerate(pts):
            t = i / (n - 1)
            tan = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
            c = axis if axis is not None else Vector((HC.x, HC.y, p.z))
            out = (p - c); out.z = 0
            if out.length < 1e-5: out = Vector((0, 1, 0))
            out.normalize()
            side = tan.cross(out).normalized()
            out = side.cross(tan).normalized()
            if twist:
                a = twist * t
                side, out = side * math.cos(a) + out * math.sin(a), out * math.cos(a) - side * math.sin(a)
            w = width * max(0.12, 1 - t ** 2.2 * (1 - tip)) * (0.85 + 0.15 * math.sin(math.pi * min(1, t * 3)))
            th = thick * (1 - 0.7 * t)
            for j in range(ring):
                a = 2 * math.pi * j / ring
                # lens-shaped section, slightly convex outward
                self.V.append(p + side * (math.cos(a) * w * 0.5) + out * (math.sin(a) * th * 0.5 + th * 0.15 * (math.cos(a) ** 2)))
                self.UV.append((j / ring, t))
                self.T.append(t)
        for i in range(n - 1):
            for j in range(ring):
                a = base + i * ring + j; b = base + i * ring + (j + 1) % ring
                self.F.append((a, b, b + ring, a + ring))
        # cap the tip
        self.F.append(tuple(base + (n - 1) * ring + j for j in reversed(range(ring))))
    def build(self, name, mat):
        o = mesh_obj(name, self.V, self.F)
        set_mat(o, mat)
        uv = o.data.uv_layers.new(name='UVMap')
        zs = np.array([v.z for v in self.V]); zmin, zmax = zs.min(), zs.max()
        for loop in o.data.loops:
            vi = loop.vertex_index
            # v from world height mixed with strand t -> gradient top silver -> tips lavender
            h = (zmax - self.V[vi].z) / (zmax - zmin)
            uv.data[loop.index].uv = (self.UV[vi][0] * 0.5 + 0.25, 1 - min(1, 0.55 * h + 0.45 * self.T[vi]))
        smooth(o)
        return o

def hair_image():
    W, H = 64, 512
    v = np.linspace(1, 0, H)[:, None]          # 1 = root (top of image)
    root = np.array([0.86, 0.84, 0.90]); mid = np.array([0.80, 0.76, 0.92]); tip = np.array([0.64, 0.52, 0.93])
    t = 1 - v
    col = np.where(t[..., None] < 0.45, root + (mid - root) * (t[..., None] / 0.45), mid + (tip - mid) * ((t[..., None] - 0.45) / 0.55))
    col = np.repeat(col, W, axis=1)
    u = np.linspace(0, 1, W)[None, :]
    # strand streaks + darker edges for definition
    col *= (0.93 + 0.07 * np.sin(u * 40))[..., None]
    edge = np.clip(np.abs(u - 0.5) * 2, 0, 1) ** 4
    col *= (1 - 0.25 * edge)[..., None]
    # 'angel ring' highlight band near the crown
    ring = np.exp(-((t - 0.12) ** 2) / 0.0012) * (0.5 + 0.5 * np.sin(u * 3.14))
    col = col + (1 - col) * (0.55 * ring)[..., None]
    from head import make_image
    return make_image('hair_tex', np.clip(col, 0, 1))

def scalp(head_obj, mat):
    o = head_obj.copy(); o.data = head_obj.data.copy(); o.name = 'HairScalp'
    bpy.context.scene.collection.objects.link(o)
    me = o.data
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    for v in bm.verts:
        d = v.co - HC
        v.co = HC + Vector((d.x * 1.07, d.y * 1.07 + 0.004, d.z * 1.05 + 0.006))
    # delete face area + below the hair line
    kill = []
    for v in bm.verts:
        d = v.co - HC
        front_face = d.y < -0.02 and d.z < 0.045 - 0.25 * abs(d.x) ** 1.5 * 0 and abs(d.x) < 0.085
        below = d.z < -0.055 and d.y < 0.03
        if front_face or below: kill.append(v)
    bmesh.ops.delete(bm, geom=kill, context='VERTS')
    bm.to_mesh(me); bm.free()
    uv = me.uv_layers[0]
    for loop in me.loops:
        uv.data[loop.index].uv = (0.5, 0.97)
    set_mat(o, mat)
    return o

def build_hair(head_obj, seed=11):
    rnd = np.random.default_rng(seed)
    mat = material('hair', 0xffffff, 0.45, image=hair_image())
    sb = StrandBuilder()
    H = HC
    # ---- back hair: long, wavy, to the hips ----
    n_back = 34
    for i in range(n_back):
        f = i / (n_back - 1)
        phi = (f - 0.5) * 2 * 1.75 + rnd.normal(0, 0.04)          # 0 = straight back (+y)
        sx, sy = math.sin(phi), math.cos(phi)
        layer = i % 2
        root = H + Vector((sx * 0.085, sy * 0.085, 0.07 - abs(sx) * 0.03 + rnd.uniform(-0.01, 0.02)))
        length = 0.58 + rnd.uniform(-0.05, 0.08) - abs(sx) * 0.06
        ctrl = [root]
        K = 8
        for k in range(1, K + 1):
            t = k / K
            z = root.z + 0.03 * min(1, t * 4) - length * t ** 1.05
            # radius from the head axis: skull -> shoulders -> back
            r = 0.115 + 0.06 * min(1, t * 2.2) + 0.03 * layer
            wave = math.sin(t * 7.5 + i * 0.9) * 0.014 * t
            x = sx * r * (1.0 + 0.1 * t * abs(sx)) + wave * sy
            y = sy * r + 0.02 * t + wave * -sx * 0.3
            ctrl.append(Vector((H.x + x, H.y + y, z)))
        sb.add(ctrl, width=0.06 + rnd.uniform(0, 0.02), thick=0.014, n=24)
    # ---- side locks falling in front of the shoulders ----
    for s in (1, -1):
        for k in range(4):
            o = k * 0.011
            ctrl = [H + Vector((s * (0.065 + o * 0.3), -0.02 + o * 0.6, 0.06)),
                    H + Vector((s * (0.098 + o * 0.6), -0.045 + o, -0.03)),
                    H + Vector((s * (0.11 + o), -0.05 + o * 0.6, -0.12)),
                    H + Vector((s * (0.135 + o), -0.07 + o * 0.4, -0.22)),
                    H + Vector((s * (0.15 + o) + math.sin(k) * 0.01, -0.1 + o * 0.3, -0.33)),
                    H + Vector((s * (0.15 + o), -0.11, -0.42 - k * 0.03))]
            sb.add(ctrl, width=0.034, thick=0.012, n=20, axis=Vector((s * 0.02, H.y, 0)))
    # ---- bangs ----
    bang = [(-0.068, -0.03), (-0.05, -0.012), (-0.03, -0.022), (-0.012, -0.008), (0.006, -0.02), (0.024, -0.006),
            (0.043, -0.018), (0.062, -0.01), (0.078, -0.045), (-0.082, -0.05), (0.0, 0.0)]
    for i, (x, tipz) in enumerate(bang):
        ctrl = [H + Vector((x * 0.3, 0.0, 0.1)), H + Vector((x * 0.75, -0.07, 0.085)),
                H + Vector((x * 1.0, -0.1, 0.045)), H + Vector((x * 1.08 + (0.004 if i % 2 else -0.004), -0.103 + abs(x) * 0.28, tipz))]
        sb.add(ctrl, width=0.036, thick=0.01, n=14, axis=Vector((0, H.y + 0.05, 0)))
    # ---- inner back shell: hides gaps between strands ----
    rows, cols = 26, 30
    for i in range(rows + 1):
        pass
    shell = back_shell(mat, rnd)
    strands = sb.build('HairStrands', mat)
    cap = scalp(head_obj, mat)
    return strands, cap, shell

def push_out(obj, colliders, margin=0.006):
    """Move vertices of obj that are inside any collider mesh to outside."""
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(c, dg) for c in colliders]
    for v in obj.data.vertices:
        p = obj.matrix_world @ v.co
        for t in trees:
            loc, n, _, d = t.find_nearest(p)
            if loc is None: continue
            if (p - loc).dot(n) < margin:
                p = loc + n * margin
        v.co = obj.matrix_world.inverted() @ p
    obj.data.update()


def back_shell(mat, rnd):
    H = HC
    rows, cols = 24, 28
    V, F, UV = [], [], []
    tips = [0.0] * (cols + 1)
    for j in range(cols + 1):
        tips[j] = 0.56 + (0.05 if j % 2 else -0.02) + rnd.uniform(-0.02, 0.02)
    for i in range(rows + 1):
        for j in range(cols + 1):
            f = j / cols
            phi = (f - 0.5) * 2 * 1.62
            sx, sy = math.sin(phi), math.cos(phi)
            L = tips[j] - abs(sx) * 0.07
            t = i / rows
            z = H.z + 0.05 - L * t
            r = 0.105 + 0.058 * min(1, t * 2.2) - 0.004
            wave = math.sin(t * 7.5 + j * 1.3) * 0.006 * t
            # pointed tips: columns alternate, odd rows pinch toward the column centre near the end
            V.append((H.x + sx * r * (1 + 0.1 * t * abs(sx)) + wave * sy, H.y + sy * r + 0.02 * t, z))
            UV.append((0.25 + 0.5 * (j % 2), 1 - min(1, 0.55 * t + 0.45 * t)))
    for i in range(rows):
        for j in range(cols):
            a = i * (cols + 1) + j; b = a + 1; c = a + cols + 1; d = c + 1
            F.append((a, c, d, b))
    o = mesh_obj('HairShell', V, F)
    uv = o.data.uv_layers.new(name='UVMap')
    for l in o.data.loops: uv.data[l.index].uv = UV[l.vertex_index]
    # zig-zag bottom: pull every other bottom vertex up to make pointed locks
    for j in range(0, cols + 1, 2):
        idx = rows * (cols + 1) + j
        o.data.vertices[idx].co.z += 0.06
        idx2 = (rows - 1) * (cols + 1) + j
        o.data.vertices[idx2].co.z += 0.02
    set_mat(o, mat); smooth(o)
    from clothes import solidify
    solidify(o, 0.004, offset=0)
    return o

def push_behind(obj, colliders, margin=0.008):
    """For hair hanging down the back: cast rays from behind (+y) and keep every
    back-half vertex behind the outermost clothing surface."""
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(c, dg) for c in colliders]
    for v in obj.data.vertices:
        p = obj.matrix_world @ v.co
        if p.y <= 0.0 or p.z > 1.34: continue
        best = None
        for t in trees:
            loc, n, _, _ = t.ray_cast(Vector((p.x, 1.0, p.z)), Vector((0, -1, 0)))
            if loc is not None and (best is None or loc.y > best): best = loc.y
        if best is not None and p.y < best + margin:
            p.y = best + margin
            v.co = obj.matrix_world.inverted() @ p
    obj.data.update()
