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
        self.V, self.F, self.UV, self.T, self.L, self.S = [], [], [], [], [], []
    def add(self, ctrl, width, thick, n=22, ring=6, tip=0.0, axis=None, twist=0.0, taper=0.55, layer=1.0, head=0.0, shade=False):
        pts = catmull(ctrl, n)
        base = len(self.V)
        self.L.append((base, n, ring, layer))
        for i, p in enumerate(pts):
            t = i / (n - 1)
            tan = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
            c = axis if axis is not None else Vector((HC.x, HC.y, p.z))
            out = (p - c); out.z = 0
            if out.length < 1e-5: out = Vector((0, 1, 0))
            Rc = max(0.07, out.length)          # local radius around the head axis
            out.normalize()
            side = tan.cross(out).normalized()
            out = side.cross(tan).normalized()
            if twist:
                a = twist * t
                side, out = side * math.cos(a) + out * math.sin(a), out * math.cos(a) - side * math.sin(a)
            # clump profile: keeps its full width for most of the length, then
            # narrows to a point (reads as a bundle of hair, not an icicle)
            e = min(1.0, max(0.0, (t - taper) / (1 - taper))); e = e * e * (3 - 2 * e)
            w = width * max(0.02, 1 - e * (0.94 - tip)) * (0.88 + 0.12 * math.sin(math.pi * min(1, t * 3)))
            th = thick * (1 - 0.55 * t) * max(0.3, 1 - e * 0.7)
            if head > 0:      # grow out of nothing (sub-locks emerging from under a main lock)
                hgt = min(1.0, t / head); hgt = hgt * hgt * (3 - 2 * hgt)
                w *= 0.05 + 0.95 * hgt; th *= 0.2 + 0.8 * hgt
            for j in range(ring):
                a = 2 * math.pi * j / ring
                # lens-shaped section, slightly convex outward
                # curved section that follows the head's curvature, so wide locks lie
                # in their own layer instead of their edges cutting the next layer
                sx_ = math.cos(a) * w * 0.5
                self.V.append(p + side * sx_ + out * (math.sin(a) * th * 0.5 + th * 0.15 * (math.cos(a) ** 2) - sx_ * sx_ / (2 * Rc)))
                self.UV.append((j / ring, t))
                self.T.append(t); self.S.append(shade)
        for i in range(n - 1):
            for j in range(ring):
                a = base + i * ring + j; b = base + i * ring + (j + 1) % ring
                self.F.append((a, b, b + ring, a + ring))
        # cap both ends (an open root shows the tube's inside)
        self.F.append(tuple(base + j for j in range(ring)))
        self.F.append(tuple(base + (n - 1) * ring + j for j in reversed(range(ring))))
    def build(self, name, mat):
        o = mesh_obj(name, self.V, self.F)
        o['layout'] = [list(x) for x in self.L]
        set_mat(o, mat)
        uv = o.data.uv_layers.new(name='UVMap')
        zs = np.array([v.z for v in self.V]); zmin, zmax = zs.min(), zs.max()
        for loop in o.data.loops:
            vi = loop.vertex_index
            # v from world height mixed with strand t -> gradient top silver -> tips lavender
            h = (zmax - self.V[vi].z) / (zmax - zmin)
            uv.data[loop.index].uv = (self.UV[vi][0] * 0.25 + 0.125 + (0.5 if self.S[vi] else 0.0), 1 - min(1, 0.55 * h + 0.45 * self.T[vi]))
        smooth(o)
        return o

def hair_image():
    W, H = 128, 512
    v = np.linspace(1, 0, H)[:, None]          # 1 = root (top of image)
    root = np.array([0.74, 0.72, 0.84]); mid = np.array([0.71, 0.68, 0.85]); tip = np.array([0.66, 0.58, 0.9])   # silver grey -> lavender tips
    t = 1 - v
    col = np.where(t[..., None] < 0.6, root + (mid - root) * (t[..., None] / 0.6), mid + (tip - mid) * ((t[..., None] - 0.6) / 0.4))
    col = np.repeat(col, W, axis=1)
    u = (np.linspace(0, 1, W)[None, :] * 2) % 1.0     # two halves: plain | shaded (bangs under the cap)
    # strand streaks + darker edges for definition
    col *= (0.93 + 0.07 * np.sin(u * 40))[..., None]
    edge = np.clip(np.abs(u - 0.5) * 2, 0, 1) ** 4
    col *= (1 - 0.25 * edge)[..., None]
    # 'angel ring' highlight band near the crown
    ring = np.exp(-((t - 0.16) ** 2) / 0.006) * (0.6 + 0.4 * np.sin(u * 3.14))
    col = col + (1 - col) * (0.22 * ring)[..., None]
    # right half: the same hair in the cap's shadow, darkest at the root
    sh = np.clip((v - 0.4) / 0.35, 0, 1) ** 0.6
    half = np.arange(W)[None, :] >= W // 2
    k = (0.55 * sh * half)[..., None]
    col = col * (1 - k) + np.array([0.36, 0.32, 0.48]) * k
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
    # ---- back hair: long, wavy, to the hips. Each clump = a wide main lock
    # plus two narrower, shorter sub-locks so the tips split naturally ----
    n_back = 21
    from accessories import CAP_A, CAP_B, cap_rim_z
    top_z = H.z + 0.075
    for i in range(n_back):
        f = i / (n_back - 1)
        phi = (f - 0.5) * 2 * 0.92 + rnd.normal(0, 0.03)          # 0 = straight back (+y)
        sx, sy = math.sin(phi), math.cos(phi)
        lay = i % 3                     # three stacked shells: overlapping locks never share a radius
        length = 0.78 + rnd.uniform(-0.04, 0.06) - abs(sx) * 0.08   # to the waist
        cw = 0.085 + rnd.uniform(0, 0.02)
        th = math.atan2(sx, -sy)
        R = 1 / math.sqrt((sx / CAP_A) ** 2 + (sy / CAP_B) ** 2)
        rim = cap_rim_z(th)
        r0 = R * (0.8 + 0.06 * lay)
        z0 = H.z + rim + 0.012
        tx, ty = sy, -sx
        def P(t, lf=1.0, dr=0.0, spread=0.0):
            # roots start just under the cap rim (hidden by it) -> nothing pierces the cap
            z = z0 - (z0 - (top_z - length * lf)) * t ** 1.05
            sm = min(1, t / 0.35); sm = sm * sm * (3 - 2 * sm)
            r = r0 + (0.05 + 0.017 * lay) * sm + dr
            # loose waves: sideways sway plus a smaller in/out ripple, growing toward the tips
            wave = math.sin(t * 5.0 + f * 5.0) * (0.026 + 0.008 * (i % 2)) * t ** 1.2   # neighbours wave together (no crossing)
            r += math.sin(t * 7.0 + f * 3.0 - 0.6) * 0.03 * t ** 0.8   # visible waves in the side silhouette
            vol = 0.06 * math.sin(math.pi * min(1.0, t * 1.1)) * sm   # volume pushed backward (side view fullness)
            x = sx * r * (1.0 + 0.1 * t * abs(sx)) + sx * 0.06 * t ** 1.3 + (wave + spread) * sy     # fans out toward the tips
            y = sy * r + vol + 0.004 + 0.035 * t ** 1.5 - (wave + spread) * sx * 0.6
            return Vector((H.x + x, H.y + y, z))
        K = 8
        sb.add([P(k / K) for k in range(K + 1)], width=cw, thick=0.005, n=18, taper=0.7, tip=-0.04, layer=lay)
        # two narrower sub-locks start behind the main lock and fan out -> split tips
        for off, lf in ((-0.3, 0.9), (0.3, 0.84)):
            ts = [0.42 + 0.58 * k / 6 for k in range(7)]
            ctrl = [P(t, lf, -0.02, off * cw * (t - 0.42) / 0.58) for t in ts]
            sb.add(ctrl, width=cw * 0.55, thick=0.004, n=14, ring=4, taper=0.55, tip=-0.04, layer=lay - 1.0, head=0.6)
    # ---- face-framing locks: from the temples down over the cheek edges and
    # jaw, then on down in front of the shoulders (reference front view) ----
    from head import Projector
    proj = Projector(head_obj)
    def surf(x, z, off, fallback_y=-0.035):
        q = proj(x, z, off)
        if q.y > H.y + 0.04 or abs(q.x - x) > 0.03:       # missed the face -> free point
            return Vector((x, H.y + fallback_y, H.z + z))
        return q
    for s in (1, -1):
        for k in range(5):           # finer, separate strands rather than a few thick locks
            o = k * 0.0068
            w = math.sin(k * 2.3 + (s > 0)) * 0.006
            ctrl = [H + Vector((s * (0.045 + o * 0.5), -0.03, 0.075)),
                    surf(s * (0.059 + o * 0.6), 0.02, 0.012 + o * 0.6),
                    surf(s * (0.056 + o * 0.7), -0.03, 0.012 + o * 0.6),
                    surf(s * (0.053 + o * 0.9 + w * 0.3), -0.07, 0.012 + o * 0.6, -0.05),
                    H + Vector((s * (0.085 + o * 1.1) + w, -0.065 + o * 0.5, -0.17)),
                    H + Vector((s * (0.11 + o * 1.2) - w, -0.085 + o * 0.3, -0.27)),
                    H + Vector((s * (0.13 + o) + w * 1.5, -0.1, -0.33 - (k * 0.37 % 0.11)))]
            sb.add(ctrl, width=0.024 - k * 0.0015, thick=0.005, n=18, axis=Vector((s * 0.02, H.y, 0)), taper=0.7)
    # ---- side curtains: volume around the face below the cap (temples/ears) ----
    for s in (1, -1):
        for k, ph in enumerate((1.1, 1.3, 1.5, 1.7)):
            phi = ph * s
            sx_, sy_ = math.sin(phi), math.cos(phi)
            th = math.atan2(sx_, -sy_)
            R = 1 / math.sqrt((sx_ / CAP_A) ** 2 + (sy_ / CAP_B) ** 2)
            z0 = H.z + cap_rim_z(th) + 0.01
            ctrl = []
            for t in (0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0):
                z = z0 - (z0 - (H.z - 0.36 - 0.03 * k)) * t
                r = R * 0.85 + 0.035 * min(1, t / 0.3) + 0.025 * t + 0.012 * math.sin(t * 7 + k * 1.3) * t
                sway = 0.014 * math.sin(t * 6 + k) * t
                ctrl.append(Vector((H.x + sx_ * r + sway * sy_, H.y + sy_ * r - sway * sx_, z)))
            sb.add(ctrl, width=0.05, thick=0.005, n=16, taper=0.6, tip=-0.04, layer=0.5)
    # ---- bangs: a covering layer down to the brows/lids plus finer strands of
    # varied length on top (some fall between the eyes, as in the reference) ----
    def bang(x, tipz, w, off, thick, taper, sway=0.0, tip=0.0, ring=6):
        ctrl = [H + Vector((x * 0.3, 0.0, 0.1)), H + Vector((x * 0.7, -0.07, 0.088)),
                surf(x * 0.95, 0.05, off), surf(x * 1.0 + sway * 0.4, 0.02, off),
                surf(x * 1.04 + sway, tipz, off + 0.002)]
        sb.add(ctrl, width=w, thick=thick, n=18, ring=ring, axis=Vector((0, H.y + 0.05, 0)), taper=taper, tip=tip, shade=True)
    for x, tz in ((-0.075, -0.024), (-0.052, -0.012), (-0.028, -0.008), (-0.004, -0.006), (0.02, -0.009), (0.044, -0.012), (0.068, -0.022)):
        bang(x, tz, 0.042, 0.011, 0.005, 0.86, tip=0.2)
    fine = [(-0.083, -0.058, 0.022, -0.004), (-0.064, -0.025, 0.024, 0.0), (-0.045, -0.02, 0.02, 0.002),
            (-0.03, -0.017, 0.022, 0.0), (-0.014, -0.05, 0.016, 0.004), (0.0, -0.023, 0.024, 0.0),
            (0.012, -0.045, 0.016, -0.004), (0.028, -0.015, 0.022, 0.0), (0.045, -0.02, 0.02, -0.002),
            (0.061, -0.027, 0.024, 0.0), (0.08, -0.053, 0.022, 0.004)]
    for x, tz, w, sw in fine:
        bang(x, tz, w * 1.25, 0.017, 0.0045, 0.78, sw, ring=4)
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
    rows, cols = 20, 28
    V, F, UV = [], [], []
    tips = [0.0] * (cols + 1)
    for j in range(cols + 1):
        tips[j] = 0.66 + rnd.uniform(-0.015, 0.015)
    for i in range(rows + 1):
        for j in range(cols + 1):
            f = j / cols
            phi = (f - 0.5) * 2 * 1.3
            sx, sy = math.sin(phi), math.cos(phi)
            L = tips[j] - abs(sx) * 0.07
            t = i / rows
            z = H.z + 0.05 - L * t
            sm = min(1, max(0, (t - 0.15) / 0.3)); sm = sm * sm * (3 - 2 * sm)
            r = 0.088 + 0.02 * min(1, t / 0.15) + 0.03 * sm
            wave = math.sin(t * 7.5 + j * 1.3) * 0.006 * t
            # pointed tips: columns alternate, odd rows pinch toward the column centre near the end
            V.append((H.x + sx * r * (1 + 0.1 * t * abs(sx)) + wave * sy, H.y + sy * r + 0.02 * t, z))
            UV.append((0.5, 1 - min(1, 0.55 * t + 0.45 * t)))
    for i in range(rows):
        for j in range(cols):
            a = i * (cols + 1) + j; b = a + 1; c = a + cols + 1; d = c + 1
            F.append((a, c, d, b))
    o = mesh_obj('HairShell', V, F)
    uv = o.data.uv_layers.new(name='UVMap')
    for l in o.data.loops: uv.data[l.index].uv = UV[l.vertex_index]
    # zig-zag bottom: pull every other bottom vertex up to make pointed locks
    for j in range(0, cols + 1, 4):
        idx = rows * (cols + 1) + j
        o.data.vertices[idx].co.z += 0.05
        idx2 = (rows - 1) * (cols + 1) + j
        o.data.vertices[idx2].co.z += 0.015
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


def _exit_offset(p, trees, dirs):
    """Shortest displacement (along one of dirs) that takes p outside every
    closed collider it is inside of. Returns a zero vector when p is outside."""
    best = None
    for d in dirs:
        q = p.copy(); total = 0.0
        for _ in range(4):
            hit = None
            for t in trees:
                loc, n, _, dist = t.ray_cast(q + d * 1e-4, d, 1.0)
                if loc is not None and (hit is None or dist < hit[2]): hit = (loc, n, dist)
            if hit is None or hit[1].dot(d) <= 0: break     # next surface faces us -> we are outside
            total += hit[2] + 2e-4; q = hit[0] + d * 2e-4
        if total > 0 and (best is None or total < best[0]): best = (total, d)
        if total == 0: return Vector()
    return best[1] * best[0] if best else Vector()

def drape_strands(obj, colliders, margin=0.008):
    """Hair locks that end up inside the jacket/hood are pushed straight out
    (each lock along its own radial direction). The push is one smooth field
    over (angle around the head, height) shared by neighbouring locks, so the
    stacked layers keep their order instead of cutting through each other."""
    dg = bpy.context.evaluated_depsgraph_get()
    trees = [BVHTree.FromObject(c, dg) for c in colliders]
    vs = obj.data.vertices
    FIELD.clear()
    locks = []
    for base, n, ring, lay in obj["layout"]:
        base, n, ring = int(base), int(n), int(ring)
        cen = [sum((vs[base + i * ring + j].co for j in range(ring)), Vector()) / ring for i in range(n)]
        lr = Vector((cen[0].x + cen[-1].x, cen[0].y + cen[-1].y, 0))
        lr = lr.normalized() if lr.length > 1e-4 else Vector((0, 1, 0))
        def required(d):
            req = []
            for i in range(n):
                best = 0.0
                for j in range(ring):
                    p = vs[base + i * ring + j].co
                    if p.z > 1.36: continue
                    off = _exit_offset(p, trees, [d]).length
                    if off > 0: best = max(best, off + margin + 0.013 * max(lay, 0))
                req.append(best)
            return req
        # radial push, unless that runs along a sleeve: then tip it backwards
        req = required(lr)
        if max(req) > 0.05 and abs(lr.x) > 0.5 and lr.y > -0.3:     # side locks only (not the face-framing ones)
            for d in (Vector((lr.x * 0.6, abs(lr.y) * 0.6 + 0.8, 0)).normalized(), Vector((lr.x * 0.25, 1, 0)).normalized()):
                r2 = required(d)
                if max(r2) < max(req) * 1.3: req, lr = r2, d
        # along the lock: rise gently above each contact, carry (fading) below it
        env = [0.0] * n
        for k in range(n):
            if req[k] == 0: continue
            for i in range(n):
                d = i - k
                if d >= 0: w = 0.97 ** d
                elif d > -5: x = -d / 5; w = 1 - x * x * (3 - 2 * x)
                else: continue
                env[i] = max(env[i], req[k] * w)
        locks.append((base, n, ring, lr, math.atan2(lr.x, lr.y), [c.z for c in cen], env))
    # share between neighbours (by angle), sampled by height
    for base, n, ring, lr, ph, zs, env in locks:
        disp = []
        for i in range(n):
            g = env[i]
            for _, n2, _, _, ph2, zs2, env2 in locks:
                dp = abs(ph - ph2)
                if dp > 0.5 or max(env2) == 0: continue
                w = 1.0 if dp < 0.22 else 1 - (dp - 0.22) / 0.28
                g = max(g, w * float(np.interp(zs[i], zs2[::-1], env2[::-1], left=env2[-1], right=0.0)))
            disp.append(g)
        for _ in range(3):
            disp = [max(env[i], (disp[max(i - 1, 0)] + 2 * disp[i] + disp[min(i + 1, n - 1)]) / 4) for i in range(n)]
        for i in range(n):
            for j in range(ring):
                vs[base + i * ring + j].co += lr * disp[i]
        FIELD.append((ph, zs, disp))
    obj.data.update()

FIELD = []

def drape_follow(obj, shrink=0.004):
    """move an under-layer (the back shell) with the same push field as the locks
    above it, so it never pokes through them."""
    for v in obj.data.vertices:
        p = v.co
        if p.y <= -0.02: continue
        ph = math.atan2(p.x, p.y)
        best, bw = 0.0, 0.0
        acc = 0.0
        for ph2, zs, disp in FIELD:
            dp = abs(ph - ph2)
            if dp > 0.35: continue
            w = 1 - dp / 0.35
            acc += w * float(np.interp(p.z, zs[::-1], disp[::-1], left=disp[-1], right=0.0)); bw += w
        if bw == 0: continue
        d = max(0.0, acc / bw - shrink)
        rad = Vector((p.x, p.y, 0)).normalized()
        v.co = p + rad * d
    obj.data.update()

def clamp_under(obj, strands, gap=0.003):
    """keep an under-layer below the innermost lock surface along the radial ray."""
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(strands, dg)
    for v in obj.data.vertices:
        p = v.co
        if p.y <= -0.02 or p.z > HC.z + 0.02: continue
        rad = Vector((p.x, p.y, 0))
        if rad.length < 1e-4: continue
        rad.normalize()
        q = p + rad * 0.25; inner = None
        for _ in range(12):
            loc, n, _, dist = tree.ray_cast(q, -rad, 0.5)
            if loc is None: break
            inner = loc; q = loc - rad * 1e-4
        if inner is None: continue
        r_in = (inner - p).dot(rad)          # >0: innermost lock surface is outside p
        if r_in < gap and (inner - p).dot(rad) > -0.06:
            v.co = inner - rad * gap
    obj.data.update()
