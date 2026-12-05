"""Humanoid armature (VRM/Unity humanoid naming), skinning and secondary chains
(hair, straps) for spring-bone physics."""
import bpy, math
import numpy as np
from mathutils import Vector
from common import *
from head import HC

FINGERS = {  # name: (dy, length)
    'Index': (-0.022, 0.068), 'Middle': (-0.007, 0.075), 'Ring': (0.008, 0.07), 'Little': (0.022, 0.058),
}

def humanoid_bones():
    B = {}  # name -> (head, tail, parent)
    def add(n, h, t, p=None): B[n] = (Vector(h), Vector(t), p)
    add('Hips', (0, 0, 0.9), (0, 0, 1.0))
    add('Spine', (0, 0, 1.0), (0, 0, 1.12), 'Hips')
    add('Chest', (0, 0, 1.12), (0, 0, 1.22), 'Spine')
    add('UpperChest', (0, 0, 1.22), (0, 0.008, 1.31), 'Chest')
    add('Neck', (0, 0.008, 1.31), (0, 0.006, 1.41), 'UpperChest')
    add('Head', (0, 0.006, 1.41), (0, 0.006, 1.58), 'Neck')
    for s, S in ((1, 'Left'), (-1, 'Right')):
        add(S + 'Shoulder', (0.02 * s, 0.004, 1.295), (0.135 * s, 0.008, 1.3), 'UpperChest')
        add(S + 'UpperArm', (0.135 * s, 0.008, 1.3), (0.385 * s, 0.012, 1.3), S + 'Shoulder')
        add(S + 'LowerArm', (0.385 * s, 0.012, 1.3), (0.6 * s, 0.0, 1.3), S + 'UpperArm')
        add(S + 'Hand', (0.6 * s, 0.0, 1.3), (0.665 * s, 0.0, 1.3), S + 'LowerArm')
        for f, (dy, ln) in FINGERS.items():
            b = Vector((0.66 * s, dy * 0.9, 1.3)); d = Vector((ln * s, dy * 0.2, -0.006))
            add(f'{S}{f}Proximal', b, b + d * 0.45, S + 'Hand')
            add(f'{S}{f}Intermediate', b + d * 0.45, b + d * 0.75, f'{S}{f}Proximal')
            add(f'{S}{f}Distal', b + d * 0.75, b + d, f'{S}{f}Intermediate')
        add(S + 'ThumbMetacarpal', (0.605 * s, -0.008, 1.298), (0.625 * s, -0.022, 1.296), S + 'Hand')
        add(S + 'ThumbProximal', (0.625 * s, -0.022, 1.296), (0.655 * s, -0.045, 1.29), S + 'ThumbMetacarpal')
        add(S + 'ThumbDistal', (0.655 * s, -0.045, 1.29), (0.678 * s, -0.058, 1.288), S + 'ThumbProximal')
        add(S + 'UpperLeg', (0.08 * s, 0.0, 0.86), (0.093 * s, -0.012, 0.475), 'Hips')
        add(S + 'LowerLeg', (0.093 * s, -0.012, 0.475), (0.098 * s, 0.012, 0.085), S + 'UpperLeg')
        add(S + 'Foot', (0.098 * s, 0.012, 0.085), (0.102 * s, -0.09, 0.025), S + 'LowerLeg')
        add(S + 'Toes', (0.102 * s, -0.09, 0.025), (0.104 * s, -0.15, 0.02), S + 'Foot')
    from body import body_xf_point
    return {n: (body_xf_point(h), body_xf_point(t), p) for n, (h, t, p) in B.items()}

def hair_chains():
    """returns list of chains: (name_prefix, [points]) ; parent = Head"""
    chains = []
    for i, phi in enumerate([-1.35, -0.68, 0.0, 0.68, 1.35]):
        sx, sy = math.sin(phi), math.cos(phi)
        pts = []
        for k, t in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
            z = HC.z - 0.05 - 0.72 * t
            r = 0.13 + 0.05 * min(1, t * 3) + 0.01
            pts.append(Vector((sx * r * 1.05, HC.y + sy * r + 0.02 * t, z)))
        chains.append((f'HairBack{i}', pts))
    for s, S in ((1, 'L'), (-1, 'R')):
        pts = [HC + Vector((s * 0.1, -0.045, -0.06)), HC + Vector((s * 0.12, -0.06, -0.17)),
               HC + Vector((s * 0.145, -0.09, -0.28)), HC + Vector((s * 0.155, -0.11, -0.42))]
        chains.append((f'HairSide{S}', pts))
    from body import body_xf_point
    return [(n, [body_xf_point(p) for p in pts]) for n, pts in chains]

def build_armature(strap_objs):
    arm = bpy.data.armatures.new('Armature')
    rig = link(bpy.data.objects.new('Armature', arm))
    select_only(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    B = humanoid_bones()
    for n, (h, t, p) in B.items():
        b = eb.new(n); b.head = h; b.tail = t
        if p: b.parent = eb[p]; b.use_connect = False
    for name, pts in hair_chains():
        prev = eb['Head']
        for k in range(len(pts) - 1):
            b = eb.new(f'{name}_{k}'); b.head = pts[k]; b.tail = pts[k + 1]; b.parent = prev
            b.use_connect = k > 0
            prev = b
    strap_bones = {}
    for ob in strap_objs:
        if not ob.name.startswith('Strap') or 'Buckle' in ob.name: continue
        co = [ob.matrix_world @ v.co for v in ob.data.vertices]
        top = max(c.z for c in co); bot = min(c.z for c in co) - 0.02
        cx = sum(c.x for c in co) / len(co); cy = sum(c.y for c in co) / len(co)
        parent = 'LeftLowerArm' if cx > 0.3 else 'RightLowerArm' if cx < -0.3 else 'Hips'
        names = []
        prev = eb[parent]
        for k in range(2):
            z0 = top + (bot - top) * k / 2; z1 = top + (bot - top) * (k + 1) / 2
            b = eb.new(f'{ob.name}_{k}'); b.head = (cx, cy, z0); b.tail = (cx, cy, z1); b.parent = prev; b.use_connect = k > 0
            prev = b; names.append(b.name)
        strap_bones[ob.name] = (names, top, bot, (cx, cy))
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig, strap_bones

def skin_body(rig, body):
    select_only(body); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    # sanity: every vertex weighted
    groups = {g.index: g.name for g in body.vertex_groups}
    missing = sum(1 for v in body.data.vertices if not any(g.weight > 0 for g in v.groups))
    print('OUT body verts without weight:', missing)

def add_armature_mod(obj, rig):
    obj.parent = rig
    m = obj.modifiers.new('Armature', 'ARMATURE'); m.object = rig

def set_weights(obj, fn):
    """fn(world_co) -> dict bone->weight"""
    for v in obj.data.vertices:
        for b, w in fn(obj.matrix_world @ v.co).items():
            if w <= 0: continue
            g = obj.vertex_groups.get(b) or obj.vertex_groups.new(name=b)
            g.add([v.index], w, 'REPLACE')

def transfer_weights(src, dst, remap=None):
    m = dst.modifiers.new('dt', 'DATA_TRANSFER')
    m.object = src; m.use_vert_data = True; m.data_types_verts = {'VGROUP_WEIGHTS'}
    m.vert_mapping = 'POLYINTERP_NEAREST'
    m.layers_vgroup_select_src = 'ALL'; m.layers_vgroup_select_dst = 'NAME'
    select_only(dst)
    bpy.ops.object.datalayout_transfer(modifier='dt')
    bpy.ops.object.modifier_apply(modifier='dt')
    if remap:
        names = {g.index: g.name for g in dst.vertex_groups}
        todo = []
        for v in dst.data.vertices:
            for g in v.groups:
                n = names.get(g.group)
                if n in remap: todo.append((v.index, n, g.weight))
        for n in set(remap.values()):
            if n not in dst.vertex_groups: dst.vertex_groups.new(name=n)
        for vi, n, w in todo:
            dst.vertex_groups[n].remove([vi])
            dst.vertex_groups[remap[n]].add([vi], w, 'ADD')
    # normalise
    for v in dst.data.vertices:
        tot = sum(g.weight for g in v.groups)
        if tot > 0:
            for g in v.groups: g.weight /= tot

def seg_dist(p, a, b):
    ab = b - a; t = max(0, min(1, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length

def hair_weight_fn(rig):
    segs = []
    for b in rig.data.bones:
        if b.name.startswith('Hair'):
            segs.append((b.name, rig.matrix_world @ b.head_local, rig.matrix_world @ b.tail_local))
    def fn(p):
        top = HC.z - 0.045
        hw = min(1, max(0, (p.z - (top - 0.06)) / 0.06))
        if hw >= 1: return {'Head': 1.0}
        ds = sorted(((seg_dist(p, a, b), n) for n, a, b in segs))[:2]
        w = [1 / (d + 0.01) ** 2 for d, _ in ds]; tw = sum(w)
        out = {n: (1 - hw) * wi / tw for (d, n), wi in zip(ds, w)}
        if hw > 0: out['Head'] = hw
        return out
    return fn
