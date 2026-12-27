"""Writes the VRM 1.0 file directly from numpy meshes."""
import json, struct, io
import numpy as np
from core import *
import rig

class Writer:
    def __init__(s): s.bin = bytearray(); s.j = {'accessors': [], 'bufferViews': []}
    def view(s, b, target=None):
        while len(s.bin) % 4: s.bin.append(0)
        v = {'buffer': 0, 'byteOffset': len(s.bin), 'byteLength': len(b)}
        if target: v['target'] = target
        s.bin += b; s.j['bufferViews'].append(v); return len(s.j['bufferViews']) - 1
    def acc(s, a, typ, target=34962, mm=False):
        ct = {np.dtype('f4'): 5126, np.dtype('u2'): 5123, np.dtype('u4'): 5125}[a.dtype]
        d = {'bufferView': s.view(a.tobytes(), target), 'componentType': ct, 'count': len(a), 'type': typ}
        if mm: d['min'] = a.min(0).tolist(); d['max'] = a.max(0).tolist()
        s.j['accessors'].append(d); return len(s.j['accessors']) - 1

def reduce(ms, budget):
    """game version of a list of meshes: same vertices, fewer triangles"""
    import subprocess, tempfile, os, json
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'j'); jobs = []; raw = b''
        for m in ms:
            a, b, c = m.V[m.F[:, 0]], m.V[m.F[:, 1]], m.V[m.F[:, 2]]; F = m.F[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
            jobs.append(dict(n=len(m.V), m=F.size, prio=getattr(m, 'prio', 1.) if len(F) > 60 else 0)); raw += m.V.astype('f4').tobytes() + np.hstack([m.N, m.UV]).astype('f4').tobytes() + F.astype('u4').tobytes()
        open(f, 'wb').write(raw); json.dump(dict(budget=budget, parts=jobs), open(f + '.json', 'w'))
        subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lod.mjs'), f], check=True); r = np.fromfile(f + '.out', 'u4').astype(int); ln = json.load(open(f + '.len'))
    out = []
    for m, F in zip(ms, np.split(r, np.cumsum(ln)[:-1])): q = m.copy(); q.F = F.reshape(-1, 3); out.append(q)
    return out

def write(path, parts, materials, images, chains, exprs, meta, lod=None):
    """parts: {mesh name: [Mesh,...]} already un-posed with W; materials: list of dict(name, tex, ...)
    chains: [(name, parent, [points], opts)] ; exprs: {preset: {morph: weight}}"""
    w = Writer(); j = w.j
    B = rig.bones(); names = list(B); pos = {n: rig.unpose_points(np.array(p, float), par_bone(n)) for n, (_, p) in B.items()}
    par = {n: p for n, (p, _) in B.items()}
    springs = []
    for name, parent, pts, opt in chains:
        p = parent; ids = []
        for k, q in enumerate(pts):
            n = f'{name}_{k}'; names.append(n); pos[n] = rig.unpose_points(np.array(q, float), parent); par[n] = p; p = n; ids.append(n)
        springs.append((name, ids, opt))
    idx = {n: i for i, n in enumerate(names)}
    nodes = [{'name': n, 'translation': (pos[n] - (pos[par[n]] if par[n] else 0)).tolist()} for n in names]
    for n in names:
        if par[n]: nodes[idx[par[n]]].setdefault('children', []).append(idx[n])
    ends = {ids[-1] for _, ids, _ in springs}
    joints = [i for i, n in enumerate(names) if n not in ends]; jmap = {names[i]: k for k, i in enumerate(joints)}
    ibm = np.tile(np.eye(4, dtype='f4'), (len(joints), 1, 1))
    for k, i in enumerate(joints): ibm[k, 3, :3] = -pos[names[i]]
    j['images'] = []; tex = {}
    for k, im in images.items():
        b = io.BytesIO(); im.save(b, 'PNG', optimize=False, compress_level=9); tex[k] = len(j['images'])
        j['images'].append({'name': k, 'bufferView': w.view(b.getvalue()), 'mimeType': 'image/png'})
    j['samplers'] = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]
    j['textures'] = [{'sampler': 0, 'source': i} for i in range(len(j['images']))]
    j['materials'] = []; mid = {}
    for m in materials:
        mid[m['name']] = len(j['materials']); t = {'index': tex[m['tex']]}
        d = {'name': m['name'], 'pbrMetallicRoughness': {'baseColorTexture': t, 'metallicFactor': 0.0, 'roughnessFactor': 0.9}, 'doubleSided': m.get('double', False)}
        if m.get('alpha'): d['alphaMode'] = m['alpha']
        if m.get('alpha') == 'MASK': d['alphaCutoff'] = 0.5
        e = {'specVersion': '1.0', 'transparentWithZWrite': False, 'renderQueueOffsetNumber': m.get('queue', 0), 'shadeColorFactor': m.get('shade', [1, 1, 1]),
             'shadeMultiplyTexture': {'index': tex[m.get('shadetex', m['tex'])]}, 'shadingShiftFactor': m.get('shift', 0.0), 'shadingToonyFactor': m.get('toony', 0.9), 'giEqualizationFactor': 0.9,
             'parametricRimColorFactor': m.get('rim', [0, 0, 0]), 'parametricRimFresnelPowerFactor': m.get('rimpow', 4.0), 'parametricRimLiftFactor': 0.0, 'rimLightingMixFactor': 1.0,
             'outlineWidthMode': 'worldCoordinates' if m.get('outline') else 'none', 'outlineWidthFactor': m.get('outline', 0.0), 'outlineColorFactor': m.get('ocolor', [0, 0, 0]), 'outlineLightingMixFactor': 0.6}
        d['extensions'] = {'VRMC_materials_mtoon': e}; j['materials'].append(d)
    j['meshes'] = []; roots = [idx['Hips']]; mnode = {}; tris = 0; targets = {}
    for pn, ms in parts.items():
        if lod and pn in lod: ms = reduce(ms, lod[pn])
        prims = []; tn = sorted({k for m in ms for k in m.morphs})
        for mat in dict.fromkeys(m.mat for m in ms):
            m = merge([x for x in ms if x.mat == mat])
            # drop degenerate + unused
            a, b, c = m.V[m.F[:, 0]], m.V[m.F[:, 1]], m.V[m.F[:, 2]]
            F = m.F[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
            tris += len(F); used = np.unique(F); re = np.full(len(m.V), -1); re[used] = np.arange(len(used)); F = re[F]
            Wm = np.zeros((len(used), len(joints)))
            for b_, ww in m.W.items(): Wm[:, jmap[b_]] = ww[used]
            top = np.argsort(-Wm, 1)[:, :4]; tw = np.take_along_axis(Wm, top, 1); tw[tw < 1e-3] = 0; tw /= tw.sum(1, keepdims=True); top[tw == 0] = 0
            at = {'POSITION': w.acc(m.V[used].astype('f4'), 'VEC3', mm=True), 'NORMAL': w.acc(nrm(m.N[used]).astype('f4'), 'VEC3'), 'TEXCOORD_0': w.acc(m.UV[used].astype('f4'), 'VEC2'),
                  'JOINTS_0': w.acc(top.astype('u2'), 'VEC4'), 'WEIGHTS_0': w.acc(tw.astype('f4'), 'VEC4')}
            pr = {'attributes': at, 'indices': w.acc(F.astype('u4').ravel(), 'SCALAR', 34963), 'material': mid[mat]}
            if tn: pr['targets'] = [{'POSITION': w.acc(m.morphs.get(k, np.zeros_like(m.V))[used].astype('f4'), 'VEC3', mm=True)} for k in tn]
            prims.append(pr)
        me = {'name': pn, 'primitives': prims}
        if tn: me['extras'] = {'targetNames': tn}; me['weights'] = [0.0] * len(tn); targets[pn] = tn
        j['meshes'].append(me); nodes.append({'name': pn, 'mesh': len(j['meshes']) - 1, 'skin': 0}); mnode[pn] = len(nodes) - 1; roots.append(len(nodes) - 1)
    j['skins'] = [{'joints': joints, 'skeleton': idx['Hips'], 'inverseBindMatrices': w.acc(ibm.reshape(-1, 16), 'MAT4', None)}]
    j['nodes'] = nodes; j['scenes'] = [{'name': 'Scene', 'nodes': roots}]; j['scene'] = 0
    human = {n[0].lower() + n[1:]: {'node': idx[n]} for n in B}
    fn = mnode['Face']; preset = {}
    for k, binds in exprs.items():
        e = {'isBinary': False, 'morphTargetBinds': [{'node': fn, 'index': targets['Face'].index(t), 'weight': v} for t, v in binds.items()]}
        if k in ('happy', 'angry', 'sad', 'relaxed', 'surprised'): e['overrideBlink'] = 'block'; e['overrideMouth'] = 'blend'
        preset[k] = e
    rm = lambda o: {'inputMaxValue': 90, 'outputScale': o}
    vrm = {'specVersion': '1.0', 'meta': meta, 'humanoid': {'humanBones': human}, 'expressions': {'preset': preset},
           'lookAt': {'type': 'expression', 'offsetFromHeadBone': [0, 0.075, 0.07], 'rangeMapHorizontalInner': rm(1), 'rangeMapHorizontalOuter': rm(1), 'rangeMapVerticalDown': rm(1), 'rangeMapVerticalUp': rm(1)},
           'firstPerson': {'meshAnnotations': [{'node': i, 'type': 'thirdPersonOnly' if n in ('Face', 'Hair') else 'auto'} for n, i in mnode.items()]}}
    cols, groups = [], {}
    def col(n, off, r, g, tail=None):
        cols.append({'node': idx[n], 'shape': {'capsule': {'offset': off, 'radius': r, 'tail': tail}} if tail else {'sphere': {'offset': off, 'radius': r}}}); groups.setdefault(g, []).append(len(cols) - 1)
    col('Head', [0, 0.09, 0], 0.085, 'head'); col('UpperChest', [0, 0.03, -0.01], 0.085, 'body'); col('Chest', [0, 0, 0], 0.085, 'body')
    for s, L in ((1, 'Left'), (-1, 'Right')):
        col(L + 'UpperArm', [0.03 * s, 0, 0], 0.05, 'arms', [0.2 * s, 0, 0]); col(L + 'UpperLeg', [0, -0.05, 0], 0.075, 'legs', [0, -0.35, 0])
    gi = {g: i for i, g in enumerate(groups)}
    sp = [{'name': n, 'joints': [{'node': idx[i], 'hitRadius': o.get('r', 0.01), 'stiffness': o.get('stiff', 1.5), 'gravityPower': o.get('grav', 0.0), 'gravityDir': [0, -1, 0], 'dragForce': o.get('drag', 0.5)} for i in ids],
           'colliderGroups': [gi[c] for c in o.get('col', [])]} for n, ids, o in springs]
    j['extensions'] = {'VRMC_vrm': vrm, 'VRMC_springBone': {'specVersion': '1.0', 'colliders': cols, 'colliderGroups': [{'name': g, 'colliders': c} for g, c in groups.items()], 'springs': sp}}
    j['extensionsUsed'] = ['VRMC_materials_mtoon', 'VRMC_springBone', 'VRMC_vrm']; j['asset'] = {'version': '2.0', 'generator': 'yohane v2 (numpy)'}
    j['buffers'] = [{'byteLength': len(w.bin)}]
    js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); bb = bytes(w.bin) + b'\0' * (-len(w.bin) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(bb)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(bb), b'BIN\0') + bb)
    print(f'wrote {path}: {tris} tris, {len(joints)} joints, {len(springs)} springs, {(len(js)+len(bb))/1e6:.1f} MB')

def par_bone(n):
    """bone whose un-pose transform moves this joint: its parent chain's (joint sits at the parent's end)"""
    return rig.bones()[n][0] or n
