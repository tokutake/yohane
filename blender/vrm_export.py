"""Convert the rigged GLB from build.py into a VRM 1.0 file.

Adds: VRMC_vrm (meta, humanoid, expressions, lookAt), VRMC_springBone
(hair / strap physics with colliders) and VRMC_materials_mtoon (toon shading
with outlines). Humanoid bone nodes are normalised to identity rotation and
inverse bind matrices are recomputed so every VRM loader sees a clean T-pose.

   python3 blender/vrm_export.py in.glb out.vrm
"""
import json, struct, sys
import numpy as np

def read_glb(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'glTF'
    off = 12; js = None; bin_ = b''
    while off < len(d):
        ln, typ = struct.unpack('<I4s', d[off:off + 8])
        chunk = d[off + 8:off + 8 + ln]
        if typ == b'JSON': js = json.loads(chunk)
        elif typ == b'BIN\x00': bin_ = bytearray(chunk)
        off += 8 + ln
    return js, bin_

def write_glb(path, js, bin_):
    j = json.dumps(js, separators=(',', ':')).encode()
    j += b' ' * ((4 - len(j) % 4) % 4)
    bin_ = bytes(bin_) + b'\0' * ((4 - len(bin_) % 4) % 4)
    total = 12 + 8 + len(j) + 8 + len(bin_)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j)
        f.write(struct.pack('<I4s', len(bin_), b'BIN\x00')); f.write(bin_)

def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def local_mat(n):
    M = np.eye(4)
    if 'matrix' in n: return np.array(n['matrix']).reshape(4, 4).T
    R = quat_to_mat(n.get('rotation', [0, 0, 0, 1])) @ np.diag(n.get('scale', [1, 1, 1]))
    M[:3, :3] = R; M[:3, 3] = n.get('translation', [0, 0, 0])
    return M

def main(src, dst):
    js, bin_ = read_glb(src)
    nodes = js['nodes']
    name2i = {n.get('name'): i for i, n in enumerate(nodes)}
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get('children', []): parent[c] = i
    world = {}
    def W(i):
        if i not in world:
            world[i] = (W(parent[i]) if i in parent else np.eye(4)) @ local_mat(nodes[i])
        return world[i]
    for i in range(len(nodes)): W(i)

    # ---------- normalise joints: identity rotation/scale, translation only ----------
    skin = js['skins'][0]
    joints = skin['joints']
    jset = set(joints)
    for i in joints:
        p = parent.get(i)
        pw = world[p][:3, 3] if p is not None and p in jset else (world[p][:3, 3] if p is not None else np.zeros(3))
        n = nodes[i]
        for k in ('rotation', 'scale', 'matrix'): n.pop(k, None)
        n['translation'] = (world[i][:3, 3] - pw).tolist()
    # parents of the root joint must stay identity-free of rotation too
    for i in joints:
        p = parent.get(i)
        if p is not None and p not in jset:
            assert np.allclose(world[p][:3, :3], np.eye(3), atol=1e-5), 'armature root has rotation'
    # recompute inverse bind matrices
    acc = js['accessors'][skin['inverseBindMatrices']]
    bv = js['bufferViews'][acc['bufferView']]
    base = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    for k, i in enumerate(joints):
        M = np.eye(4); M[:3, 3] = world[i][:3, 3]
        # accumulate root (non-joint) ancestors' translation (identity rotation asserted above)
        ibm = np.linalg.inv(M).T.astype(np.float32).ravel()   # column-major
        bin_[base + k * 64: base + k * 64 + 64] = ibm.tobytes()

    # ---------- add spring-bone tail nodes ----------
    def add_tail(i):
        p = parent[i]
        d = np.array(nodes[i]['translation'])
        t = {'name': nodes[i]['name'] + '_end', 'translation': (d * 0.7).tolist()}
        nodes.append(t); ti = len(nodes) - 1
        nodes[i].setdefault('children', []).append(ti)
        return ti

    # ---------- humanoid ----------
    human = {}
    for n, i in name2i.items():
        if n is None or i not in jset: continue
        if n.startswith(('Hair', 'Strap')): continue
        human[n[0].lower() + n[1:]] = {'node': i}

    # ---------- expressions ----------
    face_node = next(i for i, n in enumerate(nodes) if 'mesh' in n and js['meshes'][n['mesh']]['name'] == 'Face')
    targets = js['meshes'][nodes[face_node]['mesh']]['extras']['targetNames']
    tmap = {'blink': 'blink', 'blinkLeft': 'blink_L', 'blinkRight': 'blink_R', 'happy': 'happy', 'angry': 'angry',
            'sad': 'sad', 'relaxed': 'relaxed', 'surprised': 'surprised', 'aa': 'aa', 'ih': 'ih', 'ou': 'ou',
            'ee': 'ee', 'oh': 'oh', 'lookUp': 'lookUp', 'lookDown': 'lookDown', 'lookLeft': 'lookLeft', 'lookRight': 'lookRight'}
    preset = {}
    for k, t in tmap.items():
        e = {'morphTargetBinds': [{'node': face_node, 'index': targets.index(t), 'weight': 1.0}], 'isBinary': k.startswith('blink')}
        if k in ('happy', 'angry', 'sad', 'relaxed', 'surprised'):
            e['overrideBlink'] = 'block'; e['overrideMouth'] = 'blend'
        if k.startswith('look'):
            e['isBinary'] = False
        preset[k] = e
    preset['neutral'] = {'morphTargetBinds': []}

    head_i = name2i['Head']
    vrm = {
        'specVersion': '1.0',
        'meta': {
            'name': 'Street Girl', 'version': '0.1', 'authors': ['yohane project'],
            'licenseUrl': 'https://vrm.dev/licenses/1.0/',
            'avatarPermission': 'onlyAuthor', 'allowExcessivelyViolentUsage': False, 'allowExcessivelySexualUsage': False,
            'commercialUsage': 'personalNonProfit', 'allowPoliticalOrReligiousUsage': False, 'allowAntisocialOrHateUsage': False,
            'creditNotation': 'required', 'allowRedistribution': False, 'modification': 'prohibited',
        },
        'humanoid': {'humanBones': human},
        'expressions': {'preset': preset},
        'lookAt': {'type': 'expression', 'offsetFromHeadBone': [0, 0.045, 0.07],
                   'rangeMapHorizontalInner': {'inputMaxValue': 90, 'outputScale': 1}, 'rangeMapHorizontalOuter': {'inputMaxValue': 90, 'outputScale': 1},
                   'rangeMapVerticalDown': {'inputMaxValue': 90, 'outputScale': 1}, 'rangeMapVerticalUp': {'inputMaxValue': 90, 'outputScale': 1}},
        'firstPerson': {'meshAnnotations': [{'node': i, 'type': 'thirdPersonOnly' if js['meshes'][n['mesh']]['name'] in ('Face', 'Hair') else 'auto'}
                                            for i, n in enumerate(nodes) if 'mesh' in n]},
    }

    # ---------- spring bones ----------
    colliders, groups = [], {}
    def collider(node, offset, radius, group, tail=None):
        shape = {'capsule': {'offset': offset, 'radius': radius, 'tail': tail}} if tail else {'sphere': {'offset': offset, 'radius': radius}}
        colliders.append({'node': name2i[node], 'shape': shape})
        groups.setdefault(group, []).append(len(colliders) - 1)
    collider('Head', [0, 0.06, 0], 0.1, 'body')
    collider('Neck', [0, 0.0, -0.02], 0.07, 'body')
    collider('UpperChest', [0, -0.02, -0.03], 0.11, 'body')
    collider('Chest', [0, -0.04, -0.03], 0.12, 'body')
    collider('Hips', [0, -0.02, -0.03], 0.14, 'body', [0, 0.1, -0.03])
    for s, S in ((1, 'Left'), (-1, 'Right')):
        collider(S + 'UpperArm', [0, 0, 0], 0.09, 'arms', [0.25 * s, 0, 0])
        collider(S + 'UpperLeg', [0, -0.05, 0], 0.09, 'legs', [0, -0.3, 0])
    cg_list = [{'name': k, 'colliders': v} for k, v in groups.items()]
    cg_index = {k: i for i, k in enumerate(groups)}
    springs = []
    def chain(prefix, n, stiff, grav, drag, radius, cgs):
        ids = [name2i[f'{prefix}_{k}'] for k in range(n) if f'{prefix}_{k}' in name2i]
        if not ids: return
        ids.append(add_tail(ids[-1]))
        springs.append({'name': prefix, 'joints': [{'node': i, 'hitRadius': radius, 'stiffness': stiff, 'gravityPower': grav,
                                                   'gravityDir': [0, -1, 0], 'dragForce': drag} for i in ids],
                        'colliderGroups': [cg_index[c] for c in cgs]})
    for k in range(5): chain(f'HairBack{k}', 4, 1.2, 0.15, 0.5, 0.02, ['body'])
    for S in ('L', 'R'): chain(f'HairSide{S}', 3, 1.2, 0.15, 0.5, 0.015, ['body'])
    for k in range(20): chain(f'Strap{k}', 2, 0.6, 0.6, 0.35, 0.01, ['legs', 'body'])
    spring = {'specVersion': '1.0', 'colliders': colliders, 'colliderGroups': cg_list, 'springs': springs}

    # ---------- MToon ----------
    def mtoon(m):
        nm = m['name']
        pbr = m.setdefault('pbrMetallicRoughness', {})
        bc = pbr.get('baseColorFactor', [1, 1, 1, 1])
        decal = nm == 'face_parts' or nm in ('eye_white', 'eye_iris', 'eye_lash', 'eye_lash_lower', 'brow', 'mouth_line', 'mouth_inner', 'nose_line')
        skinlike = nm.startswith('skin')
        if decal:
            shade = bc[:3]
        elif skinlike:
            shade = [bc[0] * 0.93, bc[1] * 0.78, bc[2] * 0.8]
        elif nm == 'hair':
            shade = [0.62, 0.55, 0.85]
        else:
            shade = [c * 0.55 + t for c, t in zip(bc[:3], (0.02, 0.0, 0.06))]
        ext = {
            'specVersion': '1.0', 'transparentWithZWrite': False, 'renderQueueOffsetNumber': 0,
            'shadeColorFactor': shade, 'shadingShiftFactor': -0.05 if skinlike else 0.0,
            'shadingToonyFactor': 0.92, 'giEqualizationFactor': 0.9,
            'parametricRimColorFactor': ([0.25, 0.2, 0.35] if nm in ('hair',) or skinlike else [0.1, 0.08, 0.14]) if not decal else [0, 0, 0],
            'parametricRimFresnelPowerFactor': 4.0, 'parametricRimLiftFactor': 0.0, 'rimLightingMixFactor': 1.0,
            'outlineWidthMode': 'none' if decal else 'worldCoordinates',
            'outlineWidthFactor': 0.0 if decal else (0.0008 if skinlike else (0.0007 if nm == 'hair' else 0.0012)),
            'outlineColorFactor': [0.22, 0.14, 0.2] if skinlike else [0.08, 0.06, 0.12],
            'outlineLightingMixFactor': 1.0,
        }
        if 'baseColorTexture' in pbr:
            ext['shadeMultiplyTexture'] = {'index': pbr['baseColorTexture']['index']}
            if not decal and nm != 'hair' and not skinlike:
                ext['shadeColorFactor'] = [0.72, 0.68, 0.82]
            if nm == 'hair':
                ext['shadeColorFactor'] = [0.6, 0.57, 0.76]
                # softer terminator: many overlapping locks make a hard toon edge look ragged
                ext['shadingToonyFactor'] = 0.55; ext['shadingShiftFactor'] = -0.2
            if skinlike:
                ext['shadeColorFactor'] = [0.94, 0.8, 0.82]
        m.setdefault('extensions', {})['VRMC_materials_mtoon'] = ext
        pbr['metallicFactor'] = 0.0
    for m in js['materials']:
        mtoon(m)

    # skinned meshes must be scene roots (glTF validator NODE_SKINNED_MESH_NON_ROOT)
    scene = js['scenes'][js.get('scene', 0)]
    for i, n in enumerate(nodes):
        if 'skin' in n and i in parent:
            p = parent[i]
            nodes[p]['children'].remove(i)
            if not nodes[p]['children']: del nodes[p]['children']
            for k in ('rotation', 'scale', 'matrix', 'translation'): n.pop(k, None)
            scene['nodes'].append(i)
    js.setdefault('extensions', {})['VRMC_vrm'] = vrm
    js['extensions']['VRMC_springBone'] = spring
    used = set(js.get('extensionsUsed', [])) | {'VRMC_vrm', 'VRMC_springBone', 'VRMC_materials_mtoon'}
    js['extensionsUsed'] = sorted(used)
    js['asset']['generator'] = 'yohane procedural pipeline (Blender + custom VRM writer)'
    write_glb(dst, js, bin_)
    print('wrote', dst, 'humanoid bones:', len(human), 'springs:', len(springs), 'materials:', len(js['materials']))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
