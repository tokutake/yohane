"""Build the whole character, rig it and export GLB.
   python3 blender/build.py [out.glb]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mathutils import Vector
import body, head, hair, clothes, accessories as acc, rig as rigmod

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'character_blender.glb')

def trim_hidden(b):
    import bmesh
    bm = bmesh.new(); bm.from_mesh(b.data)
    kill = [f for f in bm.faces if f.calc_center_median().z < 0.14]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(b.data); bm.free()

def build():
    reset()
    b = body.build_body(); b.name = 'Body'
    set_mat(b, material('skin', 0xf7e4dc, 0.6))
    h, face, ears = head.build_head()
    strands, scalp, hshell = hair.build_hair(h)
    M = clothes.mats()
    top = clothes.build_top(b, M); shorts = clothes.build_shorts(b, M); belt = clothes.build_belt(b, M)
    socks = clothes.build_socks(b, M); garter = clothes.build_garter(b, M); bandage = clothes.build_bandage(b, M)
    jacket = clothes.build_jacket(M); hood = clothes.build_hood(M, b, jacket); strings = clothes.build_drawstrings(M)
    straps = clothes.build_straps(M)
    choker = clothes.build_choker(b)
    cap = acc.build_cap(); phones = acc.build_headphones()
    acc.tuck_hair_under_cap(strands); acc.tuck_hair_under_cap(scalp, 0.008)
    head.apply_head_xf([h, face, scalp, strands, hshell] + ears + cap)
    # the hood is an open shell: drape against a closed hull of it so hair lies on top
    import bmesh
    hull = hood.copy(); hull.data = hood.data.copy(); bpy.context.scene.collection.objects.link(hull)
    bm = bmesh.new(); bm.from_mesh(hull.data)
    ch = bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=[g for g in ch['geom_interior'] + ch['geom_unused'] if isinstance(g, bmesh.types.BMVert)], context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(hull.data); bm.free()
    hair.drape_strands(strands, [jacket, hull]); hair.drape_follow(hshell); hair.push_behind(hshell, [jacket, hull], 0.003); hair.clamp_under(hshell, strands)
    bpy.data.objects.remove(hull)
    trim_hidden(b)
    shoes = {sd: acc.build_sneaker(sd, Vector((0.098 * sd, 0.012, 0.085))) for sd in (1, -1)}

    for o in bpy.data.objects:
        if o.type == 'MESH':
            t = sum(len(p.vertices) - 2 for p in o.data.polygons)
            if t > 3000: print('OUT tris', o.name, t)
    body.apply_body_xf([o for o in bpy.data.objects if o.type == 'MESH'])
    import measure
    measure.dump(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure.json'), body=b, head=h, strands=strands, cap=cap, top=top, shorts=shorts,
                 socks=socks, jacket=jacket, belt=belt, garter=garter, bandage=bandage, straps=straps, shoes=shoes, choker=choker)
    # ---------- rig ----------
    rig, strap_bones = rigmod.build_armature(straps)
    rigmod.skin_body(rig, b)
    for o in [top, shorts, socks, jacket] + garter + bandage:
        rigmod.add_armature_mod(o, rig)
        remap = {'LeftUpperLeg': 'Hips', 'RightUpperLeg': 'Hips'} if o is jacket else None
        rigmod.transfer_weights(b, o, remap)
    if True:  # jacket hem: no leg influence; sleeves from arms
        pass
    head_objs = [h, face, scalp] + ears + cap
    for o in head_objs:
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, lambda p: {'Head': 1.0})
    for o in (strands, hshell):
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, rigmod.hair_weight_fn(rig))
    for o in belt:
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, lambda p: {'Hips': 1.0})
    for o in phones + [hood] + strings:
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, lambda p: {'UpperChest': 1.0})
    for o in choker:
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, lambda p: {'Neck': 1.0})
    for sd, objs in shoes.items():
        bn = 'LeftFoot' if sd > 0 else 'RightFoot'
        for o in objs:
            rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, lambda p, bn=bn: {bn: 1.0})
    for o in straps:
        key = o.name.replace('StrapBuckle', 'Strap')
        names, t, bt, _ = strap_bones[key]
        def fn(p, names=names, t=t, bt=bt):
            f = (t - p.z) / max(1e-4, t - bt)
            if f < 0.5: return {names[0]: 1.0}
            return {names[1]: 1.0}
        rigmod.add_armature_mod(o, rig); rigmod.set_weights(o, fn)

    # ---------- merge into game-friendly meshes ----------
    def join(objs, name):
        objs = [o for o in objs if o]
        select_only(objs[0])
        for o in objs[1:]: o.select_set(True)
        bpy.ops.object.join()
        o = bpy.context.active_object; o.name = name; o.data.name = name
        return o
    face_obj = join([face], 'Face')
    hair_obj = join([strands, scalp, hshell], 'Hair')
    if not b.data.uv_layers:
        uvb = b.data.uv_layers.new(name='UVMap')
        for d in uvb.data: d.uv = (0.5, 0.5)
    body_obj = join([b, h] + ears, 'Body')
    # thin pieces (drawstrings, straps, belt, garters, headphones, choker) get a 'keep' group before the
    # join so the collapse decimation below leaves them alone (its short edges would eat them)
    thin = belt + garter + bandage + strings + straps + phones + choker
    for o in thin:
        g = o.vertex_groups.new(name='keep'); g.add(range(len(o.data.vertices)), 1.0, 'REPLACE')
    outfit = join([top, shorts, socks, jacket, hood] + belt + garter + bandage + strings + straps + cap + phones + choker + shoes[1] + shoes[-1], 'Outfit')
    for o in (face_obj, hair_obj, body_obj, outfit):
        # keep 4 strongest influences, normalised (game engines expect <=4)
        select_only(o)
        # BONE_DEFORM: the temporary 'keep' group must not take a weight slot or dilute the bone weights
        bpy.ops.object.vertex_group_limit_total(group_select_mode='BONE_DEFORM', limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode='BONE_DEFORM', lock_active=False)
    import atlas
    atlas.build_atlas([body_obj], 'skin', size=1024)
    atlas.build_atlas([face_obj], 'face_parts', size=512)
    atlas.build_atlas([hair_obj], 'hair', size=512)
    atlas.build_atlas([outfit], 'outfit', size=2048)
    # collapse the outfit to 70% except the thin pieces: split those off by their 'keep' group, collapse the
    # rest (max surface deviation ~0.5 mm on a 1.58 m model), join them back. Thin parts stay exact.
    import bmesh
    me = outfit.data
    kidx = outfit.vertex_groups['keep'].index
    thin_v = {v.index for v in me.vertices if any(g.group == kidx and g.weight > 0.5 for g in v.groups)}
    thin_f = {p.index for p in me.polygons if all(i in thin_v for i in p.vertices)}
    rest_f = {p.index for p in me.polygons} - thin_f
    def keep_faces(obj, keep):
        bm = bmesh.new(); bm.from_mesh(obj.data); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in keep], context='FACES')
        bm.to_mesh(obj.data); bm.free()
    thin_obj = outfit.copy(); thin_obj.data = me.copy(); thin_obj.name = 'OutfitThin'
    bpy.context.scene.collection.objects.link(thin_obj)
    keep_faces(thin_obj, thin_f)
    keep_faces(outfit, rest_f)
    bpy.context.view_layer.objects.active = outfit; select_only(outfit)
    dec = outfit.modifiers.new('dec', 'DECIMATE'); dec.decimate_type = 'COLLAPSE'; dec.ratio = 0.7; dec.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=dec.name)
    select_only(thin_obj); outfit.select_set(True); bpy.context.view_layer.objects.active = outfit
    bpy.ops.object.join()
    outfit = bpy.context.active_object
    outfit.vertex_groups.remove(outfit.vertex_groups['keep'])
    select_only(outfit)
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in (face_obj, hair_obj, body_obj, outfit))
    print('OUT triangles:', tris, 'bones:', len(rig.data.bones))
    return rig

if __name__ == '__main__':
    build()
    bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_morph=True, export_skins=True, export_animations=False)
    print('OUT wrote', OUT)
