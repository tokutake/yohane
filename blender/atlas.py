"""Texture atlasing: collapse every material on a mesh into ONE material with a
packed atlas. Textured materials keep their image (placed in a rect, UVs
remapped); flat-colour materials become small palette cells."""
import bpy, math
import numpy as np
from common import srgb_to_lin

def _mat_info(m):
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    tex = next((n for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image), None)
    if tex:
        img = tex.image
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)   # bottom-up rows
        return ('tex', px)
    c = bsdf.inputs['Base Color'].default_value
    lin = np.array(c[:3])
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return ('col', np.clip(srgb, 0, 1))

def build_atlas(objs, name, size=2048, cell=16, pad=0):
    """objs: meshes that will share the atlas material."""
    mats = []
    for o in objs:
        for m in o.data.materials:
            if m and m not in mats: mats.append(m)
    info = {m.name: _mat_info(m) for m in mats}
    atlas = np.zeros((size, size, 4), dtype=np.float32); atlas[..., 3] = 1
    rects = {}
    # shelf-pack textures, biggest first
    texs = sorted([n for n, (k, _) in info.items() if k == 'tex'], key=lambda n: -info[n][1].shape[0] * info[n][1].shape[1])
    x = y = shelf = 0
    for n in texs:
        px = info[n][1]; h, w = px.shape[:2]
        if x + w > size: x = 0; y += shelf; shelf = 0
        assert y + h <= size, f'atlas {name} overflow: ' + str([(k, info[k][1].shape[:2]) for k in texs])
        atlas[y:y + h, x:x + w] = px
        # bleed edges into padding to avoid seams with mip-mapping
        if x + w + pad <= size: atlas[y:y + h, x + w:x + w + pad] = px[:, -1:]
        if y + h + pad <= size: atlas[y + h:y + h + pad, x:x + w] = px[-1:, :]
        rects[n] = (x, y, w, h)
        x += w + (pad if x + w + pad < size else 0); shelf = max(shelf, h + (pad if y + h + pad < size else 0))
    # palette cells for flat colours
    cols = [n for n, (k, _) in info.items() if k == 'col']
    if cols:
        # any free cell of the atlas (gaps next to / below smaller textures too)
        used = np.zeros((size // cell, size // cell), bool)
        for r in rects.values():
            rx, ry, rw, rh = r
            used[ry // cell:-(-(ry + rh + pad) // cell), rx // cell:-(-(rx + rw + pad) // cell)] = True
        slots = [(cx * cell, cy * cell) for cy in range(size // cell) for cx in range(size // cell) if not used[cy, cx]]
        assert len(cols) <= len(slots), f'atlas {name} palette overflow'
        for i, n in enumerate(cols):
            cx, cy = slots[i]
            atlas[cy:cy + cell, cx:cx + cell, :3] = info[n][1]
            rects[n] = ('col', cx + cell / 2, cy + cell / 2)
    img = bpy.data.images.new(name + '_atlas', size, size, alpha=False)
    img.pixels.foreach_set(atlas.ravel()); img.pack()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree; bsdf = nt.nodes.get('Principled BSDF')
    t = nt.nodes.new('ShaderNodeTexImage'); t.image = img
    nt.links.new(t.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.8
    for o in objs:
        me = o.data
        uv = me.uv_layers.active or me.uv_layers.new(name='UVMap')
        keep = uv.name
        for other in [l.name for l in me.uv_layers if l.name != keep]:
            me.uv_layers.remove(me.uv_layers[other])
        uv = me.uv_layers[keep]; uv.active = True; uv.active_render = True
        slot = [m.name if m else None for m in me.materials]
        for p in me.polygons:
            r = rects[slot[p.material_index]]
            for li in p.loop_indices:
                if r[0] == 'col':
                    uv.data[li].uv = (r[1] / size, r[2] / size)
                else:
                    rx, ry, rw, rh = r
                    u, v = uv.data[li].uv
                    u = min(max(u, 0.0), 1.0); v = min(max(v, 0.0), 1.0)
                    uv.data[li].uv = ((rx + 0.5 + u * (rw - 1)) / size, (ry + 0.5 + v * (rh - 1)) / size)
        me.materials.clear(); me.materials.append(mat)
        for p in me.polygons: p.material_index = 0
    return mat
