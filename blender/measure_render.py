"""Render-based measurements (what is actually visible, like on the reference):
visible skin width of the face at given heights and the cap silhouette width.
usage: python3 measure_render.py front_head.png measure.json  (render made with
cam 0,ZC,5,0,ZC,0 ortho=OH, size W x H css px at DPR 2; ZC/OH in measure.json args)"""
import sys, json
import numpy as np
from PIL import Image

def run(png, mjson, zc, oh):
    m = json.load(open(mjson))
    im = np.asarray(Image.open(png).convert('RGB')).astype(float)
    Hpx, Wpx = im.shape[:2]
    s = Hpx / oh                                   # px per metre
    row = lambda z: int(round(Hpx / 2 - (z - zc) * s))
    skin = np.array([247, 228, 220]); 
    def is_skin(px):   # lit or shaded skin: warm, light
        r, g, b = px[..., 0], px[..., 1], px[..., 2]
        return (r > 200) & (r - b > 12) & (r - g > 4) & (g > 160)
    Hh = m['cap_top'] - m['chin']
    out = {}
    for name, f in (('vis_face_w_eye', None), ('vis_face_w_861', 0.861), ('vis_face_w_934', 0.934)):
        z = m['eye_z'] - 0.008 if f is None else m['cap_top'] - f * Hh
        r = row(z)
        mask = is_skin(im[r - 1:r + 2]).any(axis=0)
        xs = np.where(mask)[0]
        if len(xs) == 0: out[name] = 0; continue
        c = Wpx // 2
        xs = xs[np.abs(xs - c) < 0.1 * s]          # face region; gaps (hair strands, eyes) allowed
        L, R = xs.min(), xs.max()
        out[name] = (R - L + 1) / s
    # cap: dark pixels in the band above the brow
    dark = (im.sum(axis=2) < 200)
    best = 0
    for z in np.linspace(m['cap_top'] - 0.3 * Hh, m['cap_top'] - 0.05 * Hh, 30):
        xs = np.where(dark[row(z)])[0]
        if len(xs): best = max(best, xs.max() - xs.min() + 1)
    out['vis_cap_w'] = best / s
    # brim: lowest dark pixel of the cap on the centre line (cap_top downward)
    c = Wpx // 2 + int(0.025 * s); r = row(m['cap_top']) + 2
    col = dark[:, c - 2:c + 3].any(axis=1)
    gap = int(0.015 * s)
    while r < Hpx - gap and not col[r]: r += 1
    while r < Hpx - gap and col[r:r + gap].any(): r += 1
    out['vis_brim_z'] = zc + (Hpx / 2 - r) / s
    m.update(out); json.dump(m, open(mjson, 'w'), indent=1)
    return out

SIL_FRACS = [0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50]

def run_body(png, mjson):
    """full-body front render on a green key: silhouette width at fractions of the
    height (cap top = 0, sole = 1), and the fingertip height"""
    m = json.load(open(mjson))
    a = np.asarray(Image.open(png).convert('RGB')).astype(int)
    key = (a[..., 1] > 200) & (a[..., 0] < 80) & (a[..., 2] < 80)
    ys, xs = np.where(~key); top, bot = ys.min(), ys.max(); H = bot - top
    out = {'sil_w': []}
    for f in SIL_FRACS:
        c = np.where(~key[int(top + f * H)])[0]
        out['sil_w'].append([f, float((c.max() - c.min() + 1) / H)])
    side = ~key[:, :xs.min() + int(0.04 * H)]
    out['fingertip'] = float((np.where(side.any(axis=1))[0].max() - top) / H)
    m.update(out); json.dump(m, open(mjson, 'w'), indent=1)
    return out

if __name__ == '__main__':
    if sys.argv[1] == 'body':
        print(run_body(sys.argv[2], sys.argv[3]))
    else:
        print(run(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])))
