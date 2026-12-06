"""Numeric comparison with the reference sheet (front view).
Reference values are pixel positions measured by hand on the front panel of the
reference sheet (the image itself is not in the repository). Everything is
turned into ratios so the two can be compared without a common scale:
  heights -> fraction of full height (cap top = 0, sole = 1)
  face    -> fraction of head height (cap top .. chin)
usage: python3 blender/compare.py [blender/measure.json]"""
import json, sys, os

REF = dict(cap_top=31, floor=497, chin=99.5, eye_y=77.5, eye_w=12.75, eye_h=4.8, eye_dx=24.5, iris_d=7.0,
           nose_y=83, mouth_y=91.3, mouth_w=6.5, face_w_861=27.0, face_w_934=16.5, face_w_eye=31.0, cap_w=53.0, brim_y=57.5,
           choker_y=108, shoulder_y=130, crop_hem_y=169, belt_y=198, shorts_hem_y=260, jacket_hem_y=266,
           jacket_hem_w=107, garter_y=281, strap_end_y=360, bandage_y=396, sock_top_y=419, shoe_top_y=442, leg_dx=50,
           # single-leg width (px) at a height (px), read off the magnified grid
           # full silhouette width / height at fractions of the height (measured on the sheet's
           # front panel by background difference); fingertip height (fraction)
           sil_w=[(0.22, 0.223), (0.26, 0.292), (0.30, 0.303), (0.34, 0.324), (0.38, 0.371), (0.42, 0.427), (0.46, 0.423), (0.50, 0.438)],
           fingertip=0.543,
           sock_w=[(425, 15.0), (435, 15.0)],
           leg_w=[(300, 28.8), (320, 23.0), (340, 18.3), (360, 21.7), (380, 22.7), (400, 17.5), (415, 15.0)])

def rows(m):
    T = m['cap_top'] - m['floor']; Hh = m['cap_top'] - m['chin']
    rT = REF['floor'] - REF['cap_top']; rH = REF['chin'] - REF['cap_top']
    fh = lambda z: (m['cap_top'] - z) / T          # model height fraction
    rh = lambda y: (y - REF['cap_top']) / rT
    fH = lambda z: (m['cap_top'] - z) / Hh         # within head
    rHf = lambda y: (y - REF['cap_top']) / rH
    out = [
        ('face', 'head height / total height', Hh / T, rH / rT),
        ('face', 'cap brim edge (head, from top)', fH(m['vis_brim_z']), rHf(REF['brim_y'])),
        ('face', 'eye line (head, from top)', fH(m['eye_z']), rHf(REF['eye_y'])),
        ('face', 'nose (head)', fH(m['nose_z']), rHf(REF['nose_y'])),
        ('face', 'mouth (head)', fH(m['mouth_z']), rHf(REF['mouth_y'])),
        ('face', 'eye width / head h', m['eye_w'] / Hh, REF['eye_w'] / rH),
        ('face', 'eye opening h / head h', m['eye_h'] / Hh, REF['eye_h'] / rH),
        ('face', 'eye aspect (h/w)', m['eye_h'] / m['eye_w'], REF['eye_h'] / REF['eye_w']),
        ('face', 'eye centre spacing / head h', m['eye_dx'] / Hh, REF['eye_dx'] / rH),
        ('face', 'iris diameter / head h', m['iris_d'] / Hh, REF['iris_d'] / rH),
        ('face', 'mouth width / head h', m['mouth_w'] / Hh, REF['mouth_w'] / rH),
        ('face', 'visible face w @eye / head h', m['vis_face_w_eye'] / Hh, REF['face_w_eye'] / rH),
        ('face', 'visible face w @86% / head h', m['vis_face_w_861'] / Hh, REF['face_w_861'] / rH),
        ('face', 'visible face w @93% / head h', m['vis_face_w_934'] / Hh, REF['face_w_934'] / rH),
        ('face', 'cap width / head h', m['vis_cap_w'] / Hh, REF['cap_w'] / rH),
        ('body', 'choker', fh(m['choker_z']), rh(REF['choker_y'])),
        # shoulder top is not compared: the model is measured in T-pose, the sheet has arms down
        ('body', 'crop top hem', fh(m['crop_hem_z']), rh(REF['crop_hem_y'])),
        ('body', 'belt', fh(m['belt_z']), rh(REF['belt_y'])),
        ('body', 'shorts hem', fh(m['shorts_hem_z']), rh(REF['shorts_hem_y'])),
        ('body', 'jacket hem', fh(m['jacket_hem_z']), rh(REF['jacket_hem_y'])),
        ('body', 'jacket hem width / total h', m['jacket_hem_w'] / T, REF['jacket_hem_w'] / rT),
        ('body', 'garter', fh(m['garter_z']), rh(REF['garter_y'])),
        ('body', 'strap ends', fh(m['strap_end_z']), rh(REF['strap_end_y'])),
        ('body', 'bandage', fh(m['bandage_z']), rh(REF['bandage_y'])),
        ('body', 'sock top', fh(m['sock_top_z']), rh(REF['sock_top_y'])),
        ('body', 'shoe top', fh(m['shoe_top_z']), rh(REF['shoe_top_y'])),
        ('body', 'leg spacing / total h', m['leg_dx'] / T, REF['leg_dx'] / rT),
    ]
    import numpy as np
    pz = np.array([p[0] for p in m['leg_w_prof']]); pw = np.array([p[1] for p in m['leg_w_prof']])
    for y, w in REF['leg_w']:
        z = m['cap_top'] - rh(y) * T
        out.append(('legs', f'leg width @{rh(y):.2f} of height', float(np.interp(z, pz, pw)) / T, w / rT))
    pz = np.array([p[0] for p in m['sock_w_prof']]); pw = np.array([p[1] for p in m['sock_w_prof']])
    for y, w in REF['sock_w']:
        z = m['cap_top'] - rh(y) * T
        out.append(('legs', f'sock width @{rh(y):.2f} of height', float(np.interp(z, pz, pw)) / T, w / rT))
    if 'sil_w' in m:
        for (f, w), (_, rw) in zip(m['sil_w'], REF['sil_w']):
            out.append(('sil', f'silhouette width @{f:.2f}', w, rw))
        out.append(('sil', 'fingertip height', m['fingertip'], REF['fingertip']))
    return out

def main():
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'measure.json')
    m = json.load(open(p))
    R = rows(m)
    print(f"{'group':5} {'metric':32} {'model':>7} {'ref':>7} {'diff%':>7}")
    errs = {'face': [], 'body': [], 'legs': [], 'sil': []}
    for g, name, a, b in R:
        d = (a - b) / b * 100
        errs[g].append(abs(d))
        flag = '' if abs(d) <= 5 else ' *' if abs(d) <= 10 else ' **'
        print(f"{g:5} {name:32} {a:7.3f} {b:7.3f} {d:+7.1f}{flag}")
    for g, e in errs.items():
        if not e: continue
        print(f"{g}: mean |diff| {sum(e)/len(e):.1f}%  max {max(e):.1f}%  within 5%: {sum(x <= 5 for x in e)}/{len(e)}")

if __name__ == '__main__':
    main()
