"""Geometry landmarks of the v2 model (heights in m, design pose) -> measure.json for blender/compare.py."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, glob, pickle, face, body, clothes, build
H = build.HERE; A = lambda m: build.cached(m)[0]
m = {}; hd = face.build(); o = [q for q in A('clothes')['Outfit']]; ac = A('acc')['Outfit']; sh = A('shoes')['Outfit']
up = max(q.V[:, 1].max() for q in ac); P = face.ZERO; t = np.linspace(-1, 1, 201); xu, yu = face.lidxy(P, 1, t, True); xl, yl = face.lidxy(P, 1, t, False)
m.update(cap_top=float(up), floor=float(min(q.V[:, 1].min() for q in sh)), chin=float(hd[0].V[:, 1].min()), eye_z=float((yu.max() + yl.min()) / 2), eye_w=float(np.ptp(xu)), eye_h=float((yu - yl).max()), eye_dx=float(2 * face.EX), iris_d=2 * face.IR, nose_z=1.4390, mouth_z=face.MY, mouth_w=2 * P['mw'])
B = body.LEG(np.linspace(.2, .84, 65)); m['leg_w_prof'] = [[float(y), float(2 * w)] for y, w in zip(np.linspace(.2, .84, 65), B[2])]; m['sock_w_prof'] = [[y, float(2 * (body.LEG(np.array([y]))[2][0] + .0045))] for y in (.18, .2, .22, .24, .26)]
m.update(crop_hem_z=1.139, belt_z=1.036, shorts_hem_z=.824, jacket_hem_z=.770, garter_z=.752, bandage_z=.352, sock_top_z=.266, shoe_top_z=.166, choker_z=1.350, leg_dx=.174)
j = clothes.JB(np.array([.80])); hem = np.concatenate([q.V for q in o]); hem = hem[(hem[:, 1] < .80) & (np.abs(hem[:, 0]) < .23)]; m['jacket_hem_w'] = float(np.ptp(hem[:, 0]))
m['strap_end_z'] = float(min(q.V[:, 1].min() for q in ac if any(k.startswith('Strap') for k in q.W)))
json.dump(m, open(os.path.join(H, 'measure.json'), 'w'), indent=1)
