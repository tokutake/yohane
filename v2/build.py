import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import *
import rig, face, tex, vrm
HERE = os.path.dirname(os.path.abspath(__file__))
META = {'name': 'Street Girl v2', 'version': '0.2', 'authors': ['yohane project'], 'licenseUrl': 'https://vrm.dev/licenses/1.0/', 'avatarPermission': 'onlyAuthor', 'allowExcessivelyViolentUsage': False,
        'allowExcessivelySexualUsage': False, 'commercialUsage': 'personalNonProfit', 'allowPoliticalOrReligiousUsage': False, 'allowAntisocialOrHateUsage': False, 'creditNotation': 'required', 'allowRedistribution': False, 'modification': 'prohibited'}
LITE = {'Body': 10600, 'Outfit': 33000, 'Hair': 18500}             # triangle budget of the game version (the face keeps full detail)
PRIO = {'shoes': .5, 'acc': .8, 'clothes': .75}                                   # layered / small parts may deviate less
DEPS = {'body': 'core sdf rig tex', 'clothes': 'core sdf rig tex atlas body outfit_tex', 'shoes': 'core sdf rig atlas body clothes', 'acc': 'core sdf rig atlas body clothes shoes', 'hair': 'core rig tex face body clothes sdf'}
def cached(mod):
    """re-run a part only when its sources changed"""
    import hashlib, pickle, tempfile
    h = hashlib.sha1(b''.join(open(os.path.join(HERE, f + '.py'), 'rb').read() for f in [mod] + DEPS[mod].split())).hexdigest(); f = os.path.join(tempfile.gettempdir(), f'yohane_{mod}_{h}.pkl')
    if not os.path.exists(f): r = __import__(mod).build({}); pickle.dump(r, open(f + str(os.getpid()), 'wb')); os.replace(f + str(os.getpid()), f)
    return pickle.load(open(f, 'rb'))
def main():
    only = set(sys.argv[1:]); t0 = time.time(); parts = {'Face': face.build()}
    images = {'skin': None, 'eye': tex.eye_sheet()}; images['skin'] = tex.img(tex.skin_sheet())
    mats = [dict(name='skin', tex='skin', shade=[.93, .76, .80], shift=-.12, toony=.88, outline=.0007, ocolor=[.30, .13, .17], rim=[.10, .07, .12]),
            dict(name='face_in', tex='eye'), dict(name='face_decal', tex='eye', alpha='BLEND', double=True)]
    chains = []; mods = [m for m in DEPS if not only or m in only]; from concurrent.futures import ProcessPoolExecutor; pool = ProcessPoolExecutor(3); res = {m: pool.submit(cached, m) for m in mods}
    for mod in ('body', 'clothes', 'shoes', 'acc', 'hair'):
        if only and mod not in only: continue
        p, im, mt, ch = res[mod].result(); images.update(im); mats += [x for x in mt if x['name'] not in {y['name'] for y in mats}]; chains += ch
        for q in sum(p.values(), []): q.prio = PRIO.get(mod, 1.)
        for k, v in p.items(): parts.setdefault(k, []).extend(v)
        print(mod, round(time.time() - t0, 1), 's', {k: sum(len(q.F) for q in v) for k, v in p.items()})
    for ms in parts.values():
        for m in ms:
            if m.N is None: m.N = m.normals()
            rig.unpose(m)
    vrm.write(os.path.join(HERE, 'character_v2.vrm'), parts, mats, images, chains, face.PRESET, META); vrm.write(os.path.join(HERE, 'character_v2_lite.vrm'), parts, mats, images, chains, face.PRESET, META, lod=LITE); print('total', round(time.time() - t0, 1), 's')
if __name__ == "__main__": main()
