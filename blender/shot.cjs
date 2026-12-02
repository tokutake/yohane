// usage: node shot.js <model.glb> <outdir> name=cam[,...] ...   (cam = px,py,pz,tx,ty,tz)
const { chromium } = require('playwright');
const path = require('path'), fs = require('fs');
const root = path.resolve(__dirname, '..');
const [model, outdir, ...shots] = process.argv.slice(2);
const page = /\.vrm$/.test(model) ? 'vrm_viewer.html' : 'viewer.html';
const presets = {
  front: '0,0.85,4.2,0,0.85,0', side: '4.2,0.85,0,0,0.85,0', back: '0,0.85,-4.2,0,0.85,0',
  q: '2.8,1.1,3.2,0,0.85,0', face: '0,1.47,0.75,0,1.46,0', faceq: '0.45,1.48,0.6,0,1.46,0',
  upper: '0,1.15,1.9,0,1.12,0', feet: '0.6,0.3,1.2,0,0.12,0', hand: '0.4,1.4,1.0,0.5,1.3,0',
};
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: +(process.env.W || 600), height: +(process.env.H || 800) }, deviceScaleFactor: +(process.env.DPR || 1) });
  p.on('console', (m) => !/GL Driver/.test(m.text()) && console.log('console:', m.text()));
  p.on('pageerror', (e) => console.log('err:', e.message));
  await p.route('**/*', (r) => {
    const u = r.request().url();
    let f;
    const m = u.match(/three@0\.170\.0\/(.*)$/);
    const mv = u.match(/@pixiv\/three-vrm@[\d.]+\/(.*)$/);
    if (m) f = path.join(root, 'node_modules/three', m[1]);
    else if (mv) f = path.join(root, 'node_modules/@pixiv/three-vrm', mv[1]);
    else if (u.startsWith('http://local/')) f = path.join(root, decodeURIComponent(u.slice(13).split('?')[0]));
    if (f && fs.existsSync(f)) return r.fulfill({ body: fs.readFileSync(f), contentType: f.endsWith('.html') ? 'text/html' : /\.(glb|vrm)$/.test(f) ? 'model/gltf-binary' : 'application/javascript' });
    return r.abort();
  });
  for (const s of shots) {
    let [name, extra = ''] = s.split(':');
    const cam = presets[name] || name;
    await p.goto(`http://local/blender/${page}?model=/${path.relative(root, path.resolve(model))}&cam=${cam}&${extra}`);
    await p.waitForFunction(() => window.__ready, null, { timeout: 60000 });
    await p.screenshot({ path: path.join(outdir, name.replace(/[^\w]/g, '_') + (extra ? '_' + extra.replace(/[^\w]/g, '') : '') + '.png') });
  }
  await b.close();
})();
