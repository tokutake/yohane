// attribute-aware mesh reduction (meshoptimizer). Keeps a subset of the vertices, so UVs, weights and morphs stay exact.
// job file: {budget, parts:[{n, m, prio}]} + binary (pos, normal+uv, index) per part. One error level is searched so that all parts together meet the budget;
// each part may deviate by level * sqrt(size) * prio, so small buckles and overlays keep their shape while big cloth gives up most.
import fs from 'node:fs'; import { MeshoptSimplifier as M } from 'meshoptimizer';
await M.ready; const f = process.argv[2], job = JSON.parse(fs.readFileSync(f + '.json')), b = fs.readFileSync(f), ab = b.buffer.slice(b.byteOffset, b.byteOffset + b.length); let o = 0;
for (const p of job.parts) { p.P = new Float32Array(ab, o, p.n * 3); o += p.n * 12; p.A = new Float32Array(ab, o, p.n * 5); o += p.n * 20; p.I = new Uint32Array(ab, o, p.m); o += p.m * 4; p.ext = M.getScale(p.P, 3);
  p.L = new Uint8Array(p.n); for (let i = 0; i < p.n; i++) p.L[i] = Math.abs(p.P[i * 3]) < 1e-5 ? 1 : 0; }      // the mirror seam stays closed
const run = (e) => job.parts.map((p) => p.prio === 0 ? p.I : M.simplifyWithAttributes(p.I, p.P, 3, p.A, 5, [.35, .35, .35, .6, .6], p.L, 36, Math.min(.2, e * p.prio / Math.sqrt(p.ext)), [])[0]);
const size = (r) => r.reduce((a, x) => a + x.length / 3, 0); let lo = 0, hi = .05, best = run(hi);
for (let i = 0; i < 12; i++) { const mid = (lo + hi) / 2, r = run(mid); if (size(r) > job.budget) lo = mid; else { hi = mid; best = r; } }
fs.writeFileSync(f + '.out', Buffer.concat(best.map((x) => Buffer.from(x.buffer, x.byteOffset, x.byteLength)))); fs.writeFileSync(f + '.len', JSON.stringify(best.map((x) => x.length)));
console.error(`  lod ${job.parts.reduce((a, p) => a + p.m / 3, 0)} -> ${size(best)} (level ${hi.toFixed(5)})`);
