// Automated technical QA for the VRM deliverable.  node blender/qa_check.mjs character.vrm
import fs from 'node:fs';
import validator from 'gltf-validator';

const file = process.argv[2] || 'character.vrm';
const buf = fs.readFileSync(file);
const jsonLen = buf.readUInt32LE(12);
const js = JSON.parse(buf.subarray(20, 20 + jsonLen).toString());
const binOff = 20 + jsonLen + 8;
const bin = buf.subarray(binOff);

const results = [];
const check = (id, label, ok, value, target) => results.push({ id, label, ok, value, target });

// ---- glTF validator (Khronos) ----
const rep = await validator.validateBytes(new Uint8Array(buf), { maxIssues: 50, ignoredIssues: ['UNUSED_OBJECT'] });
const ign = new Set(['VRMC_vrm', 'VRMC_springBone', 'VRMC_materials_mtoon']);
const errs = rep.issues.messages.filter((m) => m.severity === 0);
check('A6a', 'glTF validator errors', errs.length === 0, errs.length + (errs[0] ? ` (${errs[0].code}: ${errs[0].message})` : ''), '0');
check('A6b', 'glTF validator warnings', rep.issues.numWarnings === 0, rep.issues.numWarnings, '0');

// ---- counts ----
const acc = (i) => js.accessors[i];
let tris = 0, skinned = 0;
for (const n of js.nodes) {
  if (n.mesh === undefined) continue;
  if (n.skin !== undefined) skinned++;
  for (const p of js.meshes[n.mesh].primitives) tris += (p.indices !== undefined ? acc(p.indices).count : acc(p.attributes.POSITION).count) / 3;
}
check('A1', 'triangles', tris <= 70000, tris, '<= 70,000');
check('A2', 'materials', js.materials.length <= 8, js.materials.length, '<= 8');
check('A2b', 'skinned meshes', skinned <= 4, skinned, '<= 4');
const joints = js.skins.reduce((a, s) => a + s.joints.length, 0);
check('A2c', 'bones (skin joints)', joints <= 150, joints, '<= 150');

// ---- textures ----
const sizes = [];
for (const img of js.images || []) {
  const bv = js.bufferViews[img.bufferView];
  const b = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
  if (b[0] === 0x89) sizes.push([b.readUInt32BE(16), b.readUInt32BE(20)]);
}
const pot = (v) => (v & (v - 1)) === 0;
check('A8', 'textures power-of-two & <= 2048', sizes.every(([w, h]) => pot(w) && pot(h) && w <= 2048 && h <= 2048), sizes.map((s) => s.join('x')).join(', '), 'POT, <= 2048');

// ---- skin weights ----
const readAcc = (i) => {
  const a = acc(i), bv = js.bufferViews[a.bufferView];
  const comp = { 5125: Uint32Array, 5126: Float32Array, 5121: Uint8Array, 5123: Uint16Array }[a.componentType];
  const n = { VEC4: 4, VEC3: 3, SCALAR: 1 }[a.type];
  const off = (bv.byteOffset || 0) + (a.byteOffset || 0);
  const arr = new comp(bin.buffer.slice(bin.byteOffset + off, bin.byteOffset + off + a.count * n * comp.BYTES_PER_ELEMENT));
  return { arr, n, count: a.count, norm: a.normalized, comp };
};
let badSum = 0, extraSets = 0, unweighted = 0, total = 0;
for (const m of js.meshes) for (const p of m.primitives) {
  if (p.attributes.JOINTS_1) extraSets++;
  if (!p.attributes.WEIGHTS_0) continue;
  const w = readAcc(p.attributes.WEIGHTS_0);
  const scale = w.comp === Float32Array ? 1 : w.comp === Uint8Array ? 255 : 65535;
  for (let i = 0; i < w.count; i++) {
    let s = 0; for (let k = 0; k < 4; k++) s += w.arr[i * 4 + k] / scale;
    total++; if (s === 0) unweighted++; else if (Math.abs(s - 1) > 0.01) badSum++;
  }
}
check('A3', 'skin weights: <=4 influences, normalised, none empty', extraSets === 0 && badSum === 0 && unweighted === 0, `extra sets ${extraSets}, bad sums ${badSum}, empty ${unweighted} / ${total}`, 'all 0');

// ---- mesh health (A4) ----
let degenerate = 0, loose = 0, nonfinite = 0, triTotal = 0;
for (const m of js.meshes) for (const p of m.primitives) {
  const P = readAcc(p.attributes.POSITION); const I = readAcc(p.indices);
  const used = new Uint8Array(P.count);
  for (let k = 0; k < P.arr.length; k++) if (!Number.isFinite(P.arr[k])) nonfinite++;
  for (let t = 0; t < I.count; t += 3) {
    const a = I.arr[t], b = I.arr[t + 1], c = I.arr[t + 2]; used[a] = used[b] = used[c] = 1; triTotal++;
    const v = (i) => [P.arr[i * 3], P.arr[i * 3 + 1], P.arr[i * 3 + 2]];
    const A = v(a), B = v(b), C = v(c);
    const u = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], w = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
    const cr = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    if (Math.hypot(...cr) < 1e-12) degenerate++;
  }
  for (const x of used) if (!x) loose++;
}
check('A4', 'mesh health: no NaN, no loose verts, degenerate tris < 0.5%', nonfinite === 0 && loose === 0 && degenerate / triTotal < 0.005,
  `nan ${nonfinite}, loose ${loose}, degenerate ${degenerate} (${(degenerate / triTotal * 100).toFixed(2)}%)`, 'nan 0, loose 0, <0.5%');

// ---- VRM ----
const vrm = js.extensions?.VRMC_vrm;
const req = ['hips', 'spine', 'chest', 'neck', 'head', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot'];
const hb = vrm?.humanoid?.humanBones || {};
check('A6c', 'VRM 1.0 required humanoid bones', !!vrm && req.every((b) => hb[b]), Object.keys(hb).length + ' mapped', 'all required');
const presets = ['happy', 'angry', 'sad', 'relaxed', 'surprised', 'aa', 'ih', 'ou', 'ee', 'oh', 'blink', 'blinkLeft', 'blinkRight', 'lookUp', 'lookDown', 'lookLeft', 'lookRight'];
const ex = vrm?.expressions?.preset || {};
check('A6d', 'VRM expression presets bound', presets.every((p) => ex[p]?.morphTargetBinds?.length), presets.filter((p) => ex[p]?.morphTargetBinds?.length).length + '/' + presets.length, '17/17');
const meta = vrm?.meta || {};
check('A6e', 'VRM meta (name, authors, license)', !!(meta.name && meta.authors?.length && meta.licenseUrl), meta.name, 'filled');
check('A6f', 'spring bones present', (js.extensions?.VRMC_springBone?.springs || []).length > 0, (js.extensions?.VRMC_springBone?.springs || []).length + ' springs', '> 0');
check('A6g', 'MToon on every material', js.materials.every((m) => m.extensions?.VRMC_materials_mtoon), js.materials.filter((m) => m.extensions?.VRMC_materials_mtoon).length + '/' + js.materials.length, 'all');

// ---- scale / ground ----
let minY = Infinity, maxY = -Infinity;
for (const m of js.meshes) for (const p of m.primitives) { const a = acc(p.attributes.POSITION); minY = Math.min(minY, a.min[1]); maxY = Math.max(maxY, a.max[1]); }
check('A7', 'feet on ground, plausible height', Math.abs(minY) < 0.01 && maxY > 1.4 && maxY < 1.8, `min ${minY.toFixed(3)} max ${maxY.toFixed(3)} m`, 'min ~0, 1.4-1.8 m');

let fail = 0;
for (const r of results) { if (!r.ok) fail++; console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.id.padEnd(4)} ${r.label.padEnd(52)} ${String(r.value).slice(0, 70).padEnd(40)} target ${r.target}`); }
console.log(`\n${results.length - fail}/${results.length} passed`);
fs.writeFileSync(file.replace(/\.vrm$/, '') + '.qa.json', JSON.stringify(results, null, 2));
process.exitCode = fail ? 1 : 0;
