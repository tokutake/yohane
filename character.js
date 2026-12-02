// Procedural stylized 3D character: street-style girl with oversized jacket,
// cap, neck headphones and chunky sneakers. Built only from three.js primitives
// so it runs in the browser and in Node (for GLB export).
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

// ---------- palette ----------
export const PALETTE = {
  skin: 0xf7e4dc,
  skinShade: 0xe9c9c0,
  hairRoot: 0xcfcadb,
  hairTip: 0xa889e6,
  black: 0x1d1b24,
  blackSoft: 0x2b2833,
  purple: 0x7a4fd8,
  lavender: 0xc3b3f0,
  white: 0xf3f1f7,
  grey: 0x9a97a6,
  silver: 0xc4c4cf,
  iris: 0x7b4fd0,
  irisDark: 0x3a2270,
  mouth: 0xc9737a,
  bandage: 0xe8c39e,
};

function mat(color, o = {}) {
  return new THREE.MeshStandardMaterial({
    color, roughness: o.roughness ?? 0.75, metalness: o.metalness ?? 0,
    side: o.side ?? THREE.FrontSide, vertexColors: !!o.vertexColors, name: o.name,
  });
}

// seeded RNG so the model is identical every build
function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

const UP = new THREE.Vector3(0, 1, 0);

// Lathe-based limb between two points; profile = [[t, r], ...] with t in 0..1
function limb(p1, p2, profile, material, segs = 20) {
  const a = new THREE.Vector3(...p1), b = new THREE.Vector3(...p2);
  const dir = b.clone().sub(a);
  const L = dir.length();
  const pts = profile.map(([t, r]) => new THREE.Vector2(Math.max(r, 1e-4), t * L));
  const geo = new THREE.LatheGeometry(pts, segs);
  const m = new THREE.Mesh(geo, material);
  m.quaternion.setFromUnitVectors(UP, dir.normalize());
  m.position.copy(a);
  return m;
}

function sphere(r, pos, material, scale = [1, 1, 1], ws = 24, hs = 16) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, ws, hs), material);
  m.position.set(...pos);
  m.scale.set(...scale);
  return m;
}

// Tube with tapering radius and per-vertex gradient colour.
function taperedTube(points, r0, r1, colA, colB, material, flat = 1) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  const tubSeg = 48, radSeg = 8;
  const geo = new THREE.TubeGeometry(curve, tubSeg, 1, radSeg, false);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const cA = new THREE.Color(colA), cB = new THREE.Color(colB), c = new THREE.Color();
  const frames = curve.computeFrenetFrames(tubSeg, false);
  const v = new THREE.Vector3();
  for (let i = 0; i <= tubSeg; i++) {
    const t = i / tubSeg;
    const center = curve.getPointAt(t);
    const r = THREE.MathUtils.lerp(r0, r1, Math.pow(t, 1.3)) * (t > 0.92 ? (1 - t) / 0.08 * 0.8 + 0.2 : 1);
    c.copy(cA).lerp(cB, Math.pow(t, 1.4));
    for (let j = 0; j <= radSeg; j++) {
      const idx = i * (radSeg + 1) + j;
      v.fromBufferAttribute(pos, idx).sub(center);
      // squash along binormal to make flat ribbon-like strands
      const n = frames.normals[i], bn = frames.binormals[i];
      const dn = v.dot(n), db = v.dot(bn);
      v.copy(n).multiplyScalar(dn * r).addScaledVector(bn, db * r * flat).add(center);
      pos.setXYZ(idx, v.x, v.y, v.z);
      colors.set([c.r, c.g, c.b], idx * 3);
    }
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, material);
}

// Open shell (like a coat body). theta=0 faces +z. Returns geometry.
function shellGeometry({ y0, y1, theta0, rx, rz, topY, rows = 28, cols = 48, inset = 0, flip = false }) {
  const verts = [], idx = [], uvs = [];
  const span = Math.PI * 2 - theta0 * 2;
  for (let i = 0; i <= rows; i++) {
    const u = i / rows;
    for (let j = 0; j <= cols; j++) {
      const th = theta0 + span * (j / cols);
      const yt = topY(th);
      const y = THREE.MathUtils.lerp(yt, y0, u);
      const s = (y - y0) / (y1 - y0);
      const kx = rx(s, th) - inset, kz = rz(s, th) - inset;
      verts.push(Math.sin(th) * kx, y, Math.cos(th) * kz);
      uvs.push(j / cols, u);
    }
  }
  const w = cols + 1;
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) {
      const a = i * w + j, b = a + 1, c = a + w, d = c + 1;
      if (flip) idx.push(a, b, c, b, d, c);
      else idx.push(a, c, b, b, c, d);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function box(w, h, d, pos, material, rot = [0, 0, 0], radius = 0) {
  const g = radius > 0 ? new RoundedBoxGeometry(w, h, d, 3, radius) : new THREE.BoxGeometry(w, h, d);
  const m = new THREE.Mesh(g, material);
  m.position.set(...pos);
  m.rotation.set(...rot);
  return m;
}

function group(name, ...children) {
  const g = new THREE.Group();
  g.name = name;
  children.flat().forEach((c) => c && g.add(c));
  return g;
}

// ------------------------------------------------------------------
export function buildCharacter() {
  const P = PALETTE;
  const M = {
    skin: mat(P.skin, { name: 'skin', roughness: 0.6 }),
    hair: mat(0xffffff, { name: 'hair', vertexColors: true, roughness: 0.5 }),
    black: mat(P.black, { name: 'black_fabric', roughness: 0.85 }),
    blackSoft: mat(P.blackSoft, { name: 'black_soft', roughness: 0.9 }),
    purple: mat(P.purple, { name: 'purple', roughness: 0.6 }),
    lavender: mat(P.lavender, { name: 'lavender', roughness: 0.7 }),
    white: mat(P.white, { name: 'white', roughness: 0.8 }),
    grey: mat(P.grey, { name: 'grey', roughness: 0.8 }),
    silver: mat(P.silver, { name: 'metal', roughness: 0.3, metalness: 0.9 }),
    eyeWhite: mat(0xffffff, { name: 'eye_white', roughness: 0.3 }),
    iris: mat(P.iris, { name: 'iris', roughness: 0.25 }),
    irisDark: mat(P.irisDark, { name: 'pupil', roughness: 0.25 }),
    lash: mat(0x231a2e, { name: 'lash', roughness: 0.6 }),
    mouth: mat(P.mouth, { name: 'mouth', roughness: 0.6 }),
    bandage: mat(P.bandage, { name: 'bandage', roughness: 0.9 }),
    blush: mat(0xf2b8bd, { name: 'blush', roughness: 0.9 }),
  };

  const root = new THREE.Group();
  root.name = 'Character';

  // ---------------- HEAD ----------------
  const HEAD = new THREE.Vector3(0, 1.455, 0.005);
  const headGeo = new THREE.SphereGeometry(0.1, 40, 32);
  {
    const p = headGeo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      let x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      if (y < 0) {
        const k = Math.pow(-y / 0.1, 1.6);
        x *= 1 - 0.42 * k;            // narrow, pointed anime chin
        z *= 1 - 0.18 * k;
        if (z > 0) z *= 1 + 0.12 * k;
        y *= 1 + 0.15 * k;
      }
      p.setXYZ(i, x * 0.93, y * 1.05, z * 0.98);
    }
    headGeo.computeVertexNormals();
  }
  const head = new THREE.Mesh(headGeo, M.skin);
  head.position.copy(HEAD);
  head.name = 'head';

  // ---- face ----
  const face = new THREE.Group();
  face.name = 'face';
  face.position.copy(HEAD);
  for (const s of [-1, 1]) {
    const eye = new THREE.Group();
    const ex = 0.039 * s, ey = -0.016;
    const ez = Math.sqrt(Math.max(0, 0.0093 - ex * ex * 1.15 - ey * ey)) + 0.003;
    eye.position.set(ex, ey, ez);
    eye.rotation.y = Math.atan2(ex, ez) * 0.9;
    const white = new THREE.Mesh(new THREE.CircleGeometry(0.024, 32), M.eyeWhite);
    white.scale.set(1.0, 1.0, 1);
    const iris = new THREE.Mesh(new THREE.CircleGeometry(0.019, 32), M.iris);
    iris.scale.set(0.85, 1.12, 1); iris.position.set(0, -0.001, 0.0008);
    const pupil = new THREE.Mesh(new THREE.CircleGeometry(0.0085, 24), M.irisDark);
    pupil.scale.set(0.8, 1.1, 1); pupil.position.set(0, 0.001, 0.0014);
    const hl = new THREE.Mesh(new THREE.CircleGeometry(0.0042, 16), M.eyeWhite);
    hl.position.set(-0.005 * s, 0.007, 0.002);
    const hl2 = new THREE.Mesh(new THREE.CircleGeometry(0.0022, 12), M.eyeWhite);
    hl2.position.set(0.005 * s, -0.008, 0.002);
    // upper lash: thick arc
    const lash = new THREE.Mesh(new THREE.TorusGeometry(0.0245, 0.003, 6, 24, Math.PI * 0.95), M.lash);
    lash.rotation.z = Math.PI * 0.025; lash.position.set(0, -0.002, 0.0016);
    lash.scale.set(1.12, 0.95, 0.5);
    const wing = box(0.009, 0.003, 0.002, [0.026 * s, 0.008, 0.0016], M.lash, [0, 0, 0.5 * s]);
    // brow
    const brow = box(0.022, 0.0028, 0.002, [0.002 * s, 0.038, 0.0], M.hair.clone(), [0, 0, -0.12 * s]);
    brow.material = mat(0xa79fbe, { name: 'brow' });
    eye.add(white, iris, pupil, hl, hl2, lash, wing, brow);
    face.add(eye);
    // blush
    const bl = new THREE.Mesh(new THREE.CircleGeometry(0.012, 16), M.blush);
    bl.position.set(0.052 * s, -0.035, Math.sqrt(0.0093 - 0.0027 - 0.0012) + 0.0);
    bl.rotation.y = 0.6 * s; bl.scale.set(1.3, 0.55, 1);
    face.add(bl);
  }
  const nose = sphere(0.0035, [0, -0.033, 0.096], M.skin, [0.8, 1, 0.7]);
  const mouth = new THREE.Mesh(new THREE.TorusGeometry(0.008, 0.0013, 6, 16, Math.PI * 0.8), M.mouth);
  mouth.rotation.z = Math.PI * 1.1; mouth.position.set(0, -0.052, 0.087);
  face.add(nose, mouth);

  // ---- ears (mostly hidden) ----
  const ears = [-1, 1].map((s) => sphere(0.016, [HEAD.x + 0.088 * s, HEAD.y - 0.01, HEAD.z - 0.005], M.skin, [0.45, 1, 0.75]));

  // ---------------- HAIR ----------------
  const hair = new THREE.Group();
  hair.name = 'hair';
  const capHair = sphere(0.104, [HEAD.x, HEAD.y + 0.012, HEAD.z - 0.008], M.hair, [0.97, 1.02, 1.0]);
  // colour the cap hair sphere
  {
    const g = capHair.geometry; const n = g.attributes.position.count;
    const col = new Float32Array(n * 3); const c = new THREE.Color(P.hairRoot);
    for (let i = 0; i < n; i++) col.set([c.r, c.g, c.b], i * 3);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    // cut the face area: push front-lower vertices inward
    const p = g.attributes.position;
    for (let i = 0; i < n; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      if (z > 0.02 && y < 0.035) p.setZ(i, Math.min(z, 0.02 + Math.max(0, y) * 0.5) - 0.03);
    }
    g.computeVertexNormals();
  }
  hair.add(capHair);

  const R = rng(7);
  const H = [HEAD.x, HEAD.y, HEAD.z];
  // back strands: long wavy hair down to the hips
  const backCount = 34;
  for (let i = 0; i < backCount; i++) {
    const f = i / (backCount - 1);                    // 0..1 across back
    const phi = THREE.MathUtils.lerp(-1.5, 1.5, f) + (R() - 0.5) * 0.08; // 0 = back
    const sx = Math.sin(phi), sz = -Math.cos(phi);
    const rootY = H[1] + 0.03 + R() * 0.04;
    const len = 0.6 + R() * 0.12 - Math.abs(sx) * 0.08;
    const tipY = H[1] - len;
    const spread = 0.17 + R() * 0.04;
    const pts = [];
    const N = 9;
    for (let k = 0; k <= N; k++) {
      const t = k / N;
      const y = THREE.MathUtils.lerp(rootY, tipY, t);
      // radius around body grows quickly from scalp then follows shoulders/back
      const rad = 0.1 + Math.min(1, t * 3.2) * (spread - 0.1) + Math.max(0, t - 0.5) * 0.03;
      const wave = Math.sin(t * 9 + i * 1.7) * 0.018 * t;
      const zPush = Math.abs(sx) > 0.85 ? 0.04 * t : 0; // side strands drift backwards
      pts.push([H[0] + sx * rad + wave * Math.cos(phi), y, H[2] - 0.01 + sz * rad * 0.95 + wave * 0.5 - zPush]);
    }
    hair.add(taperedTube(pts, 0.024 + R() * 0.01, 0.012, P.hairRoot, P.hairTip, M.hair, 0.45));
  }
  // front side locks that fall over the chest
  for (const s of [-1, 1]) {
    for (let k = 0; k < 4; k++) {
      const o = k * 0.012;
      const pts = [
        [H[0] + s * (0.075 + o * 0.5), H[1] + 0.05, H[2] + 0.04 - o],
        [H[0] + s * (0.098 + o), H[1] - 0.04, H[2] + 0.05 - o],
        [H[0] + s * (0.115 + o), H[1] - 0.14, H[2] + 0.07 - o],
        [H[0] + s * (0.15 + o), H[1] - 0.25, H[2] + 0.13 - o * 0.6],
        [H[0] + s * (0.165 + o) + Math.sin(k) * 0.01, H[1] - 0.36, H[2] + 0.16 - o * 0.5],
        [H[0] + s * (0.16 + o), H[1] - 0.46 - k * 0.025, H[2] + 0.16 - o * 0.5],
      ];
      hair.add(taperedTube(pts, 0.016, 0.009, P.hairRoot, P.hairTip, M.hair, 0.5));
    }
  }
  // bangs
  const bangDefs = [
    [-0.062, 0.0], [-0.04, 0.012], [-0.018, 0.004], [0.006, 0.016], [0.028, 0.006], [0.05, 0.014], [-0.08, -0.04], [0.082, -0.045], [0.068, -0.005], [-0.07, -0.01],
  ];
  bangDefs.forEach(([x, drop], i) => {
    const pts = [
      [H[0] + x * 0.5, H[1] + 0.07, H[2] + 0.05],
      [H[0] + x * 0.85, H[1] + 0.06, H[2] + 0.088],
      [H[0] + x * 1.05, H[1] + 0.035, H[2] + 0.1],
      [H[0] + x * 1.15 + (i % 2 ? 0.006 : -0.006), H[1] + drop + 0.01, H[2] + 0.1 - Math.abs(x) * 0.25],
    ];
    hair.add(taperedTube(pts, 0.018, 0.012, P.hairRoot, 0xbcb0e0, M.hair, 0.35));
  });

  // ---------------- CAP ----------------
  const cap = new THREE.Group();
  cap.name = 'cap';
  const crown = new THREE.Mesh(new THREE.SphereGeometry(0.112, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2), M.black);
  crown.scale.set(1.0, 0.82, 1.06);
  const band = limb([0, -0.003, 0], [0, 0.012, 0], [[0, 0.113], [1, 0.112]], M.black, 40);
  band.scale.set(1, 1, 1.06);
  const button = sphere(0.009, [0, 0.092, 0], M.black, [1, 0.5, 1]);
  // brim: half-ellipse shape, slightly curved
  const brimShape = new THREE.Shape();
  brimShape.absellipse(0, 0, 0.105, 0.11, 0, Math.PI, false);
  const brimGeo = new THREE.ExtrudeGeometry(brimShape, { depth: 0.006, bevelEnabled: true, bevelSize: 0.002, bevelThickness: 0.002, curveSegments: 32 });
  {
    const p = brimGeo.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i); p.setZ(i, p.getZ(i) - (x * x) * 2.2); // curve the brim downward at sides
    }
    brimGeo.computeVertexNormals();
  }
  const brim = new THREE.Mesh(brimGeo, M.black);
  brim.rotation.x = Math.PI / 2 - 0.08; brim.position.set(0, 0.004, 0.065);
  // seams
  const seams = [];
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2;
    const t = new THREE.Mesh(new THREE.TorusGeometry(0.1125, 0.0012, 4, 24, Math.PI / 2), M.blackSoft);
    t.rotation.set(0, a, Math.PI / 2); t.rotation.order = 'YXZ';
    t.scale.set(1, 0.82, 1); seams.push(t);
  }
  // generic emblem (original star mark) on the front panel
  const star = new THREE.Shape();
  for (let k = 0; k < 10; k++) {
    const r = k % 2 ? 0.0085 : 0.02, a = (k / 10) * Math.PI * 2 + Math.PI / 2;
    k ? star.lineTo(Math.cos(a) * r, Math.sin(a) * r) : star.moveTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  const emblem = new THREE.Mesh(new THREE.ExtrudeGeometry(star, { depth: 0.002, bevelEnabled: false }), M.white);
  emblem.position.set(0, 0.047, 0.1);
  emblem.rotation.x = -0.55;
  // metal pins on side
  const pins = [sphere(0.004, [0.1, 0.02, 0.04], M.silver), new THREE.Mesh(new THREE.TorusGeometry(0.008, 0.0015, 6, 16), M.silver)];
  pins[1].position.set(0.103, 0.025, 0.02); pins[1].rotation.y = Math.PI / 2 - 0.3;
  cap.add(crown, band, button, brim, emblem, ...pins);
  cap.position.set(HEAD.x, HEAD.y + 0.03, HEAD.z - 0.01);
  cap.rotation.x = -0.16;
  cap.scale.setScalar(1.1);

  // ---------------- NECK / TORSO ----------------
  const neck = limb([0, 1.28, -0.005], [0, 1.4, -0.002], [[0, 0.036], [0.5, 0.03], [1, 0.03]], M.skin);
  // shoulders + upper chest skin (bare shoulders)
  const chestSkin = new THREE.Mesh(new THREE.LatheGeometry([
    new THREE.Vector2(0.001, 1.335), new THREE.Vector2(0.06, 1.32), new THREE.Vector2(0.135, 1.295),
    new THREE.Vector2(0.16, 1.265), new THREE.Vector2(0.15, 1.22),
  ], 40), M.skin);
  chestSkin.scale.set(1, 1, 0.62);
  // crop top (white tank)
  const top = new THREE.Mesh(new THREE.LatheGeometry([
    new THREE.Vector2(0.128, 1.302), new THREE.Vector2(0.142, 1.27), new THREE.Vector2(0.152, 1.22),
    new THREE.Vector2(0.15, 1.17), new THREE.Vector2(0.132, 1.13), new THREE.Vector2(0.128, 1.105), new THREE.Vector2(0.125, 1.1),
  ], 40), M.white);
  top.scale.set(1, 1, 0.66);
  top.position.z = 0.005;
  // breast shaping under top
  const bust = [-1, 1].map((s) => sphere(0.058, [0.05 * s, 1.205, 0.05], M.white, [1, 0.85, 0.8]));
  // graphic print on top (abstract wing/gothic mark)
  const print = new THREE.Group();
  {
    const sh = new THREE.Shape();
    sh.moveTo(0, 0.03); sh.lineTo(0.012, 0.008); sh.lineTo(0.05, 0.018); sh.lineTo(0.03, -0.004);
    sh.lineTo(0.045, -0.025); sh.lineTo(0.01, -0.012); sh.lineTo(0, -0.04); sh.lineTo(-0.01, -0.012);
    sh.lineTo(-0.045, -0.025); sh.lineTo(-0.03, -0.004); sh.lineTo(-0.05, 0.018); sh.lineTo(-0.012, 0.008); sh.closePath();
    const pm = new THREE.Mesh(new THREE.ShapeGeometry(sh), M.black);
    print.add(pm);
    print.position.set(0, 1.155, 0.1065);
    print.rotation.x = -0.18;
  }
  // midriff
  const belly = new THREE.Mesh(new THREE.LatheGeometry([
    new THREE.Vector2(0.126, 1.11), new THREE.Vector2(0.112, 1.06), new THREE.Vector2(0.106, 1.02), new THREE.Vector2(0.113, 0.97),
  ], 40), M.skin);
  belly.scale.set(1, 1, 0.72);
  const navel = sphere(0.004, [0, 1.025, 0.075], mat(P.skinShade, { name: 'skin_shade' }), [0.6, 1, 0.4]);

  // ---------------- SHORTS ----------------
  const shorts = new THREE.Group();
  shorts.name = 'shorts';
  const hips = new THREE.Mesh(new THREE.LatheGeometry([
    new THREE.Vector2(0.118, 0.985), new THREE.Vector2(0.128, 0.95), new THREE.Vector2(0.145, 0.9), new THREE.Vector2(0.15, 0.86),
    new THREE.Vector2(0.13, 0.84), new THREE.Vector2(0.001, 0.835),
  ], 40), M.black);
  hips.scale.set(1, 1, 0.74);
  const legHoles = [-1, 1].map((s) => limb([0.078 * s, 0.9, 0], [0.086 * s, 0.75, 0.005], [[0, 0.072], [0.6, 0.083], [1, 0.087]], M.black));
  const hemL = [-1, 1].map((s) => limb([0.086 * s, 0.752, 0.005], [0.0865 * s, 0.742, 0.005], [[0, 0.089], [1, 0.089]], M.blackSoft));
  const belt = new THREE.Mesh(new THREE.TorusGeometry(0.122, 0.011, 6, 48), M.blackSoft);
  belt.rotation.x = Math.PI / 2; belt.scale.set(1, 0.74, 1.4); belt.position.y = 0.965;
  const buckle = box(0.034, 0.026, 0.008, [0.0, 0.965, 0.093], M.silver, [0, 0, 0], 0.002);
  const buckleIn = box(0.022, 0.014, 0.01, [0.0, 0.965, 0.093], M.blackSoft);
  // dangling belt tail with holes
  const tail = box(0.02, 0.15, 0.006, [0.045, 0.885, 0.099], M.blackSoft, [0.08, 0, 0.12], 0.002);
  const tailHoles = [0, 1, 2, 3].map((k) => box(0.008, 0.008, 0.003, [0.045 - k * 0.0012 + (k * 0.03) * -0.12 * 0, 0.93 - k * 0.03, 0.1035], M.silver, [0.08, 0, 0.12]));
  const tailTip = box(0.02, 0.012, 0.007, [0.036, 0.812, 0.105], M.silver, [0.08, 0, 0.12]);
  // purple strap loop on hip
  const hipStrap = box(0.016, 0.13, 0.004, [-0.11, 0.89, 0.07], M.purple, [0.05, 0.5, -0.05]);
  const hipRing = new THREE.Mesh(new THREE.TorusGeometry(0.012, 0.0025, 6, 16), M.silver);
  hipRing.position.set(-0.112, 0.822, 0.072); hipRing.rotation.y = 0.5;
  // pockets/zipper lines
  const fly = box(0.004, 0.08, 0.003, [0.0, 0.915, 0.104], M.blackSoft, [-0.2, 0, 0]);
  shorts.add(hips, ...legHoles, ...hemL, belt, buckle, buckleIn, tail, ...tailHoles, tailTip, hipStrap, hipRing, fly);

  // ---------------- LEGS ----------------
  const legs = new THREE.Group();
  legs.name = 'legs';
  for (const s of [-1, 1]) {
    const hip = [0.078 * s, 0.88, 0.0], knee = [0.095 * s, 0.47, 0.012], ankle = [0.103 * s, 0.1, -0.012];
    const thigh = limb(hip, knee, [[0, 0.074], [0.3, 0.071], [0.7, 0.056], [1, 0.044]], M.skin);
    const kneeJ = sphere(0.044, knee, M.skin);
    const calf = limb(knee, ankle, [[0, 0.044], [0.25, 0.048], [0.5, 0.042], [0.85, 0.028], [1, 0.026]], M.skin);
    legs.add(thigh, kneeJ, calf);
    // black ribbed socks
    const sock = limb([ankle[0], 0.05, ankle[2]], [ankle[0], 0.2, ankle[2] + 0.004], [[0, 0.033], [0.5, 0.031], [0.85, 0.034], [1, 0.035]], M.black);
    legs.add(sock);
    // sneaker
    legs.add(sneaker(s, [ankle[0] + 0.004 * s, 0, 0.02]));
  }
  // thigh garter on character's left (+x)
  const garter = limb([0.085, 0.665, 0.004], [0.0865, 0.69, 0.006], [[0, 0.0695], [1, 0.0685]], M.black);
  const garterRing = new THREE.Mesh(new THREE.TorusGeometry(0.009, 0.002, 6, 16), M.silver);
  garterRing.position.set(0.13, 0.672, 0.05); garterRing.rotation.y = 0.9;
  const garterStrap = box(0.012, 0.06, 0.003, [0.135, 0.71, 0.045], M.black, [0, 0.9, 0.1]);
  // bandage on right knee (-x)
  const bandage = box(0.035, 0.018, 0.004, [-0.098, 0.455, 0.056], M.bandage, [0, -0.05, 0.35], 0.0015);
  const bandageDot = box(0.012, 0.01, 0.003, [-0.098, 0.455, 0.0585], mat(0xd9ad85, { name: 'bandage_pad' }), [0, -0.05, 0.35]);
  legs.add(garter, garterRing, garterStrap, bandage, bandageDot);

  function sneaker(s, [x, , z]) {
    const g = new THREE.Group();
    g.name = s > 0 ? 'sneaker_L' : 'sneaker_R';
    const sole = box(0.105, 0.05, 0.26, [0, 0.025, 0.03], M.white, [0, 0, 0], 0.02);
    const stripe = box(0.108, 0.012, 0.25, [0, 0.03, 0.03], M.purple, [0, 0, 0], 0.005);
    const tread = box(0.1, 0.012, 0.255, [0, 0.006, 0.03], M.black, [0, 0, 0], 0.005);
    const upper = sphere(0.06, [0, 0.07, 0.03], M.black, [0.82, 0.75, 1.95]);
    const toe = sphere(0.05, [0, 0.062, 0.1], M.white, [0.95, 0.55, 0.85]);
    const heel = box(0.088, 0.09, 0.07, [0, 0.085, -0.055], M.black, [0, 0, 0], 0.03);
    const heelTab = box(0.03, 0.05, 0.02, [0, 0.13, -0.086], M.purple, [0.2, 0, 0], 0.006);
    const collar = limb([0, 0.115, -0.03], [0, 0.17, -0.032], [[0, 0.046], [1, 0.044]], M.black);
    const sidePanels = [-1, 1].map((q) => box(0.006, 0.045, 0.1, [0.046 * q, 0.075, 0.005], M.white, [0, 0, 0], 0.003));
    const sideAccent = [-1, 1].map((q) => box(0.007, 0.022, 0.06, [0.048 * q, 0.072, -0.02], M.purple, [0, 0, 0], 0.003));
    const tongue = box(0.045, 0.06, 0.05, [0, 0.128, 0.02], M.black, [-0.6, 0, 0], 0.012);
    const laces = [0, 1, 2, 3].map((k) => box(0.05, 0.007, 0.009, [0, 0.1 + k * 0.011, 0.07 - k * 0.018], M.white, [-0.6, 0, 0], 0.003));
    g.add(sole, stripe, tread, upper, toe, heel, heelTab, collar, ...sidePanels, ...sideAccent, tongue, ...laces);
    g.position.set(x, 0, z);
    g.rotation.y = 0.07 * s;
    return g;
  }

  // ---------------- ARMS ----------------
  const arms = new THREE.Group();
  arms.name = 'arms';
  const armPts = {};
  for (const s of [-1, 1]) {
    const sh = [0.155 * s, 1.275, -0.005], el = [0.245 * s, 1.04, -0.02], wr = [0.3 * s, 0.82, 0.02];
    armPts[s] = { sh, el, wr };
    arms.add(sphere(0.04, sh, M.skin, [1, 1, 0.95]));
    arms.add(limb(sh, el, [[0, 0.04], [0.3, 0.037], [1, 0.03]], M.skin));
    arms.add(sphere(0.03, el, M.skin));
    arms.add(limb(el, wr, [[0, 0.03], [0.4, 0.029], [1, 0.021]], M.skin));
    // hand: palm + fingers peeking out of sleeve
    const hand = new THREE.Group();
    hand.add(sphere(0.026, [0, -0.025, 0], M.skin, [0.55, 1, 0.95]));
    for (let f = 0; f < 4; f++) hand.add(limb([0, -0.045, 0.012 - f * 0.009], [0.004 * s, -0.075 + Math.abs(f - 1.5) * 0.006, 0.014 - f * 0.01], [[0, 0.0055], [1, 0.0045]], M.skin, 8));
    hand.add(limb([0, -0.03, 0.018], [-0.004 * s, -0.055, 0.03], [[0, 0.007], [1, 0.005]], M.skin, 8));
    hand.position.set(...wr);
    hand.rotation.z = 0.25 * s;
    arms.add(hand);
  }

  // ---------------- JACKET ----------------
  const jacket = new THREE.Group();
  jacket.name = 'jacket';
  const J = {
    y0: 0.78, y1: 1.24, theta0: 0.42,
    // off-shoulder: low in front, rises at the sides and back
    topY: (th) => { const c = Math.cos(th); return 1.2 + 0.03 * (1 - c) / 2 - 0.08 * Math.max(0, c); },
    rx: (s) => 0.215 + 0.03 * Math.sin(Math.PI * Math.min(1, s * 1.1)) - (s < 0.08 ? (0.08 - s) * 0.5 : 0),
    rz: (s, th) => (0.155 + 0.025 * Math.sin(Math.PI * Math.min(1, s * 1.1))) * (Math.cos(th) < 0 ? 1.08 : 1) - (s < 0.08 ? (0.08 - s) * 0.4 : 0),
  };
  const outer = new THREE.Mesh(shellGeometry(J), M.black);
  const inner = new THREE.Mesh(shellGeometry({ ...J, inset: 0.006, flip: true }), M.purple);
  jacket.add(outer, inner);
  // ribbed hem
  const hem = new THREE.Mesh(shellGeometry({ ...J, y0: 0.76, y1: 0.8, topY: () => 0.8, rx: () => J.rx(0) + 0.002, rz: (s, th) => J.rz(0, th) + 0.002, rows: 2 }), M.blackSoft);
  const hemIn = new THREE.Mesh(shellGeometry({ ...J, y0: 0.76, y1: 0.8, topY: () => 0.8, rx: () => J.rx(0) - 0.004, rz: (s, th) => J.rz(0, th) - 0.004, rows: 2, flip: true }), M.blackSoft);
  jacket.add(hem, hemIn);
  // front zipper tapes (purple) + white stripe panels
  for (const s of [-1, 1]) {
    const th = s > 0 ? J.theta0 : Math.PI * 2 - J.theta0;
    const edge = (y) => {
      const sN = (y - J.y0) / (J.y1 - J.y0);
      return [Math.sin(th) * J.rx(sN), y, Math.cos(th) * J.rz(sN, th)];
    };
    const ys = [0.765, 0.85, 0.95, 1.05, 1.12];
    const pts = ys.map(edge);
    const tape = taperedTube(pts.map((p) => [p[0], p[1], p[2] + 0.004]), 0.006, 0.006, P.purple, P.purple, mat(0xffffff, { name: 'zip_tape', vertexColors: true }), 1);
    jacket.add(tape);
    // white vertical stripe a bit around from the edge
    const th2 = th + (s > 0 ? 0.45 : -0.45);
    const stripePts = [0.78, 0.9, 1.0, 1.1, 1.19].map((y) => {
      const sN = (y - J.y0) / (J.y1 - J.y0);
      return [Math.sin(th2) * (J.rx(sN) + 0.003), y, Math.cos(th2) * (J.rz(sN, th2) + 0.003)];
    });
    jacket.add(taperedTube(stripePts, 0.012, 0.012, P.white, P.grey, mat(0xffffff, { name: 'stripe', vertexColors: true }), 0.25));
    // zipper pull
    jacket.add(box(0.008, 0.022, 0.003, [pts[2][0], 0.94, pts[2][2] + 0.01], M.silver));
  }
  // collapsed hood at the back with light lining
  {
    const hood = sphere(0.13, [0, 1.17, -0.165], M.black, [1.05, 0.6, 0.32]);
    const lining = sphere(0.11, [0, 1.19, -0.15], M.lavender, [1.0, 0.55, 0.3]);
    jacket.add(hood, lining);
    // drawstrings
    for (const s of [-1, 1]) {
      jacket.add(limb([0.06 * s, 1.17, 0.12], [0.065 * s, 0.98, 0.15], [[0, 0.004], [1, 0.004]], M.white, 6));
      jacket.add(box(0.008, 0.02, 0.008, [0.065 * s, 0.97, 0.15], M.silver));
    }
  }
  // oversized sleeves
  for (const s of [-1, 1]) {
    const { sh, el, wr } = armPts[s];
    const start = [sh[0] + (el[0] - sh[0]) * 0.15, sh[1] + (el[1] - sh[1]) * 0.15 - 0.01, sh[2]];
    const end = [wr[0] + 0.012 * s, wr[1] - 0.03, wr[2] + 0.002];
    const prof = [[0, 0.055], [0.12, 0.072], [0.45, 0.085], [0.75, 0.083], [0.9, 0.07], [1, 0.05]];
    jacket.add(limb(start, end, prof, M.black, 28));
    jacket.add(limb(start, end, prof.map(([t, r]) => [t, r - 0.005]), mat(P.purple, { name: 'purple_lining', side: THREE.DoubleSide }), 28));
    // cuff
    const cuffA = [end[0] - (end[0] - start[0]) * 0.07, end[1] - (end[1] - start[1]) * 0.07, end[2]];
    jacket.add(limb(cuffA, [end[0] + 0.003 * s, end[1] - 0.012, end[2]], [[0, 0.052], [1, 0.045]], M.blackSoft, 24));
    // white stripe along outside of sleeve
    const sl = new THREE.Mesh(new THREE.LatheGeometry(prof.slice(1, 5).map(([t, r]) => new THREE.Vector2(r + 0.002, t * new THREE.Vector3(...end).distanceTo(new THREE.Vector3(...start)))), 6, s > 0 ? -0.3 : Math.PI - 0.3, 0.45), M.white);
    const dir = new THREE.Vector3(...end).sub(new THREE.Vector3(...start)).normalize();
    sl.quaternion.setFromUnitVectors(UP, dir); sl.position.set(...start);
    jacket.add(sl);
    // purple sleeve stripe
    const sl2 = sl.clone(); sl2.material = M.purple; sl2.geometry = new THREE.LatheGeometry(prof.slice(1, 5).map(([t, r]) => new THREE.Vector2(r + 0.003, t * new THREE.Vector3(...end).distanceTo(new THREE.Vector3(...start)))), 4, s > 0 ? 0.2 : Math.PI + 0.2, 0.18);
    jacket.add(sl2);
    // strap band with buckle around forearm
    const mid = new THREE.Vector3(...start).lerp(new THREE.Vector3(...end), 0.62);
    const bandM = limb([mid.x, mid.y, mid.z], [mid.x + dir.x * 0.025, mid.y + dir.y * 0.025, mid.z + dir.z * 0.025], [[0, 0.088], [1, 0.088]], M.blackSoft, 24);
    jacket.add(bandM);
    jacket.add(box(0.02, 0.028, 0.008, [mid.x + 0.03 * s, mid.y + 0.01, mid.z + 0.075], M.silver, [0, 0.35 * s, -0.5 * s], 0.002));
  }
  // dangling straps (purple + black) with metal buckles
  const R2 = rng(42);
  const strapDefs = [
    // [x, y, z, length, colour, rotZ]
    [0.255, 1.0, 0.05, 0.22, M.purple, 0.05],
    [0.33, 0.86, -0.02, 0.18, M.black, -0.05],
    [-0.27, 0.98, 0.04, 0.2, M.purple, -0.05],
    [-0.335, 0.86, -0.03, 0.16, M.blackSoft, 0.05],
    [0.17, 0.8, 0.1, 0.18, M.purple, 0.02],
    [-0.2, 0.79, 0.06, 0.22, M.black, -0.03],
    [0.12, 0.78, -0.17, 0.2, M.purple, 0],
    [-0.08, 0.78, -0.19, 0.16, M.black, 0],
  ];
  for (const [x, y, z, L, m, rz] of strapDefs) {
    const w = 0.016 + R2() * 0.006;
    const st = box(w, L, 0.004, [x, y - L / 2, z], m, [0, Math.atan2(x, z), rz], 0.0015);
    const bk = box(w + 0.008, 0.018, 0.006, [x + Math.sin(rz) * L * 0.5, y - L - 0.006, z], M.silver, [0, Math.atan2(x, z), rz], 0.002);
    const bkIn = box(w - 0.002, 0.008, 0.008, [x + Math.sin(rz) * L * 0.5, y - L - 0.006, z], M.blackSoft, [0, Math.atan2(x, z), rz]);
    jacket.add(st, bk, bkIn);
  }

  // ---------------- HEADPHONES ----------------
  const phones = new THREE.Group();
  phones.name = 'headphones';
  {
    const bandArc = new THREE.Mesh(new THREE.TorusGeometry(0.085, 0.009, 8, 40, Math.PI * 1.1), M.black);
    bandArc.rotation.set(Math.PI / 2 + 0.35, 0, Math.PI + -0.05 * Math.PI);
    bandArc.position.set(0, 1.285, -0.03);
    phones.add(bandArc);
    for (const s of [-1, 1]) {
      const cup = new THREE.Group();
      const shell = limb([0, 0, 0], [0.035 * s, 0, 0], [[0, 0.04], [0.7, 0.042], [1, 0.032]], M.black, 28);
      const pad = limb([-0.014 * s, 0, 0], [0.001 * s, 0, 0], [[0, 0.033], [1, 0.038]], M.blackSoft, 28);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.0045, 8, 28), M.purple);
      ring.rotation.y = Math.PI / 2; ring.position.x = 0.036 * s;
      const cap2 = new THREE.Mesh(new THREE.CircleGeometry(0.022, 28), M.purple);
      cap2.rotation.y = (Math.PI / 2) * s; cap2.position.x = 0.0365 * s;
      const logo = new THREE.Mesh(new THREE.CircleGeometry(0.009, 20), M.black);
      logo.rotation.y = (Math.PI / 2) * s; logo.position.x = 0.0375 * s;
      cup.add(shell, pad, ring, cap2, logo);
      cup.position.set(0.085 * s, 1.27, 0.045);
      cup.rotation.y = -0.65 * s;
      cup.rotation.z = 0.25 * s;
      phones.add(cup);
    }
  }

  root.add(
    group('body', head, ...ears, neck, chestSkin, top, ...bust, print, belly, navel),
    face, hair, cap, shorts, legs, arms, jacket, phones,
  );
  return root;
}
