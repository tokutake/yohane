// Export the procedural character to character.glb:  node export-glb.mjs
import fs from 'node:fs';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { buildCharacter } from './character.js';

// minimal FileReader polyfill for GLTFExporter in Node
globalThis.FileReader ??= class {
  readAsArrayBuffer(b) { b.arrayBuffer().then((r) => { this.result = r; this.onloadend?.(); }); }
  readAsDataURL(b) { b.arrayBuffer().then((r) => { this.result = `data:${b.type};base64,` + Buffer.from(r).toString('base64'); this.onloadend?.(); }); }
};

const scene = buildCharacter();
scene.updateMatrixWorld(true);
new GLTFExporter().parse(scene, (glb) => {
  fs.writeFileSync('character.glb', Buffer.from(glb));
  console.log('wrote character.glb', (glb.byteLength / 1024).toFixed(0), 'KB');
}, (e) => { console.error(e); process.exit(1); }, { binary: true });
