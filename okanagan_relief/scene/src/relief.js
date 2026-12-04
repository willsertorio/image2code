import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { loadCameraData } from './camera.js';

const NOOP = () => {};
const CLEAR_DEPTH = (renderer) => {
  renderer.clearDepth();
};
const BLEND = 0.15;

let items = [];

export async function build(ctx) {
  const data = await loadCameraData();
  const keyframes = [...data.keyframes].sort((a, b) => a.t - b.t);

  const loaded = await Promise.all(
    keyframes.map(async (kf) => {
      const [gltf, tex] = await Promise.all([
        new GLTFLoader().loadAsync('assets/relief/' + kf.mesh),
        new THREE.TextureLoader().loadAsync('assets/relief/' + kf.image),
      ]);

      gltf.scene.updateMatrixWorld(true);

      let mesh = null;
      gltf.scene.traverse((obj) => {
        if (!mesh && obj.isMesh) {
          mesh = obj;
        }
      });

      tex.colorSpace = THREE.SRGBColorSpace;
      tex.flipY = false;
      tex.generateMipmaps = false;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.needsUpdate = true;

      const material = new THREE.MeshBasicMaterial({
        map: tex,
        side: THREE.DoubleSide,
        toneMapped: false,
        fog: false,
      });

      mesh.material = material;
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.renderOrder = 0;
      mesh.onBeforeRender = NOOP;

      ctx.renderer.initTexture(tex);

      return { t: kf.t, mesh, material, root: gltf.scene };
    })
  );

  const group = new THREE.Group();
  items = [];
  for (const entry of loaded) {
    group.add(entry.root);
    items.push({ t: entry.t, mesh: entry.mesh, material: entry.material });
  }

  ctx.scene.add(group);
  update(ctx, 0);
}

export function update(ctx, t) {
  if (items.length === 0) return;

  let n = 0;
  let bestDist = Math.abs(t - items[0].t);
  for (let i = 1; i < items.length; i++) {
    const dist = Math.abs(t - items[i].t);
    if (dist < bestDist) {
      bestDist = dist;
      n = i;
    }
  }

  let o = t >= items[n].t ? n + 1 : n - 1;
  if (o < 0) o = n + 1;
  else if (o >= items.length) o = n - 1;

  for (let i = 0; i < items.length; i++) {
    const { mesh, material } = items[i];
    mesh.visible = false;
    mesh.renderOrder = 0;
    mesh.onBeforeRender = NOOP;
    if (i !== n) {
      material.opacity = 1;
      if (material.transparent) {
        material.transparent = false;
        material.needsUpdate = true;
      }
    }
  }

  const hasOther = o >= 0 && o < items.length && o !== n;
  if (hasOther) {
    items[o].mesh.visible = true;
    items[o].mesh.renderOrder = 0;
    items[o].mesh.onBeforeRender = NOOP;
  }

  const nearest = items[n];
  nearest.mesh.visible = true;
  nearest.mesh.renderOrder = 1;
  nearest.mesh.onBeforeRender = CLEAR_DEPTH;

  const mat = nearest.material;
  const c = hasOther ? (nearest.t + items[o].t) * 0.5 : t;
  const u = (t - c) / BLEND;

  if (hasOther && n > o && u >= 0 && u < 1) {
    mat.opacity = u * u * (3 - 2 * u);
    mat.depthWrite = true;
    mat.depthTest = true;
    if (!mat.transparent) {
      mat.transparent = true;
      mat.needsUpdate = true;
    }
  } else {
    mat.opacity = 1;
    if (mat.transparent) {
      mat.transparent = false;
      mat.needsUpdate = true;
    }
  }
}
