import * as THREE from 'three';

export const DURATION = 19.98;

let cameraData = null;
let loadPromise = null;

const _pos = new THREE.Vector3();
const _fwd = new THREE.Vector3();
const _up = new THREE.Vector3();
const _tmp = new THREE.Vector3();

export async function loadCameraData() {
  if (!loadPromise) {
    loadPromise = (async () => {
      const res = await fetch('assets/relief/cameras.json');
      if (!res.ok) {
        throw new Error(`Failed to load assets/relief/cameras.json: ${res.status}`);
      }
      cameraData = await res.json();
      return cameraData;
    })();
  }
  return loadPromise;
}

export function getCameraData() {
  return cameraData;
}

export function applyCamera(camera, t) {
  if (!cameraData || !cameraData.frames || cameraData.frames.length === 0) {
    return;
  }

  const frames = cameraData.frames;
  const first = frames[0];
  const last = frames[frames.length - 1];
  const clampedT = Math.max(first.t, Math.min(last.t, t));

  let a = first;
  let b = first;
  let k = 0;

  if (frames.length > 1) {
    if (clampedT >= last.t) {
      a = frames[frames.length - 2];
      b = last;
      k = 1;
    } else {
      let idx = 0;
      for (let i = 0; i < frames.length - 1; i++) {
        if (clampedT <= frames[i + 1].t) {
          idx = i;
          break;
        }
      }
      a = frames[idx];
      b = frames[idx + 1];
      const span = b.t - a.t;
      k = span > 0 ? (clampedT - a.t) / span : 0;
    }
  }

  _pos.fromArray(a.position).lerp(_tmp.fromArray(b.position), k);
  _fwd.fromArray(a.forward).lerp(_tmp.fromArray(b.forward), k).normalize();
  _up.fromArray(a.up).lerp(_tmp.fromArray(b.up), k).normalize();

  camera.position.copy(_pos);
  camera.up.copy(_up);
  camera.lookAt(_pos.x + _fwd.x, _pos.y + _fwd.y, _pos.z + _fwd.z);

  if (camera.fov !== cameraData.fov) {
    camera.fov = cameraData.fov;
    camera.updateProjectionMatrix();
  }

  camera.updateMatrixWorld(true);
}
