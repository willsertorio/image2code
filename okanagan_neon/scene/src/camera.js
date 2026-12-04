import * as THREE from 'three';

export const DURATION = 17;
export const FOV = 55;
export const NEAR = 0.1;
export const FAR = 12000;

export const KEYFRAMES = [
  { t: 0,  pos: [-5.5, 10.00, 17.1], yaw: 0, pitch: -5.5 },
  { t: 4,  pos: [-2.8, 10.05, 20.2], yaw: 0, pitch: -5.5 },
  { t: 8,  pos: [-0.1, 10.10, 23.2], yaw: 0, pitch: -5.5 },
  { t: 12, pos: [ 2.6, 10.20, 26.3], yaw: 0, pitch: -5.5 },
  { t: 17, pos: [ 5.9, 10.30, 30.1], yaw: 0, pitch: -5.5 },
];

function findSegment(tc) {
  const lastSegment = KEYFRAMES.length - 2;
  for (let i = 0; i < lastSegment; i++) {
    if (tc <= KEYFRAMES[i + 1].t) {
      return i;
    }
  }
  return lastSegment;
}

function tangentAt(index, axis) {
  const last = KEYFRAMES.length - 1;
  if (index <= 0) {
    const a = KEYFRAMES[0];
    const b = KEYFRAMES[1];
    return (b.pos[axis] - a.pos[axis]) / (b.t - a.t);
  }
  if (index >= last) {
    const a = KEYFRAMES[last - 1];
    const b = KEYFRAMES[last];
    return (b.pos[axis] - a.pos[axis]) / (b.t - a.t);
  }
  const prev = KEYFRAMES[index - 1];
  const next = KEYFRAMES[index + 1];
  return (next.pos[axis] - prev.pos[axis]) / (next.t - prev.t);
}

function interpolateAxis(i0, i1, axis, u, dt) {
  const p0 = KEYFRAMES[i0].pos[axis];
  const p1 = KEYFRAMES[i1].pos[axis];
  const m0 = tangentAt(i0, axis) * dt;
  const m1 = tangentAt(i1, axis) * dt;

  const u2 = u * u;
  const u3 = u2 * u;

  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;

  return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
}

export function applyCamera(camera, t) {
  const tc = THREE.MathUtils.clamp(Number.isFinite(t) ? t : 0, 0, DURATION);
  const i0 = findSegment(tc);
  const i1 = i0 + 1;
  const k0 = KEYFRAMES[i0];
  const k1 = KEYFRAMES[i1];

  const dt = k1.t - k0.t;
  const u = dt > 0 ? (tc - k0.t) / dt : 0;

  const x = interpolateAxis(i0, i1, 0, u, dt);
  const y = interpolateAxis(i0, i1, 1, u, dt);
  const z = interpolateAxis(i0, i1, 2, u, dt);

  const yawRad = THREE.MathUtils.lerp(k0.yaw, k1.yaw, u) * THREE.MathUtils.DEG2RAD;
  const pitchRad = THREE.MathUtils.lerp(k0.pitch, k1.pitch, u) * THREE.MathUtils.DEG2RAD;

  camera.position.set(x, y, z);
  camera.rotation.set(pitchRad, yawRad, 0, 'YXZ');

  if (camera.fov !== FOV || camera.near !== NEAR || camera.far !== FAR) {
    camera.fov = FOV;
    camera.near = NEAR;
    camera.far = FAR;
    camera.updateProjectionMatrix();
  }

  camera.updateMatrixWorld(true);
}
