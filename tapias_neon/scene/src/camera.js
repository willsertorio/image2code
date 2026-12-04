export const DURATION = 24;

const KEYFRAMES = [
  { t: 0,   x:   0,   y: 52,   z:   0,   yawDeg:  0,   pitchDeg:  -5 },
  { t: 1.5, x:  -2.5, y: 53,   z:  -6,   yawDeg:  1,   pitchDeg: -13 },
  { t: 3,   x:  -5,   y: 54.3, z: -15,   yawDeg:  2.5, pitchDeg: -22 },
  { t: 5,   x:  -8,   y: 56,   z: -28,   yawDeg:  4,   pitchDeg: -29 },
  { t: 7,   x:  -8,   y: 66,   z: -31,   yawDeg:  4.5, pitchDeg: -30.5 },
  { t: 9,   x:  -7,   y: 76,   z: -33,   yawDeg:  5,   pitchDeg: -31.5 },
  { t: 11,  x: -12,   y: 86,   z: -35,   yawDeg:  7,   pitchDeg: -46 },
  { t: 13,  x: -18,   y: 93,   z: -36,   yawDeg:  9,   pitchDeg: -57 },
  { t: 14,  x: -17,   y: 95.5, z: -34.5, yawDeg: 14,   pitchDeg: -51 },
  { t: 15,  x: -15,   y: 97,   z: -33,   yawDeg: 20,   pitchDeg: -50 },
  { t: 18,  x: -12,   y: 98.5, z: -40,   yawDeg: 52,   pitchDeg: -50 },
  { t: 21,  x: -10,   y: 99,   z: -49,   yawDeg: 76,   pitchDeg: -46 },
  { t: 23,  x:  -9,   y: 99,   z: -55,   yawDeg: 90,   pitchDeg: -42 },
  { t: 24,  x:  -9,   y: 99,   z: -57,   yawDeg: 96,   pitchDeg: -40.5 },
];

const DEG2RAD = Math.PI / 180;

function tangent(i, key) {
  const n = KEYFRAMES.length;
  if (i === 0) {
    return (KEYFRAMES[1][key] - KEYFRAMES[0][key]) / (KEYFRAMES[1].t - KEYFRAMES[0].t);
  }
  if (i === n - 1) {
    return (KEYFRAMES[n - 1][key] - KEYFRAMES[n - 2][key]) / (KEYFRAMES[n - 1].t - KEYFRAMES[n - 2].t);
  }
  return (KEYFRAMES[i + 1][key] - KEYFRAMES[i - 1][key]) / (KEYFRAMES[i + 1].t - KEYFRAMES[i - 1].t);
}

function sampleChannel(i, u, dt, key) {
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  const v0 = KEYFRAMES[i][key];
  const v1 = KEYFRAMES[i + 1][key];
  const m0 = tangent(i, key);
  const m1 = tangent(i + 1, key);
  return h00 * v0 + h10 * dt * m0 + h01 * v1 + h11 * dt * m1;
}

export function applyCamera(camera, t) {
  if (camera.fov !== 46 || camera.near !== 0.3 || camera.far !== 9000) {
    camera.fov = 46;
    camera.near = 0.3;
    camera.far = 9000;
    camera.updateProjectionMatrix();
  }

  const time = Math.max(0, Math.min(DURATION, t));

  let i = 0;
  const lastSegment = KEYFRAMES.length - 2;
  while (i < lastSegment && time > KEYFRAMES[i + 1].t) {
    i++;
  }

  const dt = KEYFRAMES[i + 1].t - KEYFRAMES[i].t;
  const u = (time - KEYFRAMES[i].t) / dt;

  const x = sampleChannel(i, u, dt, 'x');
  const y = sampleChannel(i, u, dt, 'y');
  const z = sampleChannel(i, u, dt, 'z');
  const yaw = sampleChannel(i, u, dt, 'yawDeg') * DEG2RAD;
  const pitch = sampleChannel(i, u, dt, 'pitchDeg') * DEG2RAD;

  const cosPitch = Math.cos(pitch);
  const dx = -Math.sin(yaw) * cosPitch;
  const dy = Math.sin(pitch);
  const dz = -Math.cos(yaw) * cosPitch;

  camera.position.set(x, y, z);
  camera.up.set(0, 1, 0);
  camera.lookAt(x + dx, y + dy, z + dz);
}
