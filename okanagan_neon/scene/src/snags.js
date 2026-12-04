import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { heightAt, LANDMARKS } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const clamp = THREE.MathUtils.clamp;
const UP = new THREE.Vector3(0, 1, 0);
const ONE = new THREE.Vector3(1, 1, 1);
const IDENTITY = new THREE.Matrix4();

function smoothstep(a, b, v) {
  const u = clamp((v - a) / (b - a), 0, 1);
  return u * u * (3 - 2 * u);
}

function createRng(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function range(rand, min, max) {
  return min + (max - min) * rand();
}

function intRange(rand, min, max) {
  return Math.floor(min + (max - min + 1) * rand());
}

function createWoodGrainTexture(rand) {
  const w = 64;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext('2d');

  g.fillStyle = 'rgb(228,228,228)';
  g.fillRect(0, 0, w, h);

  for (let i = 0; i < 150; i++) {
    const lum = Math.round(range(rand, 180, 255));
    const alpha = range(rand, 0.25, 0.6);
    const x = Math.floor(rand() * w);
    const y = Math.floor(rand() * h);
    const sw = rand() < 0.7 ? 1 : 2;
    const sh = Math.round(range(rand, 36, 220));
    g.fillStyle = `rgba(${lum},${lum},${lum},${alpha.toFixed(3)})`;
    g.fillRect(x, y, sw, sh);
    if (y + sh > h) {
      g.fillRect(x, y - h, sw, sh);
    }
  }

  for (let x = 0; x < w; x++) {
    const lum = Math.round(range(rand, 190, 252));
    g.fillStyle = `rgba(${lum},${lum},${lum},0.28)`;
    g.fillRect(x, 0, 1, h);
  }

  for (let i = 0; i < 38; i++) {
    const lum = Math.round(range(rand, 95, 148));
    const alpha = range(rand, 0.35, 0.65);
    const x = Math.floor(rand() * w);
    const y = Math.floor(rand() * h);
    const sw = rand() < 0.75 ? 1 : 2;
    const sh = Math.round(range(rand, 3, 11));
    g.fillStyle = `rgba(${lum},${lum},${lum},${alpha.toFixed(3)})`;
    g.fillRect(x, y, sw, sh);
    if (y + sh > h) {
      g.fillRect(x, y - h, sw, sh);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

function scaleVRepeat(geo, repeatV) {
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) {
    uv.setY(i, uv.getY(i) * repeatV);
  }
}

function setUniformColor(geo, color) {
  const count = geo.attributes.position.count;
  const arr = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const j = i * 3;
    arr[j] = color.r;
    arr[j + 1] = color.g;
    arr[j + 2] = color.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(arr, 3));
}

function trunkOffset(frac, rBot, rTop, wobble) {
  const r = rBot + (rTop - rBot) * frac;
  const env = Math.sin(Math.min(1, frac * 2.5) * Math.PI * 0.5);
  return {
    ox: wobble.ampX * r * env * Math.sin(frac * wobble.freqX + wobble.phaseX),
    oz: wobble.ampZ * r * env * Math.sin(frac * wobble.freqZ + wobble.phaseZ),
  };
}

const _quat = new THREE.Quaternion();
const _matLocal = new THREE.Matrix4();
const _matWorld = new THREE.Matrix4();
const _vecA = new THREE.Vector3();
const _vecB = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _bowAxis = new THREE.Vector3();
const _tmpCol = new THREE.Color();

function setQuatFromUp(quat, dir) {
  if (dir.y < -0.999) {
    quat.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
  } else {
    quat.setFromUnitVectors(UP, dir);
  }
}

function buildBranchStub(basePos, dir, len, rBase, color, parentMatrix) {
  const geo = new THREE.CylinderGeometry(rBase * 0.3, rBase, len, 5, 1);
  geo.translate(0, len * 0.5, 0);
  scaleVRepeat(geo, Math.max(0.5, len / 2.2));
  setUniformColor(geo, color);

  setQuatFromUp(_quat, dir);
  _matLocal.compose(basePos, _quat, ONE);
  _matWorld.multiplyMatrices(parentMatrix, _matLocal);
  geo.applyMatrix4(_matWorld);
  return geo;
}

function buildStandingSnag(opts, rand, outGeoms) {
  const {
    x,
    z,
    height,
    rBot,
    rTop,
    leanRad = 0,
    leanAz = 0,
    radialSegs = 7,
    heightSegs = 5,
    brokenTop = false,
    colorAt,
    branchCount = 0,
    branchLenMin = 0.3,
    branchLenMax = 1.6,
    branchFracMin = 0.35,
    branchFracMax = 0.95,
  } = opts;

  const wobble = {
    ampX: range(rand, -0.45, 0.45),
    ampZ: range(rand, -0.45, 0.45),
    freqX: range(rand, 1.0, 2.2) * Math.PI,
    freqZ: range(rand, 1.0, 2.2) * Math.PI,
    phaseX: range(rand, 0, Math.PI * 2),
    phaseZ: range(rand, 0, Math.PI * 2),
  };

  const geo = new THREE.CylinderGeometry(rTop, rBot, height, radialSegs, heightSegs);
  geo.translate(0, height * 0.5, 0);
  scaleVRepeat(geo, Math.max(1, height / 3));

  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);

  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    let vy = pos.getY(i);
    const vz = pos.getZ(i);
    const frac = clamp(vy / height, 0, 1);
    const angle = Math.atan2(vz, vx);

    colorAt(vy, frac, angle, _tmpCol);
    const j = i * 3;
    colors[j] = _tmpCol.r;
    colors[j + 1] = _tmpCol.g;
    colors[j + 2] = _tmpCol.b;

    if (brokenTop && vy > height - 1e-4 && Math.hypot(vx, vz) > 1e-4) {
      vy += 0.25 * Math.sin(3 * angle + 1) + 0.15 * Math.sin(7 * angle);
    }

    const { ox, oz } = trunkOffset(frac, rBot, rTop, wobble);
    pos.setXYZ(i, vx + ox, vy, vz + oz);
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();

  const sinL = Math.sin(leanRad);
  const axisDir = new THREE.Vector3(sinL * Math.cos(leanAz), Math.cos(leanRad), sinL * Math.sin(leanAz)).normalize();
  const basePos = new THREE.Vector3(x, heightAt(x, z) - 0.5, z);
  const trunkQuat = new THREE.Quaternion();
  setQuatFromUp(trunkQuat, axisDir);
  const trunkMatrix = new THREE.Matrix4().compose(basePos, trunkQuat, ONE);

  geo.applyMatrix4(trunkMatrix);
  outGeoms.push(geo);

  for (let i = 0; i < branchCount; i++) {
    const slot = (i + range(rand, 0.15, 0.85)) / branchCount;
    const bFrac = branchFracMin + (branchFracMax - branchFracMin) * slot;
    const by = bFrac * height;
    const bAz = range(rand, 0, Math.PI * 2);
    const bElev = range(rand, 10, 60) * DEG2RAD;
    const cosE = Math.cos(bElev);
    const bDir = new THREE.Vector3(cosE * Math.cos(bAz), Math.sin(bElev), cosE * Math.sin(bAz));
    const rTrunk = rBot + (rTop - rBot) * bFrac;
    const rBranch = rTrunk * range(rand, 0.3, 0.4);
    const bLen = range(rand, branchLenMin, branchLenMax);
    const { ox, oz } = trunkOffset(bFrac, rBot, rTop, wobble);

    colorAt(by, bFrac, bAz, _tmpCol);
    outGeoms.push(buildBranchStub(new THREE.Vector3(ox, by, oz), bDir, bLen, rBranch, _tmpCol, trunkMatrix));
  }
}

function tryBuildGroundedLog(opts, rand, outGeoms) {
  const {
    cx,
    cz,
    len,
    r,
    az,
    radialSegs,
    heightSegs,
    color,
    allowBranches,
    lift = 0,
    bow = 0,
    branchChance = 0.34,
    branchMin = 1,
    branchMax = 3,
    branchLenMax = 1.15,
    maxGap = 0.35,
  } = opts;
  const hx = Math.cos(az) * len * 0.5;
  const hz = Math.sin(az) * len * 0.5;
  const ax = cx - hx;
  const azp = cz - hz;
  const bx = cx + hx;
  const bzp = cz + hz;
  const ay = heightAt(ax, azp) + 0.5 * r;
  const by = heightAt(bx, bzp) + 0.5 * r + lift;

  for (let k = 1; k <= 5; k++) {
    const u = k / 6;
    const px = ax + (bx - ax) * u;
    const py = ay + (by - ay) * u;
    const pz = azp + (bzp - azp) * u;
    const gy = heightAt(px, pz);
    const diff = py - gy;
    if (diff < -0.35 || diff > lift + maxGap) {
      return false;
    }
  }

  _vecA.set(ax, ay, azp);
  _vecB.set(bx, by, bzp);
  _dir.subVectors(_vecB, _vecA);
  const actualLen = _dir.length();
  if (actualLen < 0.2) return false;
  _dir.divideScalar(actualLen);
  _mid.addVectors(_vecA, _vecB).multiplyScalar(0.5);

  const geo = new THREE.CylinderGeometry(0.75 * r, r, actualLen, radialSegs, heightSegs);
  if (bow !== 0) {
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      pos.setX(i, pos.getX(i) + bow * Math.sin(Math.PI * (y / actualLen + 0.5)));
    }
    geo.computeVertexNormals();
  }
  scaleVRepeat(geo, Math.max(1, actualLen / 3));
  setUniformColor(geo, color);

  setQuatFromUp(_quat, _dir);
  _bowAxis.set(1, 0, 0).applyQuaternion(_quat);
  _matWorld.compose(_mid, _quat, ONE);
  geo.applyMatrix4(_matWorld);
  outGeoms.push(geo);

  if (lift > 0.3) {
    const perpX = -Math.sin(az);
    const perpZ = Math.cos(az);
    const firstSide = rand() < 0.5 ? 1 : -1;
    const supportUs = [0.68, 0.93];
    for (let i = 0; i < supportUs.length; i++) {
      const u = supportUs[i];
      const sPos = new THREE.Vector3()
        .lerpVectors(_vecA, _vecB, u)
        .addScaledVector(_bowAxis, bow * Math.sin(Math.PI * u));
      const side = i === 0 ? firstSide : -firstSide;
      const splay = range(rand, 10, 25) * DEG2RAD;
      const sinS = Math.sin(splay);
      const cosS = Math.cos(splay);
      const sDir = new THREE.Vector3(side * sinS * perpX, -cosS, side * sinS * perpZ);
      const hAbove = Math.max(0, sPos.y - heightAt(sPos.x, sPos.z));
      const sLen = (hAbove + 0.3) / cosS;
      outGeoms.push(buildBranchStub(sPos, sDir, sLen, 0.4 * r, color, IDENTITY));
    }
  }

  if (allowBranches && rand() < branchChance) {
    const count = intRange(rand, branchMin, branchMax);
    for (let i = 0; i < count; i++) {
      const u = range(rand, 0.2, 0.8);
      const bPos = new THREE.Vector3()
        .lerpVectors(_vecA, _vecB, u)
        .addScaledVector(_bowAxis, bow * Math.sin(Math.PI * u));
      const rAtU = r * (1 - 0.25 * u);
      const side = rand() < 0.5 ? 1 : -1;
      const bAz = az + side * range(rand, 0.45, 1.35);
      const bElev = range(rand, 15, 58) * DEG2RAD;
      const cosE = Math.cos(bElev);
      const bDir = new THREE.Vector3(cosE * Math.cos(bAz), Math.sin(bElev), cosE * Math.sin(bAz));
      const bLen = range(rand, 0.35, branchLenMax);
      const bRad = rAtU * range(rand, 0.3, 0.42);
      outGeoms.push(buildBranchStub(bPos, bDir, bLen, bRad, color, IDENTITY));
    }
  }

  return true;
}

function makeTinted(baseCol, rand, spread) {
  const c = baseCol.clone();
  c.multiplyScalar(1 - spread + 2 * spread * rand());
  return c;
}

function buildNamedLandmarks(rand, snagGeoms, placedBases) {
  const cTallLow = new THREE.Color('#463a33');
  const cTallHigh = new THREE.Color('#f4f1ea').multiplyScalar(1.35);
  const cStumpLow = new THREE.Color('#4a372f');
  const cStumpMid = new THREE.Color('#6f5547');
  const cStumpTop = new THREE.Color('#8d8780');
  const cCharDark = new THREE.Color('#2b2725');
  const cSnagAPale = new THREE.Color('#8f8a80');
  const cFaceDark = new THREE.Color('#2e2622');

  const { tallSnag, stump, snagA, snagB, faceTrunk } = LANDMARKS;

  buildStandingSnag(
    {
      x: tallSnag.x,
      z: tallSnag.z,
      height: tallSnag.height,
      rBot: 0.3,
      rTop: 0.16,
      radialSegs: 10,
      heightSegs: 16,
      branchCount: 5,
      branchLenMin: 0.3,
      branchLenMax: 0.9,
      branchFracMin: 0.52,
      branchFracMax: 0.93,
      colorAt: (y, _f, angle, out) => {
        const boundary = 5.9 + 0.5 * Math.sin(2 * angle + 0.7);
        const t = smoothstep(boundary - 0.4, boundary + 0.4, y);
        out.copy(cTallLow).lerp(cTallHigh, t);
      },
    },
    rand,
    snagGeoms
  );
  placedBases.push({ x: tallSnag.x, z: tallSnag.z });

  buildStandingSnag(
    {
      x: stump.x,
      z: stump.z,
      height: stump.height + 0.4,
      rBot: 0.2,
      rTop: 0.16,
      radialSegs: 12,
      heightSegs: 6,
      brokenTop: true,
      branchCount: 0,
      colorAt: (_y, frac, _a, out) => {
        out.copy(cStumpLow).lerp(cStumpMid, clamp(frac / 0.8, 0, 1));
        out.lerp(cStumpTop, smoothstep(0.86, 1.0, frac));
      },
    },
    rand,
    snagGeoms
  );
  placedBases.push({ x: stump.x, z: stump.z });

  buildStandingSnag(
    {
      x: snagA.x,
      z: snagA.z,
      height: snagA.height,
      rBot: 0.17,
      rTop: 0.07,
      leanRad: Math.abs(snagA.leanDeg) * DEG2RAD,
      leanAz: snagA.leanDeg >= 0 ? 0 : Math.PI,
      radialSegs: 9,
      heightSegs: 10,
      branchCount: 6,
      branchLenMin: 0.6,
      branchLenMax: 2.0,
      branchFracMin: 0.5,
      branchFracMax: 0.93,
      colorAt: (_y, frac, angle, out) => {
        const streak = smoothstep(0.6, 0.74, frac) * smoothstep(0.0, 0.65, Math.cos(angle - 1.2));
        out.copy(cCharDark).lerp(cSnagAPale, streak);
      },
    },
    rand,
    snagGeoms
  );
  placedBases.push({ x: snagA.x, z: snagA.z });

  buildStandingSnag(
    {
      x: snagB.x,
      z: snagB.z,
      height: snagB.height,
      rBot: 0.09,
      rTop: 0.04,
      radialSegs: 7,
      heightSegs: 6,
      branchCount: 3,
      branchLenMin: 0.3,
      branchLenMax: 0.85,
      branchFracMin: 0.45,
      branchFracMax: 0.9,
      colorAt: (_y, _f, _a, out) => out.copy(cCharDark),
    },
    rand,
    snagGeoms
  );
  placedBases.push({ x: snagB.x, z: snagB.z });

  buildStandingSnag(
    {
      x: faceTrunk.x,
      z: faceTrunk.z,
      height: faceTrunk.height,
      rBot: 0.24,
      rTop: 0.16,
      leanRad: Math.abs(faceTrunk.leanDeg) * DEG2RAD,
      leanAz: faceTrunk.leanDeg >= 0 ? 0 : Math.PI,
      radialSegs: 10,
      heightSegs: 6,
      brokenTop: true,
      branchCount: 2,
      branchLenMin: 0.45,
      branchLenMax: 1.1,
      branchFracMin: 0.45,
      branchFracMax: 0.85,
      colorAt: (_y, _f, _a, out) => out.copy(cFaceDark),
    },
    rand,
    snagGeoms
  );
  placedBases.push({ x: faceTrunk.x, z: faceTrunk.z });
}

function buildScatteredSnags(rand, snagGeoms, placedBases) {
  const cGreyLow = new THREE.Color('#5e5852');
  const cGreyHigh = new THREE.Color('#cfcabf');
  const cCharLow = new THREE.Color('#3b3531');
  const cCharHigh = new THREE.Color('#59524b');
  const cPale = new THREE.Color('#a8a399');
  const cDark = new THREE.Color('#3f3934');
  const cMidGrey = new THREE.Color('#4f4a45');
  const { snagA, snagB } = LANDMARKS;

  function canPlace(x, z, clearAB) {
    if (z > 10) return false;
    if (z > -8 && x > -32 && x < 13) return false;
    if (clearAB) {
      if (Math.hypot(x - snagA.x, z - snagA.z) < 3.0) return false;
      if (Math.hypot(x - snagB.x, z - snagB.z) < 3.0) return false;
    }
    for (let i = 0; i < placedBases.length; i++) {
      const b = placedBases[i];
      if (Math.hypot(x - b.x, z - b.z) < 1.8) return false;
    }
    return true;
  }

  const regions = [
    { count: 110, xMin: -62, xMax: -9, zMin: -62, zMax: 4, hMin: 4, hMax: 10, rMin: 0.06, rMax: 0.11, maxLean: 14, style: 'grey', clearAB: false },
    { count: 14, xMin: 4, xMax: 45, zMin: -14, zMax: 9, hMin: 3.5, hMax: 9, rMin: 0.04, rMax: 0.1, maxLean: 8, style: 'split', clearAB: true },
    { count: 30, xMin: -18, xMax: 70, zMin: -62, zMax: -16, hMin: 3, hMax: 8.5, rMin: 0.04, rMax: 0.1, maxLean: 18, style: 'face', clearAB: false },
    { count: 30, xMin: -70, xMax: 40, zMin: -95, zMax: -62, hMin: 5, hMax: 11, rMin: 0.035, rMax: 0.07, maxLean: 6, style: 'skyline', clearAB: false },
    { count: 20, xMin: -90, xMax: -48, zMin: -70, zMax: 0, hMin: 4, hMax: 9, rMin: 0.04, rMax: 0.1, maxLean: 10, style: 'split', clearAB: false },
  ];

  for (let rIdx = 0; rIdx < regions.length; rIdx++) {
    const reg = regions[rIdx];
    for (let n = 0; n < reg.count; n++) {
      let px = 0;
      let pz = 0;
      let placed = false;
      for (let tries = 0; tries < 40; tries++) {
        px = range(rand, reg.xMin, reg.xMax);
        pz = range(rand, reg.zMin, reg.zMax);
        if (canPlace(px, pz, reg.clearAB)) {
          placed = true;
          break;
        }
      }
      if (!placed) continue;
      placedBases.push({ x: px, z: pz });

      const rBot = range(rand, reg.rMin, reg.rMax);
      const shade = range(rand, 0.9, 1.1);
      let colorAt;

      if (reg.style === 'grey') {
        const lowC = cGreyLow.clone().multiplyScalar(shade);
        const highC = cGreyHigh.clone().multiplyScalar(shade);
        colorAt = (_y, frac, _a, out) => out.copy(lowC).lerp(highC, smoothstep(0.15, 0.7, frac));
      } else if (reg.style === 'split') {
        const isTwoTone = rand() < 0.25;
        const lowC = cCharLow.clone().multiplyScalar(shade);
        const highC = (isTwoTone ? cPale : cCharHigh).clone().multiplyScalar(shade);
        colorAt = isTwoTone
          ? (_y, frac, _a, out) => out.copy(lowC).lerp(highC, smoothstep(0.34, 0.48, frac))
          : (_y, frac, _a, out) => out.copy(lowC).lerp(highC, frac);
      } else if (reg.style === 'face') {
        const isTwoTone = rand() < 0.35;
        const lowC = cDark.clone().multiplyScalar(shade);
        if (isTwoTone) {
          const highC = cPale.clone().multiplyScalar(shade);
          colorAt = (_y, frac, _a, out) => out.copy(lowC).lerp(highC, smoothstep(0.3, 0.5, frac));
        } else {
          colorAt = (_y, _f, _a, out) => out.copy(lowC);
        }
      } else {
        const baseC = cMidGrey.clone().multiplyScalar(shade);
        colorAt = (_y, _f, _a, out) => out.copy(baseC);
      }

      buildStandingSnag(
        {
          x: px,
          z: pz,
          height: range(rand, reg.hMin, reg.hMax),
          rBot,
          rTop: rBot * (reg.style === 'grey' ? 0.55 : 0.4),
          leanRad: range(rand, 0, reg.maxLean) * DEG2RAD,
          leanAz: range(rand, 0, Math.PI * 2),
          radialSegs: 7,
          heightSegs: 5,
          branchCount: reg.style === 'grey' ? intRange(rand, 0, 3) : intRange(rand, 0, 5),
          branchLenMin: 0.3,
          branchLenMax: reg.style === 'grey' ? 1.0 : 1.8,
          branchFracMin: 0.35,
          branchFracMax: 0.95,
          colorAt,
        },
        rand,
        snagGeoms
      );
    }
  }
}

function buildFallenLogsAndSticks(rand, logGeoms) {
  const cPaleLog = new THREE.Color('#b4afa5');
  const cCharLog = new THREE.Color('#453d37');
  const cFaceLog = new THREE.Color('#3a322d');
  const cStick = new THREE.Color('#b0aba1');

  const logRegions = [
    { count: 85, xMin: -36, xMax: 46, zMin: -14, zMax: 21, lMin: 3, lMax: 9, rMin: 0.07, rMax: 0.14, paleShare: 0.65, mode: 'mixed' },
    { count: 40, xMin: -30, xMax: 26, zMin: 0, zMax: 24, lMin: 2.5, lMax: 7.5, rMin: 0.07, rMax: 0.14, paleShare: 0.7, mode: 'mixed' },
    { count: 36, xMin: -50, xMax: -10, zMin: -45, zMax: -10, lMin: 3, lMax: 8, rMin: 0.07, rMax: 0.14, paleShare: 0.7, mode: 'mixed' },
    { count: 7, xMin: -6, xMax: 14, zMin: 6, zMax: 22, lMin: 4, lMax: 8, rMin: 0.16, rMax: 0.24, paleShare: 0, mode: 'charBig', branchChance: 1, branchMin: 2, branchMax: 3 },
    { count: 12, xMin: -12, xMax: 60, zMin: -55, zMax: -16, lMin: 3.5, lMax: 9, rMin: 0.08, rMax: 0.14, paleShare: 0.25, mode: 'face' },
    { count: 12, xMin: -8, xMax: 58, zMin: -50, zMax: -16, lMin: 5, lMax: 10, rMin: 0.2, rMax: 0.32, paleShare: 0, mode: 'faceBig', radialSegs: 8, heightSegs: 6, maxGap: 0.6, branchChance: 1, branchMin: 3, branchMax: 5, branchLenMax: 1.8, maxTries: 80 },
  ];

  for (let rIdx = 0; rIdx < logRegions.length; rIdx++) {
    const reg = logRegions[rIdx];
    const radialSegs = reg.radialSegs ?? 6;
    const heightSegs = reg.heightSegs ?? 4;
    const maxTries = reg.maxTries ?? 30;
    const maxGap = reg.maxGap ?? 0.35;
    const branchChance = reg.branchChance ?? 0.34;
    const branchMin = reg.branchMin ?? 1;
    const branchMax = reg.branchMax ?? 3;
    const branchLenMax = reg.branchLenMax ?? 1.15;
    const isFace = reg.mode === 'face' || reg.mode === 'faceBig';

    for (let n = 0; n < reg.count; n++) {
      const isPale = rand() < reg.paleShare;
      const col =
        reg.mode === 'faceBig'
          ? makeTinted(cFaceLog, rand, 0.12)
          : isPale
            ? makeTinted(cPaleLog, rand, 0.18)
            : makeTinted(reg.mode === 'face' ? cFaceLog : cCharLog, rand, 0.08);
      const len = range(rand, reg.lMin, reg.lMax);
      const r = range(rand, reg.rMin, reg.rMax);
      const bow =
        reg.mode === 'faceBig'
          ? (rand() < 0.5 ? -1 : 1) * range(rand, 0.03, 0.07) * len
          : (rand() < 0.5 ? -1 : 1) * range(rand, 0.01, 0.04) * len;
      const lift =
        reg.mode === 'mixed'
          ? rand() < 0.35
            ? 0
            : range(rand, 0.5, 1.2)
          : reg.mode === 'charBig'
            ? range(rand, 0.5, 0.9)
            : reg.mode === 'face'
              ? range(rand, 0, 0.3)
              : 0;

      for (let tries = 0; tries < maxTries; tries++) {
        const cx = range(rand, reg.xMin, reg.xMax);
        const cz = range(rand, reg.zMin, reg.zMax);
        const az = isFace
          ? (rand() < 0.5 ? -1 : 1) * range(rand, 18, 55) * DEG2RAD + (rand() < 0.5 ? 0 : Math.PI)
          : range(rand, 0, Math.PI * 2);

        if (
          tryBuildGroundedLog(
            {
              cx,
              cz,
              len,
              r,
              az,
              radialSegs,
              heightSegs,
              color: col,
              allowBranches: true,
              lift,
              bow,
              branchChance,
              branchMin,
              branchMax,
              branchLenMax,
              maxGap,
            },
            rand,
            logGeoms
          )
        ) {
          break;
        }
      }
    }
  }

  for (let c = 0; c < 30; c++) {
    const inBottomLeft = c < 14;
    const centerX = inBottomLeft ? range(rand, -24, -5) : range(rand, -30, 34);
    const centerZ = inBottomLeft ? range(rand, -4, 9) : range(rand, -10, 20);
    const stickCount = inBottomLeft ? intRange(rand, 10, 14) : intRange(rand, 6, 9);

    for (let s = 0; s < stickCount; s++) {
      const len = range(rand, 1.2, 3.5);
      const r = range(rand, 0.03, 0.055);
      const col = makeTinted(cStick, rand, 0.15);
      const lift = range(rand, 0.1, 0.6);
      const bow = (rand() < 0.5 ? -1 : 1) * range(rand, 0.01, 0.04) * len;

      for (let tries = 0; tries < 30; tries++) {
        const offDist = Math.sqrt(rand()) * 1.6;
        const offAng = range(rand, 0, Math.PI * 2);
        const cx = centerX + Math.cos(offAng) * offDist;
        const cz = centerZ + Math.sin(offAng) * offDist;
        const az = range(rand, 0, Math.PI * 2);

        if (
          tryBuildGroundedLog(
            { cx, cz, len, r, az, radialSegs: 5, heightSegs: 3, color: col, allowBranches: false, lift, bow },
            rand,
            logGeoms
          )
        ) {
          break;
        }
      }
    }
  }
}

function buildMergedMesh(geoms, material, name) {
  const merged = mergeGeometries(geoms, false);
  for (let i = 0; i < geoms.length; i++) {
    geoms[i].dispose();
  }
  const mesh = new THREE.Mesh(merged, material);
  mesh.name = name;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export async function build(ctx) {
  const rand = createRng(20250417);
  const grain = createWoodGrainTexture(rand);
  const woodMaterial = new THREE.MeshLambertMaterial({
    map: grain,
    vertexColors: true,
  });

  const snagGeoms = [];
  const logGeoms = [];
  const placedBases = [];

  buildNamedLandmarks(rand, snagGeoms, placedBases);
  buildScatteredSnags(rand, snagGeoms, placedBases);
  buildFallenLogsAndSticks(rand, logGeoms);

  if (snagGeoms.length > 0) {
    ctx.scene.add(buildMergedMesh(snagGeoms, woodMaterial, 'snags'));
  }
  if (logGeoms.length > 0) {
    ctx.scene.add(buildMergedMesh(logGeoms, woodMaterial, 'fallenLogs'));
  }
}
