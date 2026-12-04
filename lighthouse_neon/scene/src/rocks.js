import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

// ---------- Math & Deterministic Noise ----------

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function smin(a, b, k) {
  if (k <= 0) return a < b ? a : b;
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return (a < b ? a : b) - h * h * k * 0.25;
}

function smax(a, b, k) {
  if (k <= 0) return a > b ? a : b;
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return (a > b ? a : b) + h * h * k * 0.25;
}

function hashInt(n) {
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function hash2(ix, iz, seed) {
  return hashInt(
    Math.imul(ix, 374761393) +
      Math.imul(iz, 668265263) +
      Math.imul(seed, 1442695041)
  );
}

function hash3(ix, iy, iz, seed) {
  return hashInt(
    Math.imul(ix, 374761393) +
      Math.imul(iy, 668265263) +
      Math.imul(iz, 2147483647) +
      Math.imul(seed, 1442695041)
  );
}

function fade5(t) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function valueNoise2D(x, z, seed) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = fade5(x - ix);
  const fz = fade5(z - iz);
  const v00 = hash2(ix, iz, seed);
  const v10 = hash2(ix + 1, iz, seed);
  const v01 = hash2(ix, iz + 1, seed);
  const v11 = hash2(ix + 1, iz + 1, seed);
  const a = v00 + (v10 - v00) * fx;
  const b = v01 + (v11 - v01) * fx;
  return (a + (b - a) * fz) * 2 - 1;
}

function valueNoise3D(x, y, z, seed) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = fade5(x - ix);
  const fy = fade5(y - iy);
  const fz = fade5(z - iz);
  const c000 = hash3(ix, iy, iz, seed);
  const c100 = hash3(ix + 1, iy, iz, seed);
  const c010 = hash3(ix, iy + 1, iz, seed);
  const c110 = hash3(ix + 1, iy + 1, iz, seed);
  const c001 = hash3(ix, iy, iz + 1, seed);
  const c101 = hash3(ix + 1, iy, iz + 1, seed);
  const c011 = hash3(ix, iy + 1, iz + 1, seed);
  const c111 = hash3(ix + 1, iy + 1, iz + 1, seed);
  const x00 = c000 + (c100 - c000) * fx;
  const x10 = c010 + (c110 - c010) * fx;
  const x01 = c001 + (c101 - c001) * fx;
  const x11 = c011 + (c111 - c011) * fx;
  const y0 = x00 + (x10 - x00) * fy;
  const y1 = x01 + (x11 - x01) * fy;
  return (y0 + (y1 - y0) * fz) * 2 - 1;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- Monotone Cubic Hermite (PCHIP) ----------

function makePchip(xs, ys, clampEnds = true) {
  const n = xs.length;
  const h = new Float64Array(n - 1);
  const d = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    d[i] = (ys[i + 1] - ys[i]) / h[i];
  }
  const m = new Float64Array(n);
  m[0] = clampEnds ? 0 : d[0];
  m[n - 1] = clampEnds ? 0 : d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
    }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0;
    let hi = n - 2;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (x < xs[mid + 1]) hi = mid;
      else lo = mid + 1;
    }
    const dx = h[lo];
    const t = (x - xs[lo]) / dx;
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return h00 * ys[lo] + h10 * dx * m[lo] + h01 * ys[lo + 1] + h11 * dx * m[lo + 1];
  };
}

function evalPchip4(x, x0, x1, x2, x3, y0, y1, y2, y3) {
  if (x <= x0) return y0;
  if (x >= x3) return y3;
  const h0 = x1 - x0;
  const h1 = x2 - x1;
  const h2 = x3 - x2;
  const d0 = (y1 - y0) / h0;
  const d1 = (y2 - y1) / h1;
  const d2 = (y3 - y2) / h2;
  const m1 =
    d0 * d1 <= 0 ? 0 : (3 * (h0 + h1)) / ((2 * h1 + h0) / d0 + (h1 + 2 * h0) / d1);
  const m2 =
    d1 * d2 <= 0 ? 0 : (3 * (h1 + h2)) / ((2 * h2 + h1) / d1 + (h2 + 2 * h1) / d2);
  let xa, dx, ya, yb, ma, mb;
  if (x < x1) {
    xa = x0; dx = h0; ya = y0; yb = y1; ma = 0; mb = m1;
  } else if (x < x2) {
    xa = x1; dx = h1; ya = y1; yb = y2; ma = m1; mb = m2;
  } else {
    xa = x2; dx = h2; ya = y2; yb = y3; ma = m2; mb = 0;
  }
  const t = (x - xa) / dx;
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    (2 * t3 - 3 * t2 + 1) * ya +
    (t3 - 2 * t2 + t) * dx * ma +
    (-2 * t3 + 3 * t2) * yb +
    (t3 - t2) * dx * mb
  );
}

// ---------- True-Border 2D Voronoi ----------

const _vor = { edge: 0, hash1: 0, hash2: 0 };

function voronoi2D(x, z, seed) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;

  let md1 = 1e9;
  let md2 = 1e9;
  let mrx = 0;
  let mrz = 0;
  let b1x = 0;
  let b1z = 0;
  let b2x = 0;
  let b2z = 0;

  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      const cz = iz + dz;
      const jx = 0.12 + 0.76 * hash2(cx, cz, seed);
      const jz = 0.12 + 0.76 * hash2(cx, cz, seed + 17);
      const rx = dx + jx - fx;
      const rz = dz + jz - fz;
      const d2 = rx * rx + rz * rz;
      if (d2 < md1) {
        md2 = md1;
        b2x = b1x;
        b2z = b1z;
        md1 = d2;
        mrx = rx;
        mrz = rz;
        b1x = cx;
        b1z = cz;
      } else if (d2 < md2) {
        md2 = d2;
        b2x = cx;
        b2z = cz;
      }
    }
  }

  let minEdge = 1e9;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = ix + dx;
      const cz = iz + dz;
      if (cx === b1x && cz === b1z) continue;
      const jx = 0.12 + 0.76 * hash2(cx, cz, seed);
      const jz = 0.12 + 0.76 * hash2(cx, cz, seed + 17);
      const rx = dx + jx - fx;
      const rz = dz + jz - fz;
      const vx = rx - mrx;
      const vz = rz - mrz;
      const vLen = Math.hypot(vx, vz);
      if (vLen > 1e-5) {
        const edge = (0.5 * (mrx + rx) * vx + 0.5 * (mrz + rz) * vz) / vLen;
        if (edge < minEdge) {
          minEdge = edge;
          b2x = cx;
          b2z = cz;
        }
      }
    }
  }

  _vor.edge = minEdge;
  _vor.hash1 = hash2(b1x, b1z, seed + 53);
  _vor.hash2 = hash2(b2x, b2z, seed + 53);
  return _vor;
}

// ---------- Macro Terrain Profile ----------

const crestProfile = makePchip(
  [-17, -13, -5, 0, 5, 17, 23, 45, 70, 90, 105],
  [8.5, 11.0, 11.0, 12.0, 11.0, 9.2, 8.5, 7.0, 3.0, -0.5, -3.0],
  true
);

const leftZProfile = makePchip(
  [-75, -62, -20, 5, 45, 60, 70, 95, 130],
  [-3.0, 0.0, 8.5, 8.5, 3.0, 2.0, 1.65, 1.45, 1.3],
  true
);

function shoreZAt(x) {
  return 61.5 + 1.3 * valueNoise2D(x * 0.055 + 3.1, 17.4, 501);
}

function domeFootZ(x) {
  const sR = smoothstep(-9, 5, x);
  return 15 + 9 * sR;
}

function baseHeight(x, z) {
  const crest = crestProfile(x);
  const backFade = 1 - smoothstep(20, 64, -z);
  const seaDropBack = 3.0 * smoothstep(55, 74, -z);

  // Right headland dome & lower slab shelf
  const sR = smoothstep(-9, 5, x);
  const zf = domeFootZ(x);        // foot of the face: z 15 at the left end, z 24 for x >= 5
  const hfRaw = 6.4 - 4.4 * sR;   // foot height: 6.4 m at the left end, 2.0 m for x >= 5
  const xSeaFade = 1 - smoothstep(55, 88, x);
  const xSubDrop = -3.0 * smoothstep(82, 96, x);
  const hfEff = Math.min(hfRaw * xSeaFade + xSubDrop * (1 - xSeaFade), crest - 0.2);

  // Rounded shoulder mound plateau extends slightly forward around x in [-12, -5]
  const shoulderBump = Math.exp(-Math.pow((x + 8.5) / 3.8, 2));
  const z0 = 4.5 + 2.5 * shoulderBump;

  let domeFace;
  if (z <= z0) {
    domeFace = crest;
  } else {
    const t = (z - z0) / (zf - z0);
    const drop = Math.max(0, crest - hfEff);
    if (t <= 1) {
      domeFace = crest - drop * Math.pow(t, 2.3);
    } else {
      domeFace = hfEff - drop * 2.3 * (t - 1);
    }
  }

  const zShore = shoreZAt(x);
  const h56 = 1.0 * xSeaFade + xSubDrop * (1 - xSeaFade);
  const hShore = xSubDrop;
  const slabShelf = evalPchip4(z, zf, 56, zShore, 75, hfEff, h56, hShore, -3.0);

  let rightMass = smax(domeFace, slabShelf, 0.55);
  rightMass = rightMass * backFade - seaDropBack;
  // Taper rightMass below left ridge past x = -17 so left skyline stays clean at 8.5
  rightMass -= 6.0 * smoothstep(-16.5, -21.0, x);

  // Left ridge & foreground shelf + west shore of cove
  const lz = leftZProfile(z);
  const leftCove = evalPchip4(
    x,
    -16.0,
    -12.5,
    -10.5,
    -4.0,
    lz,
    Math.min(lz, 1.2),
    Math.min(lz, 0.0),
    Math.min(lz, -3.0)
  );

  // Smooth union above water; strict max <= 0 below water so cove stays open
  const kUnion = 0.4 * smoothstep(0.0, 0.8, Math.max(leftCove, rightMass));
  let h = smax(leftCove, rightMass, kUnion);

  // Flat lighthouse pad: exactly 12.0 inside r <= 4.5
  const r = Math.hypot(x, z);
  const padW = 1 - smoothstep(4.5, 5.1, r);
  h = h * (1 - padW) + 12.0 * padW;

  return h;
}

// ---------- Bedrock Detail + Sightline/Seabed Guards ----------

const SLAB_LEN = Math.hypot(1, 0.45);
const SLAB_UX = 1 / SLAB_LEN;
const SLAB_UZ = 0.45 / SLAB_LEN;
const SLAB_PX = -SLAB_UZ;
const SLAB_PZ = SLAB_UX;

const _evalOut = { height: 0, base: 0, grooveOcc: 0 };

function evaluateTerrain(x, z, out) {
  const bh = baseHeight(x, z);
  const r = Math.hypot(x, z);
  const padFade = smoothstep(5.5, 8.8, r);

  let detail = 0;
  let grooveOcc = 0;

  if (padFade > 0) {
    // Domain warp (~2.5 m) to break any straight/parallel lines
    const wx =
      x +
      2.35 * valueNoise2D(x * 0.072 + 11.3, z * 0.072 - 5.7, 101) +
      0.5 * valueNoise2D(x * 0.16 - 4.1, z * 0.16 + 9.2, 103) +
      4.0 * valueNoise2D(x * 0.026 + 3.7, z * 0.026 - 8.9, 105);
    const wz =
      z +
      2.35 * valueNoise2D(x * 0.072 - 19.1, z * 0.072 + 8.4, 102) +
      0.5 * valueNoise2D(x * 0.16 + 7.6, z * 0.16 - 12.8, 104) +
      4.0 * valueNoise2D(x * 0.026 - 14.2, z * 0.026 + 6.3, 106);

    const zFoot = domeFootZ(x);
    const domeMask =
      smoothstep(-18, -14, x) * (1 - smoothstep(zFoot + 1, zFoot + 5, z));

    // Major joints: ~9 m cells, whaleback dome bulge (+0.5 m), deep V-U grooves (0.7..1.1 m)
    const vMaj = voronoi2D(wx / 9.0, wz / 9.0, 211);
    const majEdgeM = vMaj.edge * 9.0;
    const majT = clamp(majEdgeM / 0.62, 0, 1);
    const majF = smoothstep(-0.25, 0.25, valueNoise2D(wx * 0.07 - 31.4, wz * 0.07 + 12.6, 217));
    const majFade = 0.25 + 0.75 * majF;
    const majGroove =
      majFade * (0.55 * (1 - majT * majT * (3 - 2 * majT)) + 0.45 * Math.pow(1 - majT, 1.7));
    const majDepth = 0.7 + 0.4 * (0.5 + 0.5 * valueNoise2D(wx * 0.06, wz * 0.06, 215));
    const domeU = clamp(majEdgeM / 3.4, 0, 1);
    const majBulge = 0.35 * (1 - majF) + 0.5 * domeU * (2 - domeU) * majF;

    // Large elongated slabs on the dome face
    let effMajGroove = majGroove;
    let effMajGrooveDepth = majDepth * majGroove;
    let effMajBulge = majBulge;

    if (domeMask > 0) {
      const du = 0.80 * wx + 0.60 * wz;
      const dv = -0.60 * wx + 0.80 * wz;
      const vDome = voronoi2D(du / 13.0, dv / 8.0, 261);
      const domeEdgeM = vDome.edge * 8.0;
      const dF = smoothstep(-0.30, 0.20, valueNoise2D(wx * 0.085 + 21.7, wz * 0.085 - 13.1, 267));
      const dFade = 0.20 + 0.80 * dF;
      const dMajT = clamp(domeEdgeM / 0.8, 0, 1);
      const dMajGroove =
        dFade * (0.55 * (1 - dMajT * dMajT * (3 - 2 * dMajT)) + 0.45 * Math.pow(1 - dMajT, 1.7));
      const dMajDepth =
        1.0 + 0.4 * (0.5 + 0.5 * valueNoise2D(wx * 0.06, wz * 0.06, 265));
      const dBulgeU = clamp(domeEdgeM / 2.6, 0, 1);
      const dMajBulge = 0.32 * (1 - dF) + 0.45 * dBulgeU * (2 - dBulgeU) * dF;

      effMajGroove = majGroove * (1 - domeMask) + dMajGroove * domeMask;
      effMajGrooveDepth =
        majDepth * majGroove * (1 - domeMask) + dMajDepth * dMajGroove * domeMask;
      effMajBulge = majBulge * (1 - domeMask) + dMajBulge * domeMask;
    }

    // Minor joints: ~3.5 m cells
    const vMin = voronoi2D((wx + 37.2) / 3.5, (wz - 24.8) / 3.5, 223);
    const minEdgeM = vMin.edge * 3.5;
    const minT = clamp(minEdgeM / 0.4, 0, 1);
    const minGroove =
      0.5 * (1 - minT * minT * (3 - 2 * minT)) + 0.5 * Math.pow(1 - minT, 1.6);

    // Long diagonal stacked slab ledges on mid slopes & lower shelf
    const slabMask =
      smoothstep(0.6, 1.6, bh) * (1 - smoothstep(7.0, 8.2, bh)) * (1 - domeMask);
    let slabDisp = 0;
    let slabGroove = 0;
    if (slabMask > 0) {
      const sBend = 4.5 * valueNoise2D(x * 0.03 + 6.2, z * 0.03 - 9.4, 243);
      const sF = 0.30 + 0.70 * smoothstep(-0.35, 0.15, valueNoise2D(x * 0.045 - 17.3, z * 0.045 + 4.8, 245));
      const sAlong = wx * SLAB_UX + wz * SLAB_UZ;
      const sPerp = wx * SLAB_PX + wz * SLAB_PZ + sBend;
      const vSlab = voronoi2D(sAlong / 9.0, sPerp / 3.4, 241);
      const slabEdgeM = vSlab.edge * 3.4;
      const off1 = (vSlab.hash1 - 0.5) * 0.9;
      const off2 = (vSlab.hash2 - 0.5) * 0.9;
      const stepT = smoothstep(0.0, 0.48, slabEdgeM);
      const stepOffset = off1 * (0.5 + 0.5 * stepT) + off2 * (0.5 - 0.5 * stepT);
      const sgT = clamp(slabEdgeM / 0.38, 0, 1);
      slabGroove = (1 - sgT * sgT * (3 - 2 * sgT)) * slabMask * sF;
      slabDisp = (stepOffset - 0.22 * (1 - sgT * sgT * (3 - 2 * sgT))) * slabMask * sF;
    }

    // Flatter plates on diagonal slab slopes and reduced minor joints on dome/slabs
    effMajBulge *= 1 - 0.75 * slabMask;
    const minScale = (1 - 0.7 * domeMask) * (1 - 0.6 * slabMask);
    const minDepth = 0.3 * minScale;

    // Broad undulation (+-0.4 m)
    const undul = 0.4 * valueNoise2D(x * 0.045 + 2.3, z * 0.045 - 6.1, 301);

    // Keep ledges from rising in front of the water sightline
    const waterSightFade = 1 - smoothstep(60, 64, z) * smoothstep(-14, -12, x);
    const posDetail =
      Math.max(0, effMajBulge + undul + Math.max(0, slabDisp)) * waterSightFade;
    const negDetail =
      -effMajGrooveDepth -
      minDepth * minGroove +
      Math.min(0, undul) +
      Math.min(0, slabDisp);

    // Prevent detail from lifting seabed or shoreline out of water
    const posWaterFade = smoothstep(-0.15, 0.7, bh);
    const allWaterFade = smoothstep(-1.2, 0.2, bh);

    detail = (posDetail * posWaterFade + negDetail * allWaterFade) * padFade;
    grooveOcc = clamp(
      Math.max(effMajGroove, 0.65 * minGroove * minScale, 0.55 * slabGroove) *
        padFade *
        allWaterFade,
      0,
      1
    );
  }

  let h = bh + detail;

  // Pad (12.0) is strictly the highest point of the terrain
  if (r > 5.2) {
    h = smin(h, 11.88, 0.25);
  }

  // Sightline rule: for x in [-16, 10] and z > 4 (outside pad), h <= 11.9 - 0.09 * z
  if (z > 4.5 && x > -18 && x < 12) {
    const sightW =
      smoothstep(4.5, 5.2, r) *
      smoothstep(-18, -16, x) *
      (1 - smoothstep(10, 12, x));
    if (sightW > 0) {
      const limit = 11.9 - 0.09 * z;
      const capped = smin(h, limit, 0.45);
      h = h * (1 - sightW) + capped * sightW;
    }
  }

  // Seabed protection: x > -10.5 and z > 63 always below 0; never push seabed above -0.2
  if (bh <= -0.2) {
    h = Math.min(h, -0.2);
  }
  if (x > -10.5 && z > 63) {
    h = Math.min(h, Math.min(bh, -0.02));
  }
  if (x >= -10 && x <= 6 && z >= 63 && z <= 73) {
    h = Math.min(h, -0.2);
  }

  out.height = h;
  out.base = bh;
  out.grooveOcc = grooveOcc;
  return out;
}

export function heightAt(x, z) {
  return evaluateTerrain(x, z, _evalOut).height;
}

// ---------- Terrain Mesh Builder ----------

function buildTerrainMesh() {
  const geo = new THREE.PlaneGeometry(220, 220, 520, 520);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  const count = pos.count;
  const colors = new Float32Array(count * 3);

  const offsetX = -10;
  const offsetZ = 30;

  const cDome = new THREE.Color('#a69d94');
  const cDomeDark = new THREE.Color('#8e867e');
  const cSlabA = new THREE.Color('#c09a76');
  const cSlabB = new THREE.Color('#a6815f');
  const cWet = new THREE.Color('#2b2622');
  const cSub = new THREE.Color('#1f1c1a');
  const cDomeTmp = new THREE.Color();
  const cTmp = new THREE.Color();

  for (let i = 0; i < count; i++) {
    const wx = pos.getX(i) + offsetX;
    const wz = pos.getZ(i) + offsetZ;
    const ev = evaluateTerrain(wx, wz, _evalOut);
    const y = ev.height;
    pos.setY(i, y);

    // Lower slabs, left ridge, foreground shelf base colour
    const slabMix = 0.5 + 0.5 * valueNoise2D(wx * 0.055 + 5.1, wz * 0.055 - 3.4, 401);
    cTmp.copy(cSlabA).lerp(cSlabB, slabMix);

    // Muted weathered grey dome with irregular position-based boundary and patchy variation
    const nDomeEdge = valueNoise2D(wx * 0.11, wz * 0.11, 451);
    const wDome =
      smoothstep(-19, -15, wx + 2.0 * nDomeEdge) *
      (1 - smoothstep(-2.5, 2.5, wz + 3.0 * nDomeEdge - domeFootZ(wx)));
    if (wDome > 0) {
      const domePatch =
        0.35 * (0.5 + 0.5 * valueNoise2D(wx * 0.12 + 9.3, wz * 0.12 - 4.7, 457));
      cDomeTmp.copy(cDome).lerp(cDomeDark, domePatch);
      cTmp.lerp(cDomeTmp, wDome);
    }

    // +-8% low-frequency perceptual noise variation
    const nVar = 1.0 + 0.13 * valueNoise2D(wx * 0.08 - 7.2, wz * 0.08 + 13.5, 402);
    cTmp.multiplyScalar(nVar);

    // Wet shoreline: narrower band near water
    const nearCove = smoothstep(51, 58, wz) * smoothstep(-20, -13, wx);
    const nearEast = smoothstep(76, 86, wx);
    const nearBack = smoothstep(-50, -60, wz);
    const nearWater = Math.max(nearCove, nearEast, nearBack);
    const wWet = nearWater * (1 - smoothstep(0.3, 1.1, y));
    cTmp.lerp(cWet, wWet);

    // Below sea level
    const wSub = 1 - smoothstep(0.0, 0.15, y);
    cTmp.lerp(cSub, wSub);

    // Baked groove occlusion (~0.45 sRGB at groove bottom)
    const occ = 1 - 0.78 * ev.grooveOcc;
    cTmp.multiplyScalar(occ);

    colors[i * 3] = cTmp.r;
    colors[i * 3 + 1] = cTmp.g;
    colors[i * 3 + 2] = cTmp.b;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.95,
    metalness: 0,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'terrain';
  mesh.position.set(offsetX, 0, offsetZ);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

// ---------- Boulder Builder ----------

function makeUnitIco(detail) {
  const raw = new THREE.IcosahedronGeometry(1, detail);
  raw.deleteAttribute('uv');
  raw.deleteAttribute('normal');
  const merged = mergeVertices(raw, 1e-4);
  raw.dispose();
  return merged;
}

function createBoulderMesh(unitGeo, mat, cfg) {
  const {
    pos: [bx, by, bz],
    radii: [rx, ry, rz],
    color,
    seed,
    boxy = 0,
    wedgeShift = 0,
    crack = null,
    rotY = 0,
    maxWorldY = Infinity,
  } = cfg;

  const geo = unitGeo.clone();
  const posAttr = geo.attributes.position;
  const count = posAttr.count;
  const colors = new Float32Array(count * 3);

  const cosR = Math.cos(rotY);
  const sinR = Math.sin(rotY);

  // Sample ground under boulder footprint so underside rests cleanly on terrain
  const gCenter = heightAt(bx, bz);
  const dxX = rx * 0.55 * cosR;
  const dzX = -rx * 0.55 * sinR;
  const dxZ = rz * 0.55 * sinR;
  const dzZ = rz * 0.55 * cosR;
  const gMin = Math.min(
    gCenter,
    heightAt(bx - dxX, bz - dzX),
    heightAt(bx + dxX, bz + dzX),
    heightAt(bx - dxZ, bz - dzZ),
    heightAt(bx + dxZ, bz + dzZ)
  );
  const targetFloorLocal = clamp(gMin - 0.22 - by, -1.05 * ry, -0.52 * ry);

  const baseCol = new THREE.Color(color);
  const cWaterline = new THREE.Color('#1f1b18');
  const vCol = new THREE.Color();
  const avgR = (rx + ry + rz) / 3;
  const freqCoarse = 1.45 / Math.max(0.5, avgR);
  const freqFine = 4.2 / Math.max(0.5, avgR);

  for (let i = 0; i < count; i++) {
    const nx = posAttr.getX(i);
    const ny = posAttr.getY(i);
    const nz = posAttr.getZ(i);

    let sx = nx;
    let sy = ny;
    let sz = nz;

    // Optional superellipsoid shaping for boxy boulders
    if (boxy > 0) {
      const p = boxy;
      const denom =
        Math.pow(Math.abs(nx), p) +
        Math.pow(Math.abs(ny), p) +
        Math.pow(Math.abs(nz), p);
      const scale = Math.pow(denom, -1 / p);
      sx *= scale;
      sy *= scale;
      sz *= scale;
      // Keep flat top near y = +ry rather than overshooting vertically
      if (sy > 0.96) sy = 0.96 + (sy - 0.96) * 0.25;
    }

    let x = sx * rx;
    let y = sy * ry;
    let z = sz * rz;

    // Asymmetric wedge shaping (B2: peak shifted left, long sloping right face)
    if (wedgeShift !== 0 && ny > -0.15) {
      const up = clamp((ny + 0.15) / 1.15, 0, 1);
      x += wedgeShift * Math.pow(up, 1.35);
      if (nx > 0) {
        y -= 0.18 * ry * nx * up;
      }
    }

    // 3D value noise displacement (~12% coarse + ~3% fine)
    const wx = bx + x;
    const wy = by + y;
    const wz = bz + z;
    const nCoarse = valueNoise3D(wx * freqCoarse, wy * freqCoarse, wz * freqCoarse, seed);
    const nFine = valueNoise3D(wx * freqFine, wy * freqFine, wz * freqFine, seed + 31);
    const disp = 0.12 * nCoarse + 0.03 * nFine;
    x *= 1 + disp;
    y *= 1 + disp * (boxy > 0 && ny > 0.4 ? 0.35 : 1.0);
    z *= 1 + disp;

    // Optional horizontal slab crack
    let crackOcc = 1;
    if (crack) {
      const yc = crack.y + crack.tilt * nx + 0.05 * nCoarse;
      const g = Math.exp(-Math.pow((ny - yc) / crack.width, 2));
      const above = smoothstep(yc - 0.25 * crack.width, yc + 0.75 * crack.width, ny);
      const xzScale = (1 - crack.depth * g) * (1 + 0.04 * above);
      x *= xzScale;
      z *= xzScale;
      crackOcc = 1 - 0.7 * g;
    }

    // Flatten the underside so it seats firmly on the terrain
    if (ny < -0.35) {
      const t = clamp((-0.35 - ny) / 0.65, 0, 1);
      const flatY = -0.35 * ry + (targetFloorLocal + 0.35 * ry) * Math.sin(t * Math.PI * 0.5);
      y = Math.min(y, flatY);
    }

    // Optional local Y rotation before world-space guards
    if (rotY !== 0) {
      const rxp = x * cosR + z * sinR;
      const rzp = -x * sinR + z * cosR;
      x = rxp;
      z = rzp;
    }

    // Hard water-clearance cap if applicable
    const worldX = bx + x;
    const worldZ = bz + z;
    let worldY = by + y;
    if (worldY > maxWorldY) {
      worldY = maxWorldY;
      y = worldY - by;
    }
    if (worldX >= -10 && worldX <= 6 && worldZ >= 63 && worldZ <= 73 && worldY > 0.28) {
      worldY = 0.28;
      y = worldY - by;
    }

    posAttr.setXYZ(i, x, y, z);

    // Vertex colour: base shading, subtle surface variation, crack occlusion, waterline darkening
    const baseShade = 0.56 + 0.44 * smoothstep(-0.75, 0.35, ny);
    const surfVar = 1.0 + 0.12 * nCoarse + 0.05 * nFine;
    vCol.copy(baseCol).multiplyScalar(baseShade * surfVar * crackOcc);
    const wWaterline = 1 - smoothstep(0.15, 0.7, worldY);
    vCol.lerp(cWaterline, wWaterline);
    colors[i * 3] = vCol.r;
    colors[i * 3 + 1] = vCol.g;
    colors[i * 3 + 2] = vCol.b;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'boulder';
  mesh.position.set(bx, by, bz);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

// ---------- Module Export ----------

export async function build(ctx) {
  const { scene } = ctx;

  const terrainMesh = buildTerrainMesh();
  scene.add(terrainMesh);

  // Shared merged unit icosahedron templates for boulders
  const unitGeo = makeUnitIco(14);
  const unitGeoFine = makeUnitIco(26);

  const boulderMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.95,
    metalness: 0,
  });

  const boulderConfigs = [
    // B1: main lower-left boxy slab boulder
    {
      pos: [-23.5, 2.7, 78],
      radii: [4.8, 2.4, 3.6],
      color: '#c49c74',
      seed: 701,
      boxy: 3.0,
      crack: { y: -0.12, tilt: 0.16, depth: 0.14, width: 0.09 },
      maxWorldY: 5.08,
    },
    // B5: large rounded boulder behind B1
    {
      pos: [-27, 3.2, 66],
      radii: [7.0, 2.4, 4.5],
      color: '#b8926e',
      seed: 702,
      crack: { y: 0.05, tilt: -0.12, depth: 0.10, width: 0.08 },
    },
    // B2: bottom-centre asymmetric wedge
    { pos: [-15.0, 2.1, 86], radii: [1.4, 1.55, 1.35], color: '#c29b78', seed: 703, wedgeShift: -0.4, maxWorldY: 3.68 },
    // B3: narrow dark block in the gap
    { pos: [-16.9, 2.2, 84], radii: [0.6, 0.9, 0.7], color: '#5a4939', seed: 704, boxy: 2.4 },
    // B4, B7, B6, B8: foreground & cove-edge boulders
    { pos: [-17.4, 1.9, 89], radii: [0.9, 0.55, 0.8], color: '#a08060', seed: 705, boxy: 2.6 },
    { pos: [-19.8, 2.0, 88], radii: [1.0, 0.8, 0.9], color: '#9a7a5c', seed: 706, boxy: 2.6 },
    { pos: [-12.8, 1.9, 80], radii: [1.3, 1.1, 1.2], color: '#6e5744', seed: 707, boxy: 2.6 },
    { pos: [-11.8, 1.4, 76], radii: [1.0, 0.7, 0.9], color: '#55443a', seed: 708, boxy: 2.4 },
    // Rock in the water (strictly capped <= 0.28)
    { pos: [-8.5, -0.05, 71], radii: [1.6, 0.35, 0.9], color: '#262220', seed: 709, maxWorldY: 0.27 },
  ];

  // 3 small pale skyline boulders on the left ridge crest
  const skylineSpecs = [
    { x: -20.0, y: 8.9, z: 2.0, radii: [1.1, 0.82, 0.95], color: '#aba39a', seed: 721 },
    { x: -18.0, y: 9.0, z: 1.0, radii: [0.95, 0.78, 0.9], color: '#b0a8a0', seed: 722 },
    { x: -16.3, y: 9.3, z: 3.0, radii: [1.0, 0.8, 0.92], color: '#aca49c', seed: 723 },
  ];
  for (const s of skylineSpecs) {
    const gy = heightAt(s.x, s.z);
    const y = Math.max(s.y, gy + s.radii[1] * 0.42);
    boulderConfigs.push({ pos: [s.x, y, s.z], radii: s.radii, color: s.color, seed: s.seed });
  }

  // 16 irregular angular brown shore blocks along far shore (x in [-12, 30], z in [55, 62.5])
  const rng = mulberry32(42197);
  const shoreColA = new THREE.Color('#5a4536');
  const shoreColB = new THREE.Color('#7a5c46');
  const shoreTmp = new THREE.Color();

  for (let i = 0; i < 16; i++) {
    const isWideLedge = i === 2 || i === 6 || i === 11;
    const rx = isWideLedge ? 2.5 + rng() * 0.9 : 0.9 + rng() * 1.5;
    const ry = isWideLedge ? 0.35 + rng() * 0.15 : 0.35 + rng() * 0.4;
    const rz = 0.6 + rng() * 0.7;
    const boxy = 2.3 + rng() * 0.9;
    const rotY = (rng() * 2 - 1) * 0.6;

    // Stratified spread across x in [-12, 30]
    const bx = -12 + ((i + 0.2 + 0.6 * rng()) / 16) * 42;
    let bz = 55.0 + rng() * 7.5;

    // Keep clear of the visible open water window x in [-10, 6], z in [63, 73]
    const ex = Math.abs(rx * Math.cos(rotY)) + Math.abs(rz * Math.sin(rotY));
    const ez = Math.abs(rx * Math.sin(rotY)) + Math.abs(rz * Math.cos(rotY));
    if (bx + ex * 1.15 >= -10 && bx - ex * 1.15 <= 6 && bz + ez * 1.15 > 62.5) {
      bz = Math.min(bz, 62.3 - ez * 1.15);
    }

    const gy = heightAt(bx, bz);
    const by = Math.min(gy + 0.15 * ry, 1.48 - ry);
    shoreTmp.copy(shoreColA).lerp(shoreColB, rng());
    boulderConfigs.push({
      pos: [bx, by, bz],
      radii: [rx, ry, rz],
      color: '#' + shoreTmp.getHexString(),
      seed: 800 + i * 7,
      boxy,
      rotY,
      maxWorldY: 1.48,
    });
  }

  for (const cfg of boulderConfigs) {
    const maxR = Math.max(cfg.radii[0], cfg.radii[1], cfg.radii[2]);
    const tpl = maxR > 3 ? unitGeoFine : unitGeo;
    scene.add(createBoulderMesh(tpl, boulderMat, cfg));
  }

  unitGeo.dispose();
  unitGeoFine.dispose();
}
