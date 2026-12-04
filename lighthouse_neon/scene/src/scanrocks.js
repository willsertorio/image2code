import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { heightAt } from './rocks.js';

const FG_GAIN = 1.0;
const STEP = 220 / 520;

const MODEL_FILES = [
  {
    path: 'assets/models/namaqualand_boulder_05/namaqualand_boulder_05_2k.gltf',
    keys: ['boulder05'],
  },
  {
    path: 'assets/models/namaqualand_boulders_01/namaqualand_boulders_01_1k.gltf',
    keys: ['stoneA', 'stoneB'],
  },
  {
    path: 'assets/models/namaqualand_boulder_03/namaqualand_boulder_03_2k.gltf',
    keys: ['block03'],
  },
  {
    path: 'assets/models/namaqualand_cliff_01/namaqualand_cliff_01_2k.gltf',
    keys: ['cliff01'],
    face: true,
  },
  {
    path: 'assets/models/rock_07/rock_07_1k.gltf',
    keys: ['rock07'],
  },
];

const ZONE_CONFIG = {
  foreground: {
    base: [1.3, 2.7, 0.40],
    gain: FG_GAIN,
  },
  dome: {
    base: [2.0, 10.0, 0.79],
    gain: 1.0,
  },
  slopes: {
    base: [1.0, 6.0, 0.70],
    gain: 1.0,
  },
  shore: {
    base: [0.0, 1.3, 0.55],
    gain: 1.0,
  },
  ridge: {
    base: [8.0, 10.0, 0.80],
    gain: 1.0,
  },
};

const PLACEMENTS = {
  foreground: [
    // A: big left dome, cut by the left edge
    { id: 'A', src: 'boulder05', x: -23.6, z: 78, top: 5.1, size: [12.0, 6.0, 8.5], rot: [2, 8, -3], round: 0.6, tint: '#b29678', desat: 0.64, detail: 0.24, nrm: 0.26, grad: [1.6, 4.8, 0.50] },
    // A2: lower slab under the front of A
    { id: 'A2', src: 'stoneB', x: -23.2, z: 81.2, top: 2.45, size: [9.0, 2.6, 5.0], rot: [0, 6, 2], tint: '#9c8674', desat: 0.6, detail: 0.22, nrm: 0.18, grad: [1.2, 2.4, 0.50] },
    // B: dome behind A
    { id: 'B', src: 'stoneB', x: -27.5, z: 67, top: 5.7, size: [14.0, 6.5, 9.0], rot: [-3, 160, 3], round: 0.6, tint: '#a88e72', desat: 0.62, detail: 0.20, nrm: 0.26, grad: [2.0, 5.2, 0.60] },
    // C: bottom-centre boulder, cut by the bottom edge
    { id: 'C', src: 'boulder05', x: -15.2, z: 86, top: 3.75, size: [2.8, 3.0, 2.6], rot: [2, 20, -6], tint: '#b89a82', desat: 0.65, detail: 0.12, nrm: 0.10, grad: [1.5, 3.6, 0.55] },
    // D: dark block in the gap, in front
    { id: 'D', src: 'stoneA', x: -17.0, z: 84.5, top: 2.95, size: [1.9, 2.2, 1.5], rot: [0, 60, 4], tint: '#7a6656', desat: 0.58, detail: 0.22, nrm: 0.2, grad: [1.3, 2.7, 0.50] },
    // E: low pale slab in the gap, behind D
    { id: 'E', src: 'stoneB', x: -17.6, z: 80.5, top: 3.1, size: [3.0, 1.8, 2.4], rot: [0, 15, -3], tint: '#a08772', desat: 0.6, detail: 0.22, nrm: 0.18, grad: [1.5, 3.0, 0.55] },
    // F: dark angular block right of C
    { id: 'F', src: 'stoneA', x: -13.7, z: 82.5, top: 2.7, size: [2.4, 1.7, 1.8], rot: [3, -25, -6], tint: '#7d6859', desat: 0.58, detail: 0.22, nrm: 0.2, grad: [1.2, 2.6, 0.50] },
    // G: low block right-front of C
    { id: 'G', src: 'stoneB', x: -13.4, z: 88, top: 2.35, size: [1.4, 1.5, 1.2], rot: [6, 110, 0], tint: '#7d6859', desat: 0.58, detail: 0.22, nrm: 0.2 },
    // H1: slab below A, right part
    { id: 'H1', src: 'stoneB', x: -18.8, z: 84, top: 2.6, size: [3.2, 1.6, 2.0], rot: [-3, 5, 4], tint: '#927c6a', desat: 0.58, detail: 0.22, nrm: 0.18 },
    // H2: low rock at the bottom edge
    { id: 'H2', src: 'stoneA', x: -17.5, z: 89, top: 2.45, size: [1.7, 1.3, 1.3], rot: [4, -40, -5], tint: '#857160', desat: 0.58, detail: 0.22, nrm: 0.2 },
    // I: squared pale block in the bottom-left corner
    { id: 'I', src: 'block03', x: -20.2, z: 86.5, top: 2.7, size: [2.6, 2.2, 1.9], rot: [0, 25, 3], tint: '#a6907b', desat: 0.6, detail: 0.22, nrm: 0.18, grad: [1.3, 2.6, 0.55] },
  ],
  dome: [
    // D1: dome, left and centre (under the lighthouse)
    { id: 'D1', src: 'cliff01', x: -3, z: 12, az: -8, roll: 0, size: [28, 26], relief: 2.4, lift: 0.12, tint: '#a69d95', desat: 0.84, detail: 0.3, nrm: 0.35 },
    // D2: dome, right
    { id: 'D2', src: 'cliff01', x: 21, z: 12, az: 6, roll: 180, size: [30, 26], relief: 2.4, lift: 0.12, tint: '#a49b93', desat: 0.84, detail: 0.3, nrm: 0.35 },
    // D3: dome, far right (seen when orbiting)
    { id: 'D3', src: 'cliff01', x: 47, z: 11, az: 14, roll: 0, size: [30, 24], relief: 2.2, lift: 0.12, tint: '#a29991', desat: 0.84, detail: 0.3, nrm: 0.35 },
    // F1: foot of the dome, centre
    { id: 'F1', src: 'cliff01', x: 4, z: 28, az: 5, roll: 180, size: [30, 15], relief: 1.6, lift: 0.12, tint: '#9f9287', desat: 0.74, detail: 0.3, nrm: 0.35, grad: [1.0, 6.0, 0.85] },
    // F2: foot of the dome, right
    { id: 'F2', src: 'cliff01', x: 31, z: 28, az: -6, roll: 0, size: [32, 15], relief: 1.6, lift: 0.12, tint: '#9d9085', desat: 0.74, detail: 0.3, nrm: 0.35, grad: [1.0, 6.0, 0.85] },
  ],
  slopes: [
    { id: 'S1', src: 'cliff01', x: -45, z: 14, az: -14, roll: 0, size: [28, 18], relief: 1.6, lift: 0.12, tint: '#9a846c', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [3.0, 8.5, 0.80] },
    { id: 'S2', src: 'cliff01', x: -25, z: 15, az: 10, roll: 180, size: [26, 17], relief: 1.7, lift: 0.12, tint: '#907a64', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [3.0, 8.5, 0.80] },
    { id: 'S3', src: 'cliff01', x: -52, z: 29, az: 8, roll: 180, size: [26, 18], relief: 1.6, lift: 0.12, tint: '#a08a70', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [2.0, 7.0, 0.75] },
    { id: 'S4', src: 'cliff01', x: -34, z: 28, az: -22, roll: 0, size: [28, 17], relief: 1.9, lift: 0.12, tint: '#9a846c', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [2.0, 7.0, 0.75] },
    { id: 'S5', src: 'cliff01', x: -15, z: 29, az: -16, roll: 180, size: [24, 16], relief: 1.8, lift: 0.12, tint: '#a08c7e', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [2.0, 7.0, 0.75] },
    { id: 'S6', src: 'cliff01', x: -43, z: 41, az: -10, roll: 0, size: [26, 16], relief: 1.6, lift: 0.12, tint: '#907a64', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [1.2, 5.0, 0.70] },
    { id: 'S7', src: 'cliff01', x: -26, z: 41, az: -24, roll: 180, size: [26, 15], relief: 1.8, lift: 0.12, tint: '#a08a70', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [1.2, 5.0, 0.70] },
    { id: 'S8a', src: 'cliff01', x: -15, z: 37, az: -22, roll: 0, size: [13, 9.5], relief: 1.5, lift: 0.12, tint: '#998274', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [1.2, 5.0, 0.62] },
    { id: 'S8b', src: 'cliff01', x: -4, z: 36.5, az: -14, roll: 180, size: [13, 9.5], relief: 1.5, lift: 0.12, tint: '#978072', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [1.2, 5.0, 0.62] },
    { id: 'S8c', src: 'cliff01', x: -13, z: 45, az: -26, roll: 180, size: [13, 9], relief: 1.4, lift: 0.12, tint: '#947c6d', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [1.0, 4.5, 0.55] },
    { id: 'S8d', src: 'cliff01', x: -2, z: 44.5, az: -18, roll: 0, size: [13, 9], relief: 1.5, lift: 0.12, tint: '#91796b', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [1.0, 4.5, 0.55] },
    { id: 'S9', src: 'cliff01', x: 12, z: 39, az: -12, roll: 180, size: [22, 14], relief: 1.6, lift: 0.12, tint: '#927a6c', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [1.0, 4.5, 0.55] },
    { id: 'S10', src: 'cliff01', x: -37, z: 53, az: 8, roll: 180, size: [26, 15], relief: 1.4, lift: 0.12, tint: '#9a846c', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60] },
    { id: 'S11', src: 'cliff01', x: -19, z: 51, az: -20, roll: 0, size: [22, 13], relief: 1.6, lift: 0.12, tint: '#978374', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60] },
    { id: 'S12a', src: 'cliff01', x: -9.5, z: 52.5, az: -20, roll: 0, size: [12, 8.5], relief: 1.3, lift: 0.12, tint: '#8c7568', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [0.6, 3.6, 0.50] },
    { id: 'S12b', src: 'cliff01', x: 0.5, z: 52, az: -28, roll: 180, size: [12, 8.5], relief: 1.3, lift: 0.12, tint: '#8a7366', desat: 0.7, cell: 0.16, terrace: 0.5, grad: [0.6, 3.6, 0.50] },
    { id: 'S13', src: 'cliff01', x: 13, z: 50, az: -22, roll: 0, size: [22, 12], relief: 1.5, lift: 0.12, tint: '#897164', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [0.6, 3.6, 0.50] },
    { id: 'S14', src: 'cliff01', x: 31, z: 43, az: 8, roll: 0, size: [28, 20], relief: 1.4, lift: 0.12, tint: '#978274', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60] },
    { id: 'S15', src: 'cliff01', x: 50, z: 44, az: -10, roll: 180, size: [28, 20], relief: 1.3, lift: 0.12, tint: '#958072', desat: 0.7, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60] },
    { id: 'N1', src: 'cliff01', x: -36.5, z: 85.5, az: 6, roll: 0, size: [23, 13], relief: 0.7, lift: 0.12, tint: '#8a7662', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60] },
    { id: 'N2', src: 'cliff01', x: -25.5, z: 96, az: 0, roll: 180, size: [21, 10], relief: 0.45, lift: 0.12, tint: '#8a7662', desat: 0.62, cell: 0.25, terrace: 0.5, grad: [0.6, 3.5, 0.60], cap: true },
  ],
  shore: [
    { id: 'SH1', src: 'rock07', x: -11.5, z: 59.5, top: 1.38, size: [4.2, 1.85, 2.4], rot: [11, 22, -13], tint: '#524034', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH2', src: 'rock07', x: -7.5, z: 60.6, top: 0.98, size: [5.0, 2.05, 2.2], rot: [-14, -18, 12], tint: '#3a302a', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH3', src: 'stoneB', x: -6.0, z: 57.2, top: 1.45, size: [4.6, 1.95, 2.6], rot: [15, 38, -14], tint: '#5a4638', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH4', src: 'rock07', x: -2.5, z: 59.8, top: 1.22, size: [4.8, 2.0, 2.4], rot: [13, 156, 15], tint: '#4c3b31', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH5', src: 'rock07', x: 1.5, z: 61.0, top: 0.92, size: [5.4, 2.18, 2.2], rot: [-12, 16, -15], tint: '#3a302a', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH6', src: 'stoneA', x: 2.5, z: 57.0, top: 1.45, size: [4.0, 1.8, 2.4], rot: [-16, -42, 11], tint: '#564336', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH7', src: 'rock07', x: 6.5, z: 59.5, top: 1.28, size: [5.0, 2.05, 2.6], rot: [14, -28, -12], tint: '#4e3d32', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH8', src: 'rock07', x: 11.5, z: 60.8, top: 1.05, size: [5.4, 2.2, 2.4], rot: [-15, 198, 13], tint: '#4a3a30', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH9', src: 'stoneB', x: 12.5, z: 56.8, top: 1.45, size: [4.4, 1.9, 2.6], rot: [12, 52, -16], tint: '#584537', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH10', src: 'rock07', x: 17.0, z: 59.6, top: 1.25, size: [5.2, 2.1, 2.6], rot: [-13, 24, 14], tint: '#503e33', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH11', src: 'rock07', x: 22.5, z: 60.6, top: 1.06, size: [5.4, 2.2, 2.4], rot: [16, -34, -11], tint: '#4c3b31', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH12', src: 'stoneA', x: 24.0, z: 56.6, top: 1.45, size: [4.2, 1.85, 2.4], rot: [-14, 82, -15], tint: '#544236', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH13', src: 'rock07', x: 29.0, z: 59.4, top: 1.20, size: [5.4, 2.18, 2.6], rot: [11, 165, 16], tint: '#513f34', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH14', src: 'rock07', x: 35.5, z: 60.2, top: 1.05, size: [5.4, 2.2, 2.6], rot: [-17, 20, -13], tint: '#4b3b31', desat: 0.5, detail: 0.5, nrm: 0.7 },
    { id: 'SH15', src: 'rock07', x: 42.0, z: 59.5, top: 1.08, size: [5.4, 2.2, 2.6], rot: [14, -22, 12], tint: '#4f3e33', desat: 0.5, detail: 0.5, nrm: 0.7 },
    // SHW: the rock in the water
    { id: 'SHW', src: 'rock07', x: -8.5, z: 71.0, top: 0.35, size: [3.4, 1.45, 1.9], rot: [9, 14, -11], tint: '#3a302a', desat: 0.5, detail: 0.5, nrm: 0.7 },
    // Far-bank chunky boulders tucked between and just behind the shoreline slabs
    { id: 'SHB1', src: 'stoneA', x: -9.6, z: 58.6, top: 1.32, size: [2.1, 1.35, 1.7], rot: [14, 42, -12], tint: '#564336', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB2', src: 'stoneA', x: -11.8, z: 58.4, top: 1.38, size: [2.2, 1.35, 1.8], rot: [-12, 135, 15], tint: '#5c4738', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB3', src: 'stoneB', x: -7.2, z: 59.3, top: 1.24, size: [1.9, 1.3, 1.5], rot: [16, -65, 11], tint: '#4e3d32', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB4', src: 'stoneA', x: -4.8, z: 58.9, top: 1.30, size: [2.3, 1.38, 1.7], rot: [-15, 210, -14], tint: '#594538', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB5', src: 'stoneA', x: -2.2, z: 58.5, top: 1.36, size: [2.0, 1.32, 1.6], rot: [11, -118, 17], tint: '#60493a', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB6', src: 'stoneB', x: -0.4, z: 59.1, top: 1.22, size: [1.8, 1.28, 1.5], rot: [-18, 76, -10], tint: '#524034', desat: 0.5, detail: 0.5, nrm: 0.65 },
    { id: 'SHB7', src: 'stoneA', x: 1.2, z: 59.6, top: 1.18, size: [2.1, 1.32, 1.6], rot: [13, 152, -16], tint: '#554236', desat: 0.5, detail: 0.5, nrm: 0.65 },
  ],
  ridge: [
    { id: 'R1', src: 'stoneB', x: -20.0, z: 2.0, top: 9.75, size: [2.3, 1.7, 2.0], rot: [0, 30, 4], tint: '#a39384', desat: 0.5, detail: 0.4, nrm: 0.4 },
    { id: 'R2', src: 'stoneA', x: -18.0, z: 1.0, top: 9.8, size: [2.0, 1.6, 1.9], rot: [3, -50, -3], tint: '#a69687', desat: 0.5, detail: 0.4, nrm: 0.4 },
    { id: 'R3', src: 'stoneB', x: -16.3, z: 3.0, top: 10.1, size: [2.1, 1.7, 1.9], rot: [-2, 120, 2], tint: '#a08f80', desat: 0.5, detail: 0.4, nrm: 0.4 },
  ],
};

function smoothstep(edge0, edge1, x) {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function createHeightCache() {
  const iMin = Math.floor((-66 + 120) / STEP) - 2;
  const iMax = Math.ceil((72 + 120) / STEP) + 2;
  const jMin = Math.floor((-14 + 80) / STEP) - 2;
  const jMax = Math.ceil((64 + 80) / STEP) + 2;
  const nx = iMax - iMin + 1;
  const nz = jMax - jMin + 1;
  const data = new Float32Array(nx * nz);

  for (let j = 0; j < nz; j++) {
    const z = -80 + (jMin + j) * STEP;
    const row = j * nx;
    for (let i = 0; i < nx; i++) {
      const x = -120 + (iMin + i) * STEP;
      data[row + i] = heightAt(x, z);
    }
  }

  return function sampleH(x, z) {
    const fi = (x + 120) / STEP - iMin;
    const fj = (z + 80) / STEP - jMin;
    const i0 = Math.floor(fi);
    const j0 = Math.floor(fj);
    if (i0 < 0 || i0 >= nx - 1 || j0 < 0 || j0 >= nz - 1) {
      return heightAt(x, z);
    }
    const tx = fi - i0;
    const tz = fj - j0;
    const row0 = j0 * nx + i0;
    const row1 = row0 + nx;
    const h0 = data[row0] * (1 - tx) + data[row0 + 1] * tx;
    const h1 = data[row1] * (1 - tx) + data[row1 + 1] * tx;
    return h0 * (1 - tz) + h1 * tz;
  };
}

function removeOldForegroundBoulders(scene) {
  const toRemove = [];
  scene.traverse((obj) => {
    if (obj.isMesh && obj.name === 'boulder') {
      toRemove.push(obj);
    }
  });
  for (const mesh of toRemove) {
    if (mesh.parent) {
      mesh.parent.remove(mesh);
    }
  }
}

function sampleRelief(source, u, v) {
  const { data, w, h } = source.reliefMap;
  const fx = THREE.MathUtils.clamp(u * w - 0.5, 0, w - 1);
  const fy = THREE.MathUtils.clamp(v * h - 0.5, 0, h - 1);
  const x0 = Math.min(Math.floor(fx), w - 2);
  const y0 = Math.min(Math.floor(fy), h - 2);
  const tx = fx - x0;
  const ty = fy - y0;
  const row0 = y0 * w + x0;
  const row1 = row0 + w;
  const d0 = data[row0] * (1 - tx) + data[row0 + 1] * tx;
  const d1 = data[row1] * (1 - tx) + data[row1 + 1] * tx;
  return d0 * (1 - ty) + d1 * ty;
}

function sampleEdge(source, u, v) {
  const { dist, W, G } = source.edgeGrid;
  const pu = THREE.MathUtils.clamp(u * G + 0.5, 0, W - 1);
  const pv = THREE.MathUtils.clamp(v * G + 0.5, 0, W - 1);
  const c0 = Math.min(Math.floor(pu), W - 2);
  const r0 = Math.min(Math.floor(pv), W - 2);
  const tx = pu - c0;
  const ty = pv - r0;
  const row0 = r0 * W + c0;
  const row1 = row0 + W;
  const d0 = dist[row0] * (1 - tx) + dist[row0 + 1] * tx;
  const d1 = dist[row1] * (1 - tx) + dist[row1 + 1] * tx;
  return d0 * (1 - ty) + d1 * ty;
}

function prepareSourceMesh(key, mesh, face = false) {
  const geometry = mesh.geometry.clone();
  geometry.applyMatrix4(mesh.matrixWorld);
  geometry.computeBoundingBox();

  const size = new THREE.Vector3();
  geometry.boundingBox.getSize(size);

  if (size.z > size.x) {
    geometry.rotateY(Math.PI / 2);
    geometry.computeBoundingBox();
    geometry.boundingBox.getSize(size);
  }

  if (face) {
    const normalAttr = geometry.attributes.normal;
    if (normalAttr && normalAttr.count > 0) {
      let sumZ = 0;
      for (let i = 0; i < normalAttr.count; i++) {
        sumZ += normalAttr.getZ(i);
      }
      if (sumZ < 0) {
        geometry.rotateY(Math.PI);
        geometry.computeBoundingBox();
        geometry.boundingBox.getSize(size);
      }
    }
    const center = new THREE.Vector3();
    geometry.boundingBox.getCenter(center);
    geometry.translate(-center.x, -center.y, -center.z);
  } else {
    const center = new THREE.Vector3();
    geometry.boundingBox.getCenter(center);
    geometry.translate(-center.x, -geometry.boundingBox.min.y, -center.z);
  }

  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;

  const source = {
    key,
    geometry,
    material,
    nativeSize: [size.x, size.y, size.z],
    face,
  };

  if (face) {
    const posAttr = geometry.attributes.position;
    const count = posAttr.count;
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (let i = 0; i < count; i++) {
      mx += posAttr.getX(i);
      my += posAttr.getY(i);
      mz += posAttr.getZ(i);
    }
    mx /= count;
    my /= count;
    mz /= count;

    let sumDxDz = 0;
    let sumDxDx = 0;
    let sumDyDz = 0;
    let sumDyDy = 0;
    for (let i = 0; i < count; i++) {
      const dx = posAttr.getX(i) - mx;
      const dy = posAttr.getY(i) - my;
      const dz = posAttr.getZ(i) - mz;
      sumDxDz += dx * dz;
      sumDxDx += dx * dx;
      sumDyDz += dy * dz;
      sumDyDy += dy * dy;
    }
    const a = sumDxDx > 1e-12 ? sumDxDz / sumDxDx : 0;
    const b = sumDyDy > 1e-12 ? sumDyDz / sumDyDy : 0;

    const rVals = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const dx = posAttr.getX(i) - mx;
      const dy = posAttr.getY(i) - my;
      const dz = posAttr.getZ(i) - mz;
      rVals[i] = dz - a * dx - b * dy;
    }

    const sorted = new Float32Array(rVals);
    sorted.sort();
    const pLo = sorted[Math.floor((count - 1) * 0.02)];
    const pHi = sorted[Math.floor((count - 1) * 0.99)];
    const reliefRange = pHi - pLo;
    const invRange = reliefRange > 1e-6 ? 1 / reliefRange : 1;

    const relief = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      relief[i] = THREE.MathUtils.clamp((rVals[i] - pLo) * invRange, 0, 1);
    }

    source.relief = relief;
    source.reliefRange = reliefRange;

    const G = 64;
    const W = G + 2;
    const occ = new Uint8Array(W * W);
    const sx = size.x;
    const sy = size.y;
    const markCell = (x, y) => {
      const cu = THREE.MathUtils.clamp(Math.floor((x / sx + 0.5) * G), 0, G - 1) + 1;
      const cv = THREE.MathUtils.clamp(Math.floor((y / sy + 0.5) * G), 0, G - 1) + 1;
      occ[cv * W + cu] = 1;
    };

    const idxAttr = geometry.index;
    const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(count / 3);
    for (let t = 0; t < triCount; t++) {
      const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
      const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;
      const x0 = posAttr.getX(i0);
      const y0 = posAttr.getY(i0);
      const x1 = posAttr.getX(i1);
      const y1 = posAttr.getY(i1);
      const x2 = posAttr.getX(i2);
      const y2 = posAttr.getY(i2);
      markCell(x0, y0);
      markCell(x1, y1);
      markCell(x2, y2);
      markCell((x0 + x1 + x2) / 3, (y0 + y1 + y2) / 3);
    }

    const dist = new Float32Array(W * W);
    for (let k = 0; k < W * W; k++) {
      dist[k] = occ[k] ? 1e6 : 0;
    }

    for (let row = 0; row < W; row++) {
      for (let col = 0; col < W; col++) {
        const k = row * W + col;
        let d = dist[k];
        if (col > 0) d = Math.min(d, dist[k - 1] + 1);
        if (row > 0) {
          d = Math.min(d, dist[k - W] + 1);
          if (col > 0) d = Math.min(d, dist[k - W - 1] + 1.414);
          if (col < W - 1) d = Math.min(d, dist[k - W + 1] + 1.414);
        }
        dist[k] = d;
      }
    }

    for (let row = W - 1; row >= 0; row--) {
      for (let col = W - 1; col >= 0; col--) {
        const k = row * W + col;
        let d = dist[k];
        if (col < W - 1) d = Math.min(d, dist[k + 1] + 1);
        if (row < W - 1) {
          d = Math.min(d, dist[k + W] + 1);
          if (col < W - 1) d = Math.min(d, dist[k + W + 1] + 1.414);
          if (col > 0) d = Math.min(d, dist[k + W - 1] + 1.414);
        }
        dist[k] = d;
      }
    }

    const RW = 384;
    const RH = 232;
    const rmap = new Float32Array(RW * RH).fill(-1);

    for (let t = 0; t < triCount; t++) {
      const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
      const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;

      const gx0 = (posAttr.getX(i0) / sx + 0.5) * RW;
      const gy0 = (posAttr.getY(i0) / sy + 0.5) * RH;
      const gx1 = (posAttr.getX(i1) / sx + 0.5) * RW;
      const gy1 = (posAttr.getY(i1) / sy + 0.5) * RH;
      const gx2 = (posAttr.getX(i2) / sx + 0.5) * RW;
      const gy2 = (posAttr.getY(i2) / sy + 0.5) * RH;

      const r0 = relief[i0];
      const r1 = relief[i1];
      const r2 = relief[i2];

      const vx0 = THREE.MathUtils.clamp(Math.floor(gx0), 0, RW - 1);
      const vy0 = THREE.MathUtils.clamp(Math.floor(gy0), 0, RH - 1);
      const kv0 = vy0 * RW + vx0;
      if (r0 > rmap[kv0]) rmap[kv0] = r0;

      const vx1 = THREE.MathUtils.clamp(Math.floor(gx1), 0, RW - 1);
      const vy1 = THREE.MathUtils.clamp(Math.floor(gy1), 0, RH - 1);
      const kv1 = vy1 * RW + vx1;
      if (r1 > rmap[kv1]) rmap[kv1] = r1;

      const vx2 = THREE.MathUtils.clamp(Math.floor(gx2), 0, RW - 1);
      const vy2 = THREE.MathUtils.clamp(Math.floor(gy2), 0, RH - 1);
      const kv2 = vy2 * RW + vx2;
      if (r2 > rmap[kv2]) rmap[kv2] = r2;

      const denom = (gy1 - gy2) * (gx0 - gx2) + (gx2 - gx1) * (gy0 - gy2);
      if (Math.abs(denom) < 1e-9) continue;
      const invDenom = 1 / denom;

      const minX = THREE.MathUtils.clamp(Math.floor(Math.min(gx0, gx1, gx2)), 0, RW - 1);
      const maxX = THREE.MathUtils.clamp(Math.floor(Math.max(gx0, gx1, gx2)), 0, RW - 1);
      const minY = THREE.MathUtils.clamp(Math.floor(Math.min(gy0, gy1, gy2)), 0, RH - 1);
      const maxY = THREE.MathUtils.clamp(Math.floor(Math.max(gy0, gy1, gy2)), 0, RH - 1);

      for (let py = minY; py <= maxY; py++) {
        const cy = py + 0.5;
        const row = py * RW;
        for (let px = minX; px <= maxX; px++) {
          const cx = px + 0.5;
          const w0 = ((gy1 - gy2) * (cx - gx2) + (gx2 - gx1) * (cy - gy2)) * invDenom;
          if (w0 < -0.02) continue;
          const w1 = ((gy2 - gy0) * (cx - gx2) + (gx0 - gx2) * (cy - gy2)) * invDenom;
          if (w1 < -0.02) continue;
          const w2 = 1 - w0 - w1;
          if (w2 < -0.02) continue;
          const val = THREE.MathUtils.clamp(w0 * r0 + w1 * r1 + w2 * r2, 0, 1);
          const k = row + px;
          if (val > rmap[k]) rmap[k] = val;
        }
      }
    }

    const prev = new Float32Array(RW * RH);
    for (let pass = 0; pass < 80; pass++) {
      let emptyCount = 0;
      prev.set(rmap);
      for (let py = 0; py < RH; py++) {
        const row = py * RW;
        for (let px = 0; px < RW; px++) {
          const k = row + px;
          if (prev[k] >= 0) continue;
          let best = -1;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = py + dy;
            if (ny < 0 || ny >= RH) continue;
            const nrow = ny * RW;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = px + dx;
              if (nx < 0 || nx >= RW) continue;
              const v = prev[nrow + nx];
              if (v > best) best = v;
            }
          }
          if (best >= 0) {
            rmap[k] = best;
          } else {
            emptyCount++;
          }
        }
      }
      if (emptyCount === 0) break;
    }

    for (let k = 0; k < RW * RH; k++) {
      if (rmap[k] < 0) rmap[k] = 0;
    }

    const smoothed = new Float32Array(RW * RH);
    for (let py = 0; py < RH; py++) {
      const y0 = Math.max(0, py - 1) * RW;
      const y1 = py * RW;
      const y2 = Math.min(RH - 1, py + 1) * RW;
      for (let px = 0; px < RW; px++) {
        const x0 = Math.max(0, px - 1);
        const x1 = px;
        const x2 = Math.min(RW - 1, px + 1);
        smoothed[y1 + x1] =
          (rmap[y0 + x0] +
            2 * rmap[y0 + x1] +
            rmap[y0 + x2] +
            2 * rmap[y1 + x0] +
            4 * rmap[y1 + x1] +
            2 * rmap[y1 + x2] +
            rmap[y2 + x0] +
            2 * rmap[y2 + x1] +
            rmap[y2 + x2]) /
          16;
      }
    }
    rmap.set(smoothed);

    const halfData = new Uint16Array(RW * RH);
    for (let k = 0; k < RW * RH; k++) {
      halfData[k] = THREE.DataUtils.toHalfFloat(rmap[k]);
    }
    const reliefTexture = new THREE.DataTexture(
      halfData,
      RW,
      RH,
      THREE.RedFormat,
      THREE.HalfFloatType
    );
    reliefTexture.magFilter = THREE.LinearFilter;
    reliefTexture.minFilter = THREE.LinearFilter;
    reliefTexture.generateMipmaps = false;
    reliefTexture.wrapS = THREE.ClampToEdgeWrapping;
    reliefTexture.wrapT = THREE.ClampToEdgeWrapping;
    reliefTexture.needsUpdate = true;

    source.reliefMap = { data: rmap, w: RW, h: RH };
    source.edgeGrid = { dist, W, G };
    source.reliefTexture = reliefTexture;

    geometry.dispose();
    source.geometry = null;
  }

  return source;
}

async function loadSources() {
  const loader = new GLTFLoader();
  const gltfs = await Promise.all(
    MODEL_FILES.map((entry) => loader.loadAsync(entry.path))
  );

  const sources = {};
  for (let i = 0; i < MODEL_FILES.length; i++) {
    const { keys, face = false } = MODEL_FILES[i];
    const gltf = gltfs[i];
    gltf.scene.updateMatrixWorld(true);

    const meshes = [];
    gltf.scene.traverse((obj) => {
      if (obj.isMesh) {
        meshes.push(obj);
      }
    });

    for (let j = 0; j < keys.length; j++) {
      const key = keys[j];
      const mesh = meshes[j];
      if (!mesh) continue;
      sources[key] = prepareSourceMesh(key, mesh, face);
    }
  }
  return sources;
}

async function loadReliefTextures(renderer) {
  const loader = new THREE.TextureLoader();
  const [dryD, dryN, crkD, crkN] = await Promise.all([
    loader.loadAsync('assets/rock_boulder_dry_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_dry_nor_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_nor_1k.jpg'),
  ]);
  const aniso = renderer ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 1;
  for (const tex of [dryD, dryN, crkD, crkN]) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = aniso;
  }
  dryD.colorSpace = THREE.SRGBColorSpace;
  crkD.colorSpace = THREE.SRGBColorSpace;
  return { dryD, dryN, crkD, crkN };
}

function getRecolouredMaterial(source, item, zoneName, zoneCfg, cache, reliefTex) {
  const { tint, desat } = item;
  const detail = item.detail ?? 0.6;
  const nrm = item.nrm ?? 0.6;
  const base = item.grad ?? zoneCfg.base;
  const gain = zoneCfg.gain ?? 1.0;
  const reliefKey = source.face ? item.relief : '';

  const cacheKey = `${zoneName}|${source.key}|${tint}|${desat}|${detail}|${nrm}|${gain}|${reliefKey}|${base.join(',')}`;
  const cached = cache.get(cacheKey);
  if (cached) return cached;

  let mat;
  if (source.face) {
    mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.92,
      metalness: 0,
    });
    mat.bumpMap = source.reliefTexture;
    mat.bumpScale = 0.6 * item.relief;
    mat.defines = { USE_RELIEF: '' };
  } else {
    mat = source.material.clone();
    mat.metalness = 0;
    mat.metalnessMap = null;
    if (mat.normalScale) {
      mat.normalScale.multiplyScalar(nrm);
    }
    mat.aoMapIntensity = 0.8;
    if (zoneName === 'shore') {
      mat.roughness = 1.0;
      mat.metalness = 0;
      mat.roughnessMap = null;
      mat.metalnessMap = null;
      mat.envMapIntensity = 0.3;
      if (mat.normalScale) {
        mat.normalScale.set(
          Math.sign(mat.normalScale.x || 1) * Math.min(Math.abs(mat.normalScale.x), 0.8),
          Math.sign(mat.normalScale.y || 1) * Math.min(Math.abs(mat.normalScale.y), 0.8)
        );
      }
    }
  }

  const tintColor = new THREE.Color(tint).multiplyScalar(gain);
  const baseVec = new THREE.Vector3(base[0], base[1], base[2]);
  const lowColorVec = source.face
    ? zoneName === 'dome'
      ? new THREE.Vector3(1.0, 0.916, 0.86)
      : new THREE.Vector3(1.0, 0.88, 0.80)
    : new THREE.Vector3(1.0, 0.80, 0.66);

  mat.customProgramCacheKey = () => 'scanrock-v10';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTint = { value: tintColor };
    shader.uniforms.uDesat = { value: desat };
    shader.uniforms.uBase = { value: baseVec };
    shader.uniforms.uLowC = { value: lowColorVec };
    shader.uniforms.uDetail = { value: detail };
    if (source.face && reliefTex) {
      shader.uniforms.uDryD = { value: reliefTex.dryD };
      shader.uniforms.uDryN = { value: reliefTex.dryN };
      shader.uniforms.uCrkD = { value: reliefTex.crkD };
      shader.uniforms.uCrkN = { value: reliefTex.crkN };
    }

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying float vScanY;
#ifdef USE_RELIEF
varying vec3 vRelPos;
varying vec3 vRelNrm;
#endif`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vScanY = (modelMatrix * vec4(transformed, 1.0)).y;
#ifdef USE_RELIEF
vRelPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vRelNrm = normalize(mat3(modelMatrix) * objectNormal);
#endif`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying float vScanY;
#ifdef USE_RELIEF
varying vec3 vRelPos;
varying vec3 vRelNrm;
uniform sampler2D uDryD;
uniform sampler2D uDryN;
uniform sampler2D uCrkD;
uniform sampler2D uCrkN;
float relHash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float relNoise(vec2 p) {   // value noise, -1..1
  vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(relHash(i), relHash(i + vec2(1.0, 0.0)), u.x), mix(relHash(i + vec2(0.0, 1.0)), relHash(i + vec2(1.0, 1.0)), u.x), u.y) * 2.0 - 1.0;
}
vec3 relTri(sampler2D t, vec3 p, vec3 w, float s) {
  return texture2D(t, p.zy * s).rgb * w.x + texture2D(t, p.xz * s).rgb * w.y + texture2D(t, p.xy * s).rgb * w.z;
}
vec3 relTriN(sampler2D t, vec3 p, vec3 n, vec3 w, float s, float k) {   // whiteout blend, returns a WORLD normal
  vec3 tx = texture2D(t, p.zy * s).xyz * 2.0 - 1.0;
  vec3 ty = texture2D(t, p.xz * s).xyz * 2.0 - 1.0;
  vec3 tz = texture2D(t, p.xy * s).xyz * 2.0 - 1.0;
  tx.xy *= k; ty.xy *= k; tz.xy *= k;
  tx = vec3(tx.xy + n.zy, abs(tx.z) * n.x);
  ty = vec3(ty.xy + n.xz, abs(ty.z) * n.y);
  tz = vec3(tz.xy + n.xy, abs(tz.z) * n.z);
  return normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
}
#endif
uniform vec3 uTint;
uniform float uDesat;
uniform vec3 uBase;
uniform vec3 uLowC;
uniform float uDetail;`
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
vec3 scanR = vec3(1.0);
#ifdef USE_MAP
  vec3 scanLo = max(texture2D(map, vMapUv, 5.0).rgb, vec3(0.02));   // blurred copy of the scan colour
  scanR = clamp(diffuseColor.rgb / scanLo, 0.5, 1.6);               // local detail only
  scanR = mix(scanR, vec3(dot(scanR, vec3(0.3333))), uDesat);
#endif
#ifdef USE_RELIEF
  float relV = texture2D(bumpMap, vBumpMapUv).r;
  vec3 relP = vRelPos;
  relP.xz += 0.9 * vec2(relNoise(vRelPos.xz * 0.11 + 3.3), relNoise(vRelPos.xz * 0.11 + 27.1));   // bend the tiling so no straight grid shows
  vec3 relN = normalize(vRelNrm);
  vec3 relW = pow(abs(relN), vec3(4.0)); relW /= (relW.x + relW.y + relW.z);
  vec3 relP2 = vec3(0.80 * relP.x - 0.60 * relP.z, relP.y, 0.60 * relP.x + 0.80 * relP.z) + vec3(13.7, 5.3, -8.1);
  vec3 relN2 = vec3(0.80 * relN.x - 0.60 * relN.z, relN.y, 0.60 * relN.x + 0.80 * relN.z);
  vec3 relW2 = pow(abs(relN2), vec3(4.0)); relW2 /= (relW2.x + relW2.y + relW2.z);
  vec3 relP3 = relP + vec3(-31.0, 2.1, 17.0);
  vec3 relDryAvg = max(texture2D(uDryD, vec2(0.5), 12.0).rgb, vec3(0.02));
  float relCrkAvg = max(dot(texture2D(uCrkD, vec2(0.5), 12.0).rgb, vec3(0.3333)), 0.02);
  vec3 relD = relTri(uDryD, relP, relW, 1.0 / 4.5) / relDryAvg;                               // grain and lichen mottling, 4.5 m tile
  relD *= mix(vec3(1.0), relTri(uDryD, relP2, relW2, 1.0 / 13.0) / relDryAvg, 0.35);          // same texture, rotated, 13 m tile
  relD = mix(relD, vec3(dot(relD, vec3(0.3333))), uDesat);
  relD = mix(vec3(1.0), relD, 0.55);   // softer mottling
  float relC = dot(relTri(uCrkD, relP3, relW, 1.0 / 8.0), vec3(0.3333)) / relCrkAvg;         // real crack lines, 8 m tile
  relD *= mix(1.0, clamp(relC, 0.45, 1.10), 0.5);
  relD *= 1.0 + 0.10 * relNoise(vRelPos.xz * 0.07 + 5.0);                                     // broad patches
  diffuseColor.rgb = uTint * clamp(relD, 0.35, 1.5) * mix(vec3(1.0), scanR, uDetail);
#else
  diffuseColor.rgb = uTint * mix(vec3(1.0), scanR, uDetail);
#endif
float scanG = smoothstep(uBase.x, uBase.y, vScanY);
diffuseColor.rgb *= mix(uBase.z * uLowC, vec3(1.0), scanG);
#ifdef USE_RELIEF
  diffuseColor.rgb *= mix(0.66, 1.0, smoothstep(0.10, 0.70, relV));                                  // darker hollows between lobes
  diffuseColor.rgb *= mix(vec3(0.36, 0.27, 0.22), vec3(1.0), smoothstep(0.03, 0.20, relV));         // crisp dark-brown joints, per pixel
  vec2 relTx = 2.0 * vec2(1.0 / 384.0, 1.0 / 232.0);
  float relAvg = 0.25 * (texture2D(bumpMap, vBumpMapUv + vec2(relTx.x, 0.0)).r + texture2D(bumpMap, vBumpMapUv - vec2(relTx.x, 0.0)).r
                       + texture2D(bumpMap, vBumpMapUv + vec2(0.0, relTx.y)).r + texture2D(bumpMap, vBumpMapUv - vec2(0.0, relTx.y)).r);
  float relCav = smoothstep(0.007, 0.028, relAvg - relV);                    // concave creases at any height
  diffuseColor.rgb *= mix(vec3(1.0), vec3(0.42, 0.33, 0.28), 0.8 * relCav);  // thin dark-brown joint lines
  diffuseColor.rgb = min(diffuseColor.rgb, vec3(0.60));
#endif`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
#ifdef USE_RELIEF
  vec3 relNA = relTriN(uDryN, relP, relN, relW, 1.0 / 4.5, 0.35);
  vec3 relNB = relTriN(uCrkN, relP3, relN, relW, 1.0 / 8.0, 0.45);
  normal = normalize(normal + mat3(viewMatrix) * ((relNA - relN) + (relNB - relN)));
#endif`
      );
  };
  mat.needsUpdate = true;

  cache.set(cacheKey, mat);
  return mat;
}

function getRoundedSource(source, round, roundCache) {
  const key = `${source.key}:${round}`;
  const cached = roundCache.get(key);
  if (cached) return cached;

  const geom = source.geometry.clone();
  geom.computeBoundingBox();

  const c = new THREE.Vector3();
  const fullSize = new THREE.Vector3();
  geom.boundingBox.getCenter(c);
  geom.boundingBox.getSize(fullSize);
  const hx = Math.max(fullSize.x * 0.5, 1e-6);
  const hy = Math.max(fullSize.y * 0.5, 1e-6);
  const hz = Math.max(fullSize.z * 0.5, 1e-6);

  const pos = geom.attributes.position;
  const norm = geom.attributes.normal;
  const count = pos.count;

  let rSum = 0;
  for (let i = 0; i < count; i++) {
    const ux = (pos.getX(i) - c.x) / hx;
    const uy = (pos.getY(i) - c.y) / hy;
    const uz = (pos.getZ(i) - c.z) / hz;
    rSum += Math.hypot(ux, uy, uz);
  }
  const rMean = count > 0 ? rSum / count : 1;

  const normMix = 0.8 * round;
  for (let i = 0; i < count; i++) {
    const ux = (pos.getX(i) - c.x) / hx;
    const uy = (pos.getY(i) - c.y) / hy;
    const uz = (pos.getZ(i) - c.z) / hz;
    const r = Math.hypot(ux, uy, uz);

    if (r > 1e-4) {
      const rNew = r + (rMean - r) * round;
      const scale = rNew / r;
      pos.setXYZ(
        i,
        c.x + hx * ux * scale,
        c.y + hy * uy * scale,
        c.z + hz * uz * scale
      );
    }

    if (norm) {
      const nex = ux / hx;
      const ney = uy / hy;
      const nez = uz / hz;
      const neLen = Math.hypot(nex, ney, nez);
      if (neLen > 1e-6) {
        const ex = nex / neLen;
        const ey = ney / neLen;
        const ez = nez / neLen;
        const nx = norm.getX(i) * (1 - normMix) + ex * normMix;
        const ny = norm.getY(i) * (1 - normMix) + ey * normMix;
        const nz = norm.getZ(i) * (1 - normMix) + ez * normMix;
        const nLen = Math.hypot(nx, ny, nz);
        if (nLen > 1e-6) {
          norm.setXYZ(i, nx / nLen, ny / nLen, nz / nLen);
        }
      }
    }
  }

  pos.needsUpdate = true;
  if (norm) {
    norm.needsUpdate = true;
  }

  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const newSize = new THREE.Vector3();
  geom.boundingBox.getSize(newSize);

  const entry = {
    geometry: geom,
    nativeSize: [newSize.x, newSize.y, newSize.z],
  };
  roundCache.set(key, entry);
  return entry;
}

function createDrapedMesh(item, zoneName, source, material, sampleH) {
  const cell = item.cell ?? 0.22;
  const [L, H] = item.size;
  const nu = Math.max(8, Math.round(L / cell));
  const nv = Math.max(8, Math.round(H / cell));
  const vertCount = (nu + 1) * (nv + 1);

  const T = item.relief;
  const lift = item.lift ?? 0;
  const az = THREE.MathUtils.degToRad(item.az ?? 0);
  const roll = THREE.MathUtils.degToRad(item.roll ?? 0);
  const cosAz = Math.cos(az);
  const sinAz = Math.sin(az);
  const cosRoll = Math.cos(roll);
  const sinRoll = Math.sin(roll);

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  let idx = 0;
  for (let j = 0; j <= nv; j++) {
    const v = j / nv;
    const b0 = (v - 0.5) * H;
    const vEdge = smoothstep(0.0, 0.10, Math.min(v, 1 - v));
    for (let i = 0; i <= nu; i++) {
      const u = i / nu;
      const a0 = (u - 0.5) * L;
      const a = a0 * cosRoll - b0 * sinRoll;
      const b = a0 * sinRoll + b0 * cosRoll;

      const X = item.x + a * cosAz - b * sinAz;
      const Z = item.z - a * sinAz - b * cosAz;

      const rel = sampleRelief(source, u, v);
      const f =
        smoothstep(0.5, 6.0, sampleEdge(source, u, v)) *
        smoothstep(0.0, 0.08, Math.min(u, 1 - u)) *
        vEdge;

      const h = sampleH(X, Z);
      const wf = smoothstep(0.1, 1.0, h);
      const r = Math.hypot(X, Z);
      const cone = 11.85 - 0.09 * Math.max(r - 4.5, 0) + 8.0 * smoothstep(17, 30, -X);
      let capSky = Infinity;
      if (Z > 0) {
        const k = (106 - Z) / 106;
        const xc = -14 + (X + 14) / k;
        capSky = 4 + (sampleH(xc, 0) - 4 + 0.35) * k;
      }
      const limit = Math.min(cone, capSky);
      const zFade = 0.15 + 0.85 * smoothstep(4, 13, Z);
      const A = Math.max(Math.min(T * zFade, limit - h - lift), 0) * wf;

      let relS = Math.pow(rel, 0.55);
      const terrace = item.terrace ?? 0;
      if (terrace > 0) {            // flat-topped benches with short risers
        const q = relS * 3;
        const qi = Math.min(Math.floor(q), 2);
        const stepped = (qi + smoothstep(0.6, 1.0, q - qi)) / 3;
        relS += (stepped - relS) * terrace;
      }
      let y =
        h +
        lift +
        relS * A * f -
        (1 - f) * 0.6 -
        (1 - smoothstep(4.6, 6.0, r)) * 0.6 -
        (1 - wf) * 0.8;
      y = Math.min(y, cone);
      if (item.cap) {
        y = Math.min(y, 3.6 - 0.117 * (106 - Z));
      }

      positions[idx * 3] = X;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = Z;
      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = v;
      idx++;
    }
  }

  const indices = new Uint32Array(nu * nv * 6);
  const stride = nu + 1;
  let ptr = 0;
  for (let j = 0; j < nv; j++) {
    const row0 = j * stride;
    const row1 = row0 + stride;
    for (let i = 0; i < nu; i++) {
      const i00 = row0 + i;
      const i10 = i00 + 1;
      const i01 = row1 + i;
      const i11 = i01 + 1;
      indices[ptr++] = i00;
      indices[ptr++] = i10;
      indices[ptr++] = i11;
      indices[ptr++] = i00;
      indices[ptr++] = i11;
      indices[ptr++] = i01;
    }
  }

  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  geom.setAttribute('position', posAttr);
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));

  const indexAttr = geom.index;
  const idxArr = indexAttr.array;
  for (let i = 0; i < indexAttr.count; i += 3) {
    const i0 = idxArr[i];
    const i1 = idxArr[i + 1];
    const i2 = idxArr[i + 2];
    const ax = posAttr.getX(i1) - posAttr.getX(i0);
    const az0 = posAttr.getZ(i1) - posAttr.getZ(i0);
    const bx = posAttr.getX(i2) - posAttr.getX(i0);
    const bz0 = posAttr.getZ(i2) - posAttr.getZ(i0);
    if (az0 * bx - ax * bz0 < 0) {
      idxArr[i + 1] = i2;
      idxArr[i + 2] = i1;
    }
  }
  indexAttr.needsUpdate = true;

  geom.computeVertexNormals();
  const normAttr = geom.attributes.normal;
  for (let i = 0; i < normAttr.count; i++) {
    const nx = normAttr.getX(i) * 1.25;
    const ny = normAttr.getY(i);
    const nz = normAttr.getZ(i) * 1.25;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    normAttr.setXYZ(i, nx / nLen, ny / nLen, nz / nLen);
  }
  normAttr.needsUpdate = true;

  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const mesh = new THREE.Mesh(geom, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.name = 'scanrock';
  mesh.userData.zone = zoneName;
  if (item.id) {
    mesh.userData.id = item.id;
  }
  return mesh;
}

function createPlacementMesh(item, zoneName, sources, zoneCfg, materialCache, roundCache, sampleH, reliefTex) {
  const source = sources[item.src];
  if (!source) return null;

  const material = getRecolouredMaterial(
    source,
    item,
    zoneName,
    zoneCfg,
    materialCache,
    reliefTex
  );

  if (item.relief !== undefined) {
    return createDrapedMesh(item, zoneName, source, material, sampleH);
  }

  let geometry = source.geometry;
  let [sx, sy, sz] = source.nativeSize;
  if (item.round > 0) {
    const rounded = getRoundedSource(source, item.round, roundCache);
    geometry = rounded.geometry;
    [sx, sy, sz] = rounded.nativeSize;
  }

  const mesh = new THREE.Mesh(geometry, material);
  const [L, H, W] = item.size;
  mesh.scale.set(L / sx, H / sy, W / sz);

  const [tiltX, yaw, tiltZ] = item.rot;
  mesh.rotation.order = 'YXZ';
  mesh.rotation.set(
    THREE.MathUtils.degToRad(tiltX),
    THREE.MathUtils.degToRad(yaw),
    THREE.MathUtils.degToRad(tiltZ)
  );

  mesh.position.set(item.x, item.top - H, item.z);
  mesh.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(mesh, true);
  mesh.position.y += item.top - box.max.y;

  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.name = 'scanrock';
  mesh.userData.zone = zoneName;
  if (item.id) {
    mesh.userData.id = item.id;
  }

  return mesh;
}

export async function build(ctx) {
  const { scene, renderer } = ctx;

  removeOldForegroundBoulders(scene);

  const [sources, reliefTex] = await Promise.all([
    loadSources(),
    loadReliefTextures(renderer),
  ]);
  const sampleH = createHeightCache();
  const materialCache = new Map();
  const roundCache = new Map();
  const group = new THREE.Group();
  group.name = 'scanrocks';

  for (const [zoneName, items] of Object.entries(PLACEMENTS)) {
    const zoneCfg = ZONE_CONFIG[zoneName] || { base: [0, 1, 1], gain: 1.0 };
    for (const item of items) {
      const mesh = createPlacementMesh(item, zoneName, sources, zoneCfg, materialCache, roundCache, sampleH, reliefTex);
      if (mesh) {
        group.add(mesh);
      }
    }
  }

  scene.add(group);

  if (renderer && renderer.shadowMap) {
    renderer.shadowMap.needsUpdate = true;
  }
}
