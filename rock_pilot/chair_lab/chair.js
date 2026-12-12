// Auditorium tip-up chair, modelled on its own. Units: metres. +z = the way the sitter faces, y up.
// buildChairParts(THREE, o) returns geometry lists per material for ONE seat position without standards,
// plus the shared pieces (standard, tablet) so a row can place them once between seats.

// A soft-edged panel or cushion: outline = rectangle w x h with rounded corners (rTop / rBot), thickness t,
// edges rounded over `bevel`, faces swelling by puffF / puffB (upholstery), bowed sideways by `curve`.
function pillow(THREE, o) {
  const w = o.w, h = o.h, t = o.t, rT = Math.min(o.rTop ?? 0.02, w / 2, h / 2), rB = Math.min(o.rBot ?? 0.02, w / 2, h / 2);
  const bevel = Math.max(1e-4, o.bevel ?? t / 2), pF = o.puffF ?? 0, pB = o.puffB ?? 0, curve = o.curve ?? 0, tile = o.tile ?? 0.5, nx = o.nx ?? 28;
  const ys = [];
  for (let k = 0; k <= 10; k++) ys.push(rB * (1 - Math.cos((k / 10) * Math.PI / 2)));
  for (let k = 1; k <= 10; k++) ys.push(rB + (h - rB - rT) * k / 10);
  for (let k = 1; k <= 16; k++) ys.push(h - rT + rT * Math.sin((k / 16) * Math.PI / 2));
  const hwAt = (y) => y < rB ? w / 2 - rB + Math.sqrt(Math.max(0, rB * rB - (rB - y) * (rB - y))) : y > h - rT ? w / 2 - rT + Math.sqrt(Math.max(0, rT * rT - (y - (h - rT)) * (y - (h - rT)))) : w / 2;
  const dist = (x, y) => { const ax = Math.abs(x);
    if (y > h - rT && ax > w / 2 - rT) return rT - Math.hypot(ax - (w / 2 - rT), y - (h - rT));
    if (y < rB && ax > w / 2 - rB) return rB - Math.hypot(ax - (w / 2 - rB), rB - y);
    return Math.min(w / 2 - ax, y, h - y); };
  const ny = ys.length - 1, P = [], U = [], I = [], puffR = 0.45 * Math.min(w, h) / 2;
  const idxF = (i, j) => j * (nx + 1) + i, nF = (ny + 1) * (nx + 1), idxB = (i, j) => (i === 0 || i === nx || j === 0 || j === ny) ? idxF(i, j) : nF + idxF(i, j);
  for (const side of [1, -1]) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
    const y = ys[j], x = (-1 + 2 * i / nx) * hwAt(y), d = Math.max(0, dist(x, y)), q = Math.min(1, d / bevel), prof = Math.sqrt(1 - (1 - q) * (1 - q));
    const puff = Math.sin(Math.min(1, d / puffR) * Math.PI / 2), z = side * ((t / 2) * prof + (side > 0 ? pF : pB) * puff) + curve * Math.pow(x / (w / 2), 2);
    P.push(x, y, z); U.push(x / tile + (side < 0 ? 0.37 : 0), y / tile); }
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    I.push(idxF(i, j), idxF(i + 1, j), idxF(i + 1, j + 1), idxF(i, j), idxF(i + 1, j + 1), idxF(i, j + 1));
    I.push(idxB(i, j), idxB(i + 1, j + 1), idxB(i + 1, j), idxB(i, j), idxB(i, j + 1), idxB(i + 1, j + 1)); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); g.setIndex(I); g.computeVertexNormals(); return g;
}

function chairMerge(THREE, list) {
  const P = [], N = [], U = [], I = []; let off = 0;
  for (const g0 of list) { const g = g0.index ? g0 : g0; const gp = g.attributes.position, gn = g.attributes.normal, gu = g.attributes.uv;
    for (let i = 0; i < gp.count; i++) { P.push(gp.getX(i), gp.getY(i), gp.getZ(i)); N.push(gn.getX(i), gn.getY(i), gn.getZ(i)); U.push(gu ? gu.getX(i) : 0, gu ? gu.getY(i) : 0); }
    if (g.index) for (let i = 0; i < g.index.count; i++) I.push(g.index.getX(i) + off); else for (let i = 0; i < gp.count; i++) I.push(i + off);
    off += gp.count; }
  const out = new THREE.BufferGeometry(); out.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); out.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); out.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); out.setIndex(I); return out;
}

function buildChairParts(THREE, o = {}) {
  const rad = (d) => d * Math.PI / 180, M = (...ms) => ms.reduce((a, m) => a.multiply(m), new THREE.Matrix4());
  const T = (x, y, z) => new THREE.Matrix4().makeTranslation(x, y, z), RX = (d) => new THREE.Matrix4().makeRotationX(rad(d)), RY = (d) => new THREE.Matrix4().makeRotationY(rad(d)), RZ = (d) => new THREE.Matrix4().makeRotationZ(rad(d));
  const pitch = o.pitch ?? 0.55, wT = o.woodTile ?? 0.6, fT = o.fabricTile ?? 0.12, folded = o.folded !== false, backTilt = o.backTilt ?? -11;
  const P = (opt, m) => pillow(THREE, opt).applyMatrix4(m);
  const box = (w, h, d, m) => new THREE.BoxGeometry(w, h, d).applyMatrix4(m);
  const seat = { wood: [], fabric: [], metal: [] }, standard = { wood: [], fabric: [], metal: [] };
  // back: bent-plywood shell with a round-arched top; the pad fills its front and just peeps over the top edge
  const backM = M(T(0, 0.21, -0.15), RX(backTilt));
  seat.wood.push(P({ w: 0.505, h: 0.80, rTop: 0.205, rBot: 0.035, t: 0.014, bevel: 0.006, curve: 0.06, tile: wT }, backM.clone()));
  seat.fabric.push(P({ w: 0.47, h: 0.62, rTop: 0.19, rBot: 0.06, t: 0.07, bevel: 0.034, puffF: 0.016, curve: 0.06, tile: fT }, M(backM.clone(), T(0, 0.19, 0.036))));
  // seat: thick cushion, upholstered all round, tipped up against the back when empty
  const seatM = folded ? M(T(0, 0.285, 0.005), RX(-13)) : M(T(0, 0.47, -0.10), RX(-86));
  seat.fabric.push(P({ w: 0.475, h: 0.47, rTop: 0.09, rBot: 0.055, t: 0.115, bevel: 0.05, puffF: 0.014, puffB: 0.012, curve: -0.008, tile: fT }, seatM));
  // standard: upright wooden panel with a round top, pivot bolt, armrest on top, steel foot
  standard.wood.push(P({ w: 0.215, h: 0.475, rTop: 0.1075, rBot: 0.03, t: 0.034, bevel: 0.009, tile: wT }, M(T(0, 0.165, -0.02), RX(-4), RY(90))));
  standard.wood.push(P({ w: 0.078, h: 0.31, rTop: 0.03, rBot: 0.02, t: 0.028, bevel: 0.011, tile: wT }, M(T(0, 0.652, -0.13), RX(87))));
  for (const sx of [-1, 1]) { const c = new THREE.CylinderGeometry(0.019, 0.019, 0.008, 24); c.applyMatrix4(M(T(sx * 0.019, 0.555, -0.012), RZ(90))); standard.metal.push(c); }
  standard.metal.push(box(0.05, 0.17, 0.085, T(0, 0.085, -0.02)));
  standard.metal.push(box(0.11, 0.012, 0.24, T(0, 0.006, -0.01)));
  // folded writing tablet for the standard at an aisle end (built for the +x side; mirror for -x)
  const tablet = P({ w: 0.30, h: 0.34, rTop: 0.05, rBot: 0.05, t: 0.016, bevel: 0.006, tile: wT }, M(T(0.045, 0.43, 0.11), RX(-24), T(0, -0.17, 0), RY(90)));
  const arm = box(0.02, 0.02, 0.05, T(0.025, 0.60, 0.02));
  return { pitch, seat, standard, tablet, tabletArm: arm };
}
if (typeof window !== 'undefined') { window.buildChairParts = buildChairParts; window.chairMerge = chairMerge; window.chairPillow = pillow; }
