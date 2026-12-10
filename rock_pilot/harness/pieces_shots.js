// node pieces_shots.js <viewer.html> <scene.json> <outdir>  -> views + rotor close-ups + low ground view
const { chromium } = require('playwright'); const path = require('path'); const fs = require('fs');
(async () => {
  const [html, sceneJson, out] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true });
  const S = JSON.parse(fs.readFileSync(sceneJson, 'utf8')); const cam = (S.camera || {}).pos || [0, 2, 0];
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1080, height: 720 } });
  p.on('pageerror', (e) => console.log('PAGEERR', e.message.slice(0, 500)));
  await p.goto('file://' + path.resolve(html));
  await p.waitForFunction('window.__viewer && (window.__viewer.ready || window.__viewer.error)', { timeout: 1200000 });
  const err = await p.evaluate(() => window.__viewer.error); if (err) { console.log('VIEWER ERROR', err); process.exit(2); }
  const shot = async (n, wait = 3000) => { await p.waitForTimeout(wait); await p.screenshot({ path: path.join(out, n + '.jpg'), type: 'jpeg', quality: 88, timeout: 600000 }); };
  for (const n of (await p.evaluate(() => window.__viewer.views))) { if (n === 'Top' || n === 'Back') continue; await p.evaluate((v) => window.__viewer.setView(v), n); await shot('v_' + n); }
  const look = async (pos, tgt) => p.evaluate(([pos, tgt]) => { const V = window.__viewer; V.camera.position.set(...pos); V.controls.target.set(...tgt); V.camera.lookAt(...tgt); V.controls.update(); }, [pos, tgt]);
  const d2 = (q) => Math.hypot(q[0] - cam[0], q[2] - cam[2]);
  const rotors = (S.pieces || []).filter((q) => q.kind === 'rotor' && q.hub).sort((a, c) => d2(a.hub) - d2(c.hub));
  if (rotors.length) {
    const r = rotors[0]; const live = await p.evaluate((n) => { const e = (window.__viewer.rotors || []).find((x) => x.name === n); return e && e.hub ? e.hub : null; }, r.name);
    const h = live || r.hub; const D = r.diameter_m || 40; const a = (r.axis_yaw_deg || 0) * Math.PI / 180; const ax = [Math.sin(a), 0, Math.cos(a)]; const sd = [Math.cos(a), 0, -Math.sin(a)];
    await look([h[0] + ax[0] * D * 1.5, h[1], h[2] + ax[2] * D * 1.5], h); await shot('c_rotor_front');
    await look([h[0] + sd[0] * D * 1.5, h[1], h[2] + sd[2] * D * 1.5], h); await shot('c_rotor_side_a'); await shot('c_rotor_side_b', 700);
    await look([h[0] + sd[0] * D * 0.35 + ax[0] * D * 0.35, h[1] + D * 0.05, h[2] + sd[2] * D * 0.35 + ax[2] * D * 0.35], h); await shot('c_hub_near_a'); await shot('c_hub_near_b', 700);
  }
  const bodies = (S.pieces || []).filter((q) => q.kind === 'building' && q.pos).sort((a, c) => d2(a.pos) - d2(c.pos));
  if (bodies.length) { const g = bodies[0].pos; const dx = cam[0] - g[0], dz = cam[2] - g[2], L = Math.hypot(dx, dz) || 1;
    const gy = await p.evaluate(([x, z]) => { const V = window.__viewer; return typeof V.groundY === 'function' ? V.groundY(x, z) : null; }, [g[0] + dx / L * 45, g[2] + dz / L * 45]);
    await look([g[0] + dx / L * 45, (gy == null ? g[1] : gy) + 4, g[2] + dz / L * 45], [g[0], (gy == null ? g[1] : gy) + 6, g[2]]); await shot('c_ground_low'); }
  console.log(await p.evaluate(() => (document.getElementById('stat') || {}).textContent || '')); await b.close();
})();
