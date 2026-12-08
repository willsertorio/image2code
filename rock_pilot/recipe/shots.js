// node shots.js <viewer.html> <outdir> [w h]  -> v_Photo/Orbit/Drone/Standing/Top/Compare.jpg
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
(async () => {
  const [html, out, w = '1080', h = '720'] = process.argv.slice(2);
  if (!html || !out) { console.log('usage: node shots.js <viewer.html> <outdir> [w h]'); process.exit(1); }
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: +w, height: +h } });
  p.on('console', (m) => { if (m.type() === 'error' && !m.text().includes('GPU stall due to ReadPixels')) console.log('CONSOLE', m.text().slice(0, 500)); });
  p.on('pageerror', (e) => console.log('PAGEERR', e.message.slice(0, 500)));
  await p.goto('file://' + path.resolve(html) + '?ui=1');
  try { await p.waitForFunction('window.__viewer && window.__viewer.ready', { timeout: 1200000 }); } catch (e) { console.log('viewer never became ready'); }
  const shot = async (n) => { await p.waitForTimeout(4000); await p.screenshot({ path: path.join(out, `v_${n}.jpg`), type: 'jpeg', quality: 88, timeout: 600000 }); console.log('saved', `v_${n}.jpg`); };
  for (const n of (await p.evaluate(() => window.__viewer.views))) {
    await p.evaluate((v) => window.__viewer.setView(v), n);
    await shot(n);
  }
  await p.evaluate(() => window.__viewer.setView('Photo'));
  await p.evaluate(() => window.__viewer.setCompare(true));
  await shot('Compare');
  console.log(await p.evaluate(() => (document.getElementById('stat') || {}).textContent || ''));
  await b.close();
})();
