// Screenshots of a relief viewer page: node pf_shots.js <viewer.html> <out_dir> [w h]
const { chromium } = require('playwright'); const path = require('path');
(async () => {
  const [html, out, w = '1200', h = '800'] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: +w, height: +h } });
  p.on('pageerror', e => console.log('PAGE ERROR', e.message)); p.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text()); });
  for (const v of ['photo', 'halfleft', 'left', 'halfright', 'right', 'high']) {
    await p.goto('file://' + path.resolve(html) + '?ui=0&view=' + v, { waitUntil: 'domcontentloaded' });
    await p.waitForFunction('window.__ready === true', null, { timeout: 180000 });
    await p.waitForTimeout(300);
    await p.screenshot({ path: path.join(out, v + '.jpg'), type: 'jpeg', quality: 88 });
  }
  await b.close();
})().catch(e => { console.log('FAILED', e.message); process.exit(1); });
