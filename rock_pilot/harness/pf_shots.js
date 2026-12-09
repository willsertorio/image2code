// Screenshots of a relief viewer page: node pf_shots.js <viewer.html> <out_dir> [w h] [views,comma] [extra query] [name suffix]
const { chromium } = require('playwright'); const path = require('path');
(async () => {
  const [html, out, w = '1200', h = '800', views = 'photo,halfleft,left,halfright,right,high', extra = '', suffix = ''] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: +w, height: +h } });
  p.on('pageerror', e => console.log('PAGE ERROR', e.message)); p.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text()); });
  for (const v of views.split(',')) {
    await p.goto('file://' + path.resolve(html) + '?ui=0&view=' + v + (extra ? '&' + extra : '&motion=0'), { waitUntil: 'domcontentloaded' });
    await p.waitForFunction('window.__ready === true', null, { timeout: 180000 });
    await p.waitForTimeout(300);
    await p.screenshot({ path: path.join(out, v + suffix + '.jpg'), type: 'jpeg', quality: 88 });
  }
  await b.close();
})().catch(e => { console.log('FAILED', e.message); process.exit(1); });
