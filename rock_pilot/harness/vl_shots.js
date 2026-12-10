// Screenshots of a video-layers page: node vl_shots.js <out_dir_of_page> <shots_dir> [times,comma] [views,comma] [w h]
const { chromium } = require('playwright'); const http = require('http'); const fs = require('fs'); const path = require('path');
(async () => {
  const [dir, out, times = '1,5,9', views = 'clip,left,right', w = '1280', h = '720'] = process.argv.slice(2);
  const types = { '.html': 'text/html', '.mp4': 'video/mp4', '.webm': 'video/webm', '.bin': 'application/octet-stream', '.json': 'application/json', '.js': 'text/javascript' };
  const srv = http.createServer((q, r) => {
    const f = path.join(dir, decodeURIComponent(q.url.split('?')[0]).replace(/^\/$/, '/index.html'));
    if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); }
    const st = fs.statSync(f); const m = /bytes=(\d+)-(\d*)/.exec(q.headers.range || ''); const t = types[path.extname(f)] || 'application/octet-stream';
    if (m) { const a = +m[1], b = m[2] ? +m[2] : st.size - 1; r.writeHead(206, { 'Content-Type': t, 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Accept-Ranges': 'bytes', 'Content-Length': b - a + 1 }); fs.createReadStream(f, { start: a, end: b }).pipe(r); }
    else { r.writeHead(200, { 'Content-Type': t, 'Content-Length': st.size, 'Accept-Ranges': 'bytes' }); fs.createReadStream(f).pipe(r); }
  }).listen(0); const port = srv.address().port;
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'] });
  const p = await b.newPage({ viewport: { width: +w, height: +h } }); let bad = 0;
  p.on('pageerror', e => { console.log('PAGE ERROR', e.message); bad = 1; }); p.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 300)); });
  for (const t of times.split(',')) for (const v of views.split(',')) {
    await p.goto(`http://127.0.0.1:${port}/index.html?ui=0&t=${t}&view=${v}`, { waitUntil: 'domcontentloaded' });
    try { await p.waitForFunction('window.__ready === true || window.__error', null, { timeout: 60000 }); } catch (e) { console.log('FAILED not ready', t, v); bad = 1; continue; }
    const err = await p.evaluate('window.__error || ""'); if (err) { console.log('PAGE ERROR', err); bad = 1; continue; }
    await p.waitForTimeout(300); await p.screenshot({ path: path.join(out, `t${t}_${v}.jpg`), quality: 90 });
  }
  await b.close(); srv.close(); process.exit(bad);
})();
