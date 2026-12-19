// Move recorder / replayer for window.HandFeed. Plain script, load after solver.js.
// Records ONLY tracking numbers (joint positions, labels, head angles), never camera pictures. Nothing is uploaded:
// on stop the browser downloads handbots-moves-<time>.json via a local Blob link.
//   R key or the "rec" button beside the camera preview: start / stop (cap 2 min). Red "REC 0:12" badge while recording.
//   ?replay=<name|path>: loop a recording into window.HandFeed instead of the camera (bare names load test/recordings/<name>.json).
//   Drop a recording .json onto the page to replay it.
// API: HandRec.start(), HandRec.stop({download}) -> recording object, HandRec.replay(rec|url), HandRec.recording, HandRec.replaying.
// File: { kind:'handbots-moves', v:1, date, aspect, dur, diag, diagEnd, frames:[{r, hands:[{lm,handed,arm,held,gesture,pinch,id,score}], body:{lm,vis,world,held}|null, head:{...}|null, p}] }
//   diag / diagEnd (at start / stop): camera settings + capabilities, measured fps, models, auto-mode and camera-fix logs, GPU name, browser.
//   p (per frame, camera only): HandTrack.perfSnap(): c camera fps, t tracker fps, q ratio, p/h/k/f pose/hands/crop/face ms, fe face every,
//   tm tracker ms per frame, d draw fps, s frames skipped so far, l auto level, ld load, lu light 0..255, pm pose model.
//   r = seconds since start; lm rounded to 1e-4, world/vis to 1e-3.
(() => {
  const MAX_S = 120;
  const rnd = (a, k) => { if (!a) return null; const o = new Array(a.length); for (let i = 0; i < a.length; i++) o[i] = Math.round(a[i] * k) / k; return o };
  const S = { rec: null, rep: null, btn: null, badge: null };
  const feedNow = () => window.HandFeed || (window.HandFeed = { hands: [], t: 0, aspect: 4 / 3, source: 'replay' });

  // ---------- recording ----------
  function snap(F, r) {
    const hands = (F.hands || []).filter(h => h && h.lm).map(h => ({ lm: rnd(h.lm, 1e4), handed: h.handed, arm: h.arm, held: h.held, gesture: h.gesture, pinch: h.pinch == null ? null : Math.round(h.pinch * 1e3) / 1e3, id: h.id, score: h.score == null ? null : Math.round(h.score * 1e3) / 1e3 }));
    const b = F.body && F.body.lm ? { lm: rnd(F.body.lm, 1e4), vis: rnd(F.body.vis, 1e3), world: rnd(F.body.world, 1e3), held: F.body.held } : null;
    let hd = null; if (F.head) { hd = {}; for (const k in F.head) { const v = F.head[k]; if (k !== 't' && typeof v === 'number') hd[k] = Math.round(v * 1e4) / 1e4 } }
    const o = { r: Math.round(r * 1e4) / 1e4, hands, body: b, head: hd };
    if (window.HandTrack && HandTrack.perfSnap && HandTrack.running) try { o.p = HandTrack.perfSnap() } catch (e) { }
    return o }
  function tick() { const R = S.rec; if (!R) return; requestAnimationFrame(tick); const F = window.HandFeed; const r = (performance.now() - R.t0) / 1000;
    if (F) { const key = (F.t || 0) + '|' + (F.body && F.body.t) + '|' + (F.head && F.head.t); if (key !== R.key) { R.key = key; R.frames.push(snap(F, r)); if (F.aspect) R.aspect = F.aspect } }
    if (S.badge) S.badge.textContent = 'REC ' + Math.floor(r / 60) + ':' + String(Math.floor(r % 60)).padStart(2, '0');
    if (r >= MAX_S) stop() }
  const diag = () => { try { return window.HandTrack && HandTrack.diagInfo ? HandTrack.diagInfo() : null } catch (e) { return { err: String(e) } } };
  function start() { if (S.rec) return; S.rec = { t0: performance.now(), frames: [], key: null, aspect: (window.HandFeed && HandFeed.aspect) || 4 / 3, diag: diag() }; ui(); S.badge.style.display = 'block'; if (S.btn) S.btn.textContent = 'stop'; requestAnimationFrame(tick) }
  function stop(o = {}) { const R = S.rec; if (!R) return null; S.rec = null; if (S.badge) S.badge.style.display = 'none'; if (S.btn) S.btn.textContent = 'rec';
    const out = { kind: 'handbots-moves', v: 1, date: new Date().toISOString(), aspect: R.aspect, dur: R.frames.length ? R.frames[R.frames.length - 1].r : 0, diag: R.diag, diagEnd: diag(), frames: R.frames };
    if (o.download !== false) { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], { type: 'application/json' }));
      a.download = 'handbots-moves-' + out.date.replace(/[:.]/g, '-').slice(0, 19) + '.json'; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove() }, 2000) }
    return out }
  const toggle = () => S.rec ? stop() : start();

  // ---------- replay ----------
  function replay(rec) { if (typeof rec === 'string') return fetch(rec).then(r => { if (!r.ok) throw new Error('replay: ' + r.status + ' ' + rec); return r.json() }).then(replay);
    if (!rec || !rec.frames || !rec.frames.length) throw new Error('replay: empty recording');
    try { if (window.HandTrack && HandTrack.running) HandTrack.stop() } catch (e) { }
    const first = !S.rep; S.rep = { rec, t0: performance.now(), i: -1, loops: 0 }; const F = feedNow(); F.source = 'replay'; if (rec.aspect) F.aspect = rec.aspect;
    if (first) requestAnimationFrame(play); return Promise.resolve(rec) }
  function play() { const P = S.rep; if (!P) return; requestAnimationFrame(play); const fr = P.rec.frames, dur = Math.max(P.rec.dur || 0, 1 / 30);
    let now = performance.now(); if (P.last && now - P.last > 250) P.t0 += now - P.last - 1000 / 60; P.last = now; // page stalled: pause the replay, do not skip
    const el = (now - P.t0) / 1000, loop = Math.floor(el / dur), e = el - loop * dur;
    let i = loop !== P.loops ? 0 : Math.max(0, P.i); while (i + 1 < fr.length && fr[i + 1].r <= e) i++;
    if (i === P.i && loop === P.loops) return; P.i = i; P.loops = loop;
    const f = fr[i], F = feedNow(), t = now / 1000; F.t = t; F.source = 'replay'; if (P.rec.aspect) F.aspect = P.rec.aspect;
    F.hands = f.hands.map(h => Object.assign({}, h, { lm: h.lm.slice() }));
    F.body = f.body ? { lm: f.body.lm.slice(), vis: f.body.vis && f.body.vis.slice(), world: f.body.world && f.body.world.slice(), held: f.body.held, t } : null;
    F.head = f.head ? Object.assign({}, f.head, { t }) : null }

  // ---------- UI ----------
  function ui() { if (!S.badge) { const b = S.badge = document.createElement('div'); b.id = 'hr-badge';
      b.style.cssText = 'position:fixed;left:12px;top:12px;z-index:10000;background:#d11;color:#fff;font:bold 13px system-ui,sans-serif;padding:4px 10px;border-radius:8px;display:none;box-shadow:0 2px 8px #0008';
      document.body.appendChild(b) }
    const w = document.getElementById('ht-wrap'); if (w && !S.btn) { const btn = S.btn = document.createElement('button'); btn.id = 'hr-btn'; btn.title = 'record your moves (r): joint positions only, no picture'; btn.textContent = S.rec ? 'stop' : 'rec';
      btn.style.cssText = 'pointer-events:auto;position:absolute;right:52px;top:-26px;border:0;border-radius:8px;background:#000a;color:#f66;font:12px system-ui;padding:3px 8px;cursor:pointer';
      btn.onclick = e => { e.stopPropagation(); toggle() }; w.appendChild(btn);
      new MutationObserver(() => { btn.style.top = w.classList.contains('off') ? 'auto' : '-26px'; btn.style.bottom = w.classList.contains('off') ? '0' : '' }).observe(w, { attributes: true, attributeFilter: ['class'] }) }
    return !!S.btn }
  const boot = () => { const iv = setInterval(() => { if (ui()) clearInterval(iv) }, 500); ui();
    const q = new URLSearchParams(location.search).get('replay');
    if (q) { const url = /[\/\\]/.test(q) || /^https?:/.test(q) ? q : 'test/recordings/' + (q.endsWith('.json') ? q : q + '.json'); replay(url).catch(e => console.error(String(e))) } };
  document.readyState === 'loading' ? addEventListener('DOMContentLoaded', boot) : boot();
  addEventListener('keydown', e => { if ((e.key === 'r' || e.key === 'R') && !e.ctrlKey && !e.metaKey && !e.altKey && !/^(INPUT|TEXTAREA|SELECT)$/.test((e.target && e.target.tagName) || '') && !(e.target && e.target.isContentEditable)) { e.preventDefault(); toggle() } });
  addEventListener('dragover', e => { if (e.dataTransfer && [...e.dataTransfer.types].includes('Files')) e.preventDefault() });
  addEventListener('drop', e => { const f = e.dataTransfer && e.dataTransfer.files[0]; if (!f || !/json$/i.test(f.name + f.type)) return; e.preventDefault();
    f.text().then(s => replay(JSON.parse(s))).catch(err => console.error('replay drop: ' + err)) });
  window.HandRec = { start, stop, toggle, replay, get recording() { return !!S.rec }, get replaying() { return !!S.rep }, get pos() { return S.rep && { i: S.rep.i, loops: S.rep.loops, t0: S.rep.t0 } }, stopReplay() { S.rep = null } };
})();
