// Webcam hand tracker -> window.HandFeed (see handbots contract).
// Plain script. Include it as <script src="track.js"></script>; it loads vendor/vision_bundle.js
// (MediaPipe Tasks Vision 1.5.0, IIFE build, global `Vision`) itself if that is not already on the page.
// All files are local: vendor/vision_bundle.js, vendor/wasm/vision_wasm_internal.{js,wasm},
// vendor/models/gesture_recognizer.task, pose_landmarker_{full,lite}.task (body -> HandFeed.body {lm, world, vis, held, t}; ?pose=0 off, ?poseEvery=N, ?poseModel=lite, ?poseConf=0.3).
// Hands carry arm ('L'|'R': pose arm 15.. / 16..; with a body a hand's id is tied to its arm) and held (kept on the pose wrist while the recognizer lost it). HandTrack.video, .onFrame(cb(feed, ts, video)), .stats. Camera starts on HandTrack.start() or with ?cam=1.
// Fast moves: ?lead=ms look-ahead (default 25, 0 off); ?crop=0 disables zoomed re-acquisition of lost hands; ?sharp=1 / HandTrack.setSharp(on) short exposure if the camera supports it (default off).
// Speed diagnostics (see "diagnostics, auto performance mode" below): the preview shows measured camera fps, tracker fps, per-model ms,
// draw fps and light; auto mode cuts tracker cost when it can't keep up with the camera (?auto=0 off; HandTrack.load 0..1 for the
// engine); a slow camera (<= 20 fps) gets faster settings tried automatically (?camfix=0 off). HandTrack.diagInfo()/perfSnap() feed recorder.js.
(() => {
  const SELF = (document.currentScript && document.currentScript.src) || location.href;
  const BASE = new URL('vendor/', SELF).href;
  // One Euro filter per coordinate, normalized image units, dt in seconds:
  //   minCutoff 1.2 Hz (calm when still), dCutoff 1.0 Hz, beta 0.02 for z.
  //   x,y use beta 0.02*20 = 0.4: hand speeds are only ~0.3..3 units/s, so a literal 0.02 would add
  //   <0.06 Hz and lag badly; 0.4 lifts the cutoff to ~2..3 Hz on moderate moves, ~5 Hz on fast swipes.
  const EURO = { minCutoff: 0.9, beta: 0.02, betaScale: 20, dCutoff: 1.0 };
  const PINCH = { open: 0.95, closed: 0.25, on: 0.7, off: 0.4 }; // ratio thumbTip-indexTip / wrist-middleMCP
  const GESTURE_FRAMES = 3, MATCH_DIST = 0.25, LOST_FRAMES = 0;
  const COLORS = ['#38e8ff', '#ff5fd2', '#ffd24a', '#7dff7a'];
  const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];

  // Body: PoseLandmarker (33 points). POSE_EVERY: run pose on every Nth video frame (hands run every frame), predict in between.
  const QS = new URLSearchParams(location.search);
  // Pose runs every video frame by default. Low detection thresholds + POSE_CONFIRM frames before a new body is shown;
  // a lost body is held (velocity decays) for POSE_HOLD ms (body.held = true) and resumes through the same filters.
  const POSE_MODEL = 'models/pose_landmarker_' + (QS.get('poseModel') || 'full') + '.task', POSE_EVERY = +(QS.get('poseEvery') || 1), POSE_HOLD = 700, POSE_CONFIRM = 4, POSE_OFF = QS.get('pose') === '0';
  const POSE_CONF = +(QS.get('poseConf') || 0.3), HAND_TRK = +(QS.get('handTrk') || 0.5);
  // left/right landmark pairs (anatomical). SWAP_J: joints used to detect a sudden label swap (MediaPipe flips when side-on / turning).
  const PAIRS = [[1,4],[2,5],[3,6],[7,8],[9,10],[11,12],[13,14],[15,16],[17,18],[19,20],[21,22],[23,24],[25,26],[27,28],[29,30],[31,32]];
  const SWAP_J = [11, 13, 15, 23, 25, 27];
  // hands: a hand the recognizer drops is held on its pose wrist for up to HAND_HOLD ms (hand.held = true).
  const HAND_HOLD = QS.get('hold') === '0' ? 0 : 1500, ARM_MATCH = 0.22;
  const TORSO = new Set([11, 12, 23, 24]);
  // pose One Euro speed coefficient multiplier per joint: fast limbs lag less (elbows x1.5, wrists/hand points x2.5, legs x1.5)
  const LIMB_BETA = { 13: 1.5, 14: 1.5, 15: 2.5, 16: 2.5, 17: 2.5, 18: 2.5, 19: 2.5, 20: 2.5, 21: 2.5, 22: 2.5, 25: 1.5, 26: 1.5, 27: 1.5, 28: 1.5 };
  // look-ahead (s) on body and hand outputs to cancel tracker+filter latency (constant velocity, clamped). ?lead=0 off, ?lead=ms
  const LEAD = QS.has('lead') ? +QS.get('lead') / 1000 : 0.025, LEAD_MAX = 0.03; // LEAD_MAX: max look-ahead shift, image units
  const clampL = v => v > LEAD_MAX ? LEAD_MAX : v < -LEAD_MAX ? -LEAD_MAX : v; // shoulders, hips: smoothed a little more
  const POSE_BONES = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],[11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],[12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[11,23],[12,24],[23,24],[23,25],[24,26],[25,27],[26,28],[27,29],[28,30],[29,31],[30,32],[27,31],[28,32]];
  const feed = window.HandFeed = window.HandFeed || { hands: [], t: 0, aspect: 4 / 3, source: 'camera' };
  const st = { cbs: [], stats: { poseMs: 0, handMs: 0, bodyLost: 0, bodyHeldFrames: 0, swaps: 0, handHeldFrames: 0, handLost: 0, cropMs: 0, cropTries: 0, cropHits: 0, cropFrameMs: 0, trkMs: 0 }, running: false, fps: 0, video: null, stream: null, rec: null, lastTs: -1, tracks: [], nextId: 1, frames: 0, fpsT: 0, previewOn: true, ui: null, statusMsg: '' };

  // ---- One Euro filter ----
  const alpha = (cut, dt) => { const r = 2 * Math.PI * cut * dt; return r / (r + 1) };
  class Euro { constructor(beta, minCut) { this.b = beta; this.mc = minCut || EURO.minCutoff; this.x = null; this.dx = 0 }
    f(v, dt) { if (this.x === null || dt <= 0) { this.x = v; return v }
      const d = (v - this.x) / dt; this.dx += alpha(EURO.dCutoff, dt) * (d - this.dx);
      const c = this.mc + this.b * Math.abs(this.dx); this.x += alpha(c, dt) * (v - this.x); return this.x } }

  // ---- UI ----
  function ui() { if (st.ui) return st.ui;
    const css = document.createElement('style'); css.textContent = `
#ht-wrap{position:fixed;right:12px;bottom:12px;width:220px;z-index:9999;font:12px system-ui,sans-serif;color:#fff;pointer-events:none}
#ht-cv{display:block;width:220px;border-radius:12px;background:#000a;box-shadow:0 2px 12px #0008}
#ht-wrap.off #ht-cv{display:none}
#ht-btn{pointer-events:auto;position:absolute;right:6px;top:-26px;border:0;border-radius:8px;background:#000a;color:#fff;font:12px system-ui;padding:3px 8px;cursor:pointer}
#ht-wrap.off #ht-btn{top:auto;bottom:0}
#ht-st{margin-top:4px;padding:4px 7px;font:11px/1.35 system-ui,sans-serif;background:#000b;border-radius:8px;text-shadow:0 1px 2px #000}
#ht-st b{color:#ffd24a;font-weight:600}#ht-st i{color:#9fe8ff;font-style:normal}
#ht-wrap.off #ht-st{display:none}
#ht-msg{position:fixed;left:50%;top:12px;transform:translateX(-50%);background:#000c;color:#fff;padding:6px 12px;border-radius:8px;font:13px system-ui;z-index:9999;display:none}`;
    document.head.appendChild(css);
    const w = document.createElement('div'); w.id = 'ht-wrap';
    w.innerHTML = '<canvas id="ht-cv" width="440" height="330"></canvas><button id="ht-btn" title="camera preview (c)">cam</button><div id="ht-st"></div>';
    const msg = document.createElement('div'); msg.id = 'ht-msg';
    document.body.append(w, msg);
    w.querySelector('#ht-btn').onclick = e => { e.stopPropagation(); if (!st.running && !st.starting) start(); else togglePreview() };
    st.ui = { w, cv: w.querySelector('#ht-cv'), ctx: w.querySelector('#ht-cv').getContext('2d'), st: w.querySelector('#ht-st'), msg };
    return st.ui }
  function status(t) { st.statusMsg = t; const u = ui(); u.msg.textContent = t; u.msg.style.display = t ? 'block' : 'none' }
  function togglePreview(on) { st.previewOn = on === undefined ? !st.previewOn : !!on; ui().w.classList.toggle('off', !st.previewOn); return st.previewOn }
  addEventListener('keydown', e => { if ((e.key === 'c' || e.key === 'C') && !e.ctrlKey && !e.metaKey && !e.altKey && !/INPUT|TEXTAREA/.test(document.activeElement && document.activeElement.tagName)) togglePreview() });

  // ---- MediaPipe ----
  function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('load ' + src)); document.head.appendChild(s) }) }
  async function makeRecognizer(mode, n) {
    if (!window.Vision) await loadScript(BASE + 'vision_bundle.js');
    const { FilesetResolver, GestureRecognizer } = window.Vision;
    const files = await FilesetResolver.forVisionTasks(BASE + 'wasm');
    const opts = d => ({ baseOptions: { modelAssetPath: BASE + 'models/gesture_recognizer.task', delegate: d }, runningMode: mode || 'VIDEO', numHands: n || 2,
      minHandDetectionConfidence: mode ? 0.4 : 0.5, minHandPresenceConfidence: HAND_TRK, minTrackingConfidence: HAND_TRK });
    try { const r = await GestureRecognizer.createFromOptions(files, opts(mode ? st.delegate || 'GPU' : 'GPU')); if (!mode) st.delegate = 'GPU'; return r }
    catch (e) { console.warn('HandTrack: GPU delegate failed, using CPU', e); if (!mode) st.delegate = 'CPU'; return GestureRecognizer.createFromOptions(files, opts('CPU')) } }
  async function makePose(model) {
    const { FilesetResolver, PoseLandmarker } = window.Vision; const files = await FilesetResolver.forVisionTasks(BASE + 'wasm');
    const opts = d => ({ baseOptions: { modelAssetPath: BASE + (model ? 'models/pose_landmarker_' + model + '.task' : POSE_MODEL), delegate: d }, runningMode: 'VIDEO', numPoses: 1,
      minPoseDetectionConfidence: POSE_CONF, minPosePresenceConfidence: POSE_CONF, minTrackingConfidence: POSE_CONF, outputSegmentationMasks: false });
    try { return await PoseLandmarker.createFromOptions(files, opts(st.delegate || 'GPU')) }
    catch (e) { console.warn('HandTrack: pose GPU failed, using CPU', e); return PoseLandmarker.createFromOptions(files, opts('CPU')) } }

  // ---- body ----
  // One Euro per coordinate (x,y beta like the hands; torso points use a lower min cutoff, steadier). Between pose frames
  // each point is extrapolated with its filtered velocity, so the body moves every video frame. Kept 0.4 s through dropouts.
  // Robustness: (1) label-swap guard: if swapping every L/R pair fits the previous frame far better, MediaPipe flipped
  // its labels (common side-on / turning round): swap back, and keep doing so while it stays flipped, so labels stay
  // anatomical and continuous through a 360 turn. (2) visibility-weighted hold: a joint with low visibility is pulled
  // toward its last well-seen offset from the torso centre (image) / its last well-seen world position, so far-side
  // joints stay believable. (3) dropouts: hold + decaying extrapolation for POSE_HOLD ms (out.held), same filters on return.
  const F32 = n => new Float32Array(n);
  const body = { f: null, fw: null, lt: -1, lm: F32(99), vel: F32(99), wl: F32(99), wvel: F32(99), vis: F32(33), off: F32(99), offW: F32(99), offOk: new Uint8Array(33),
    r: F32(99), rw: F32(99), rv: F32(33), swapped: false, confirm: 0, out: null, pf: 0, pfT: 0, fps: 0 };
  body.spike = new Uint8Array(33); body.bone = F32(33);
  const GATE = QS.get('gate') === '1' /* off by default: fastbench 2026-12-19 gate0 beat gate1 */, GATE_J = [[13, 11], [14, 12], [15, 13], [16, 14], [25, 23], [26, 24], [27, 25], [28, 26]], GATE_KIDS = { 15: [17, 19, 21], 16: [18, 20, 22], 27: [29, 31], 28: [30, 32] };
  const swapPairs =(a, n) => { for (const [l, r] of PAIRS) for (let c = 0; c < n; c++) { const t = a[l * n + c]; a[l * n + c] = a[r * n + c]; a[r * n + c] = t } };
  function processPose(res, now) {
    const P = res && res.landmarks && res.landmarks[0], W = res && res.worldLandmarks && res.worldLandmarks[0];
    if (!P) { if (body.lt >= 0 && now - body.lt > POSE_HOLD) { body.f = null; body.lt = -1; body.out = null; body.confirm = 0; body.swapped = false; body.offOk.fill(0) } else if (!body.out) body.confirm = 0; return }
    const { r, rw, rv } = body;
    for (let j = 0; j < 33; j++) { const p = P[j], w = W ? W[j] : p; r[j * 3] = 1 - p.x; r[j * 3 + 1] = p.y; r[j * 3 + 2] = p.z;
      rw[j * 3] = -w.x; rw[j * 3 + 1] = w.y; rw[j * 3 + 2] = w.z; rv[j] = p.visibility === undefined ? 1 : p.visibility }
    if (body.swapped) { swapPairs(r, 3); swapPairs(rw, 3); swapPairs(rv, 1) }
    if (body.f && now - body.lt < 500) { // swap guard vs the previous filtered pose (image xy + world)
      let same = 0, cross = 0; const L = body.lm, WL = body.wl;
      for (const a of SWAP_J) { const b = a + 1, d = (i, j, A, B) => Math.hypot(A[i * 3] - B[j * 3], A[i * 3 + 1] - B[j * 3 + 1]);
        same += d(a, a, r, L) + d(b, b, r, L) + 0.3 * (d(a, a, rw, WL) + d(b, b, rw, WL));
        cross += d(a, b, r, L) + d(b, a, r, L) + 0.3 * (d(a, b, rw, WL) + d(b, a, rw, WL)) }
      if (QS.get('swap') !== '0' && cross < same * 0.5 && same > 0.25) { swapPairs(r, 3); swapPairs(rw, 3); swapPairs(rv, 1); body.swapped = !body.swapped; st.stats.swaps++ } }
    // facing check: when the face is clearly toward the camera, the anatomical left shoulder (11) must be on the viewer's left
    // in the mirrored picture. If not, the labels are swapped (a false swap-guard lock, e.g. hands up near the head): fix it now.
    if (QS.get('swap') !== '0' && rv[0] > 0.8 && rv[2] > 0.7 && rv[5] > 0.7 && rv[11] > 0.5 && rv[12] > 0.5 && r[11 * 3] > r[12 * 3] + 0.02) { swapPairs(r, 3); swapPairs(rw, 3); swapPairs(rv, 1); body.swapped = !body.swapped; st.stats.faceFix = (st.stats.faceFix || 0) + 1; flipArms() }
    // outlier gate: a limb joint that lands far from its constant-velocity prediction AND stretches its bone well past its usual
    // length is a one-frame spike (blur, the other arm, a misfit): use the prediction with low visibility instead. A second
    // deviating frame in a row is accepted (a real fast move persists). ?gate=0 off.
    if (GATE && body.f && body.lt >= 0 && now - body.lt < 150) { const gdt = (now - body.lt) / 1000, A = feed.aspect, L = body.lm, V = body.vel, WL = body.wl, WV = body.wvel;
      const shW0 = Math.max(0.06, Math.hypot((L[33] - L[36]) * A, L[34] - L[37])), lim = Math.max(0.12, 0.7 * shW0);
      for (const [j, p] of GATE_J) { const k = j * 3, px = L[k] + V[k] * gdt, py = L[k + 1] + V[k + 1] * gdt;
        const dev = Math.hypot((r[k] - px) * A, r[k + 1] - py);
        const bl = Math.hypot((r[k] - r[p * 3]) * A, r[k + 1] - r[p * 3 + 1]), bl0 = body.bone[j] || 0;
        const bad = dev > lim && (bl0 > 0 && (bl > 1.6 * bl0 + 0.02 || bl < 0.4 * bl0) || dev > 2 * lim);
        if (bad && body.spike[j] < 1) { body.spike[j]++; st.stats.gated = (st.stats.gated || 0) + 1;
          const ex = px - r[k], ey = py - r[k + 1]; for (const q of GATE_KIDS[j] || []) { r[q * 3] += ex; r[q * 3 + 1] += ey; rv[q] = Math.min(rv[q], 0.5) }
          r[k] = px; r[k + 1] = py; r[k + 2] = L[k + 2]; for (let c = 0; c < 3; c++) rw[k + c] = WL[k + c] + WV[k + c] * gdt; rv[j] = Math.min(rv[j], 0.5) }
        else { body.spike[j] = 0; if (rv[j] > 0.7 && rv[p] > 0.7) body.bone[j] = bl0 ? bl0 + 0.1 * (bl - bl0) : bl } } }
    // torso centre, visibility weighted
    let cx = 0, cy = 0, cz = 0, cw = 0; for (const j of [11, 12, 23, 24]) { const w = 0.05 + rv[j]; cx += r[j * 3] * w; cy += r[j * 3 + 1] * w; cz += r[j * 3 + 2] * w; cw += w }
    cx /= cw; cy /= cw; cz /= cw;
    for (let j = 0; j < 33; j++) { const v = rv[j], k = j * 3;
      if (v > 0.65) { body.off[k] = r[k] - cx; body.off[k + 1] = r[k + 1] - cy; body.off[k + 2] = r[k + 2] - cz; for (let c = 0; c < 3; c++) body.offW[k + c] = rw[k + c]; body.offOk[j] = 1 }
      else if (body.offOk[j]) { const a = Math.min(1, Math.max(0, (v - 0.05) / 0.4)), cc = [cx, cy, cz];
        for (let c = 0; c < 3; c++) { r[k + c] = a * r[k + c] + (1 - a) * (cc[c] + body.off[k + c]); rw[k + c] = a * rw[k + c] + (1 - a) * body.offW[k + c] } } }
    if (!body.f) { const mk = () => Array.from({ length: 99 }, (_, k) => new Euro(k % 3 === 2 ? EURO.beta : EURO.beta * EURO.betaScale * (LIMB_BETA[k / 3 | 0] || 1), TORSO.has(k / 3 | 0) ? 0.5 : 0.8)); body.f = mk(); body.fw = mk() }
    const dt = body.lt < 0 ? 0 : Math.min(0.3, (now - body.lt) / 1000); body.lt = now;
    for (let k = 0; k < 99; k++) { body.lm[k] = body.f[k].f(r[k], dt); body.vel[k] = dt > 0 ? body.f[k].dx : 0; body.wl[k] = body.fw[k].f(rw[k], dt); body.wvel[k] = dt > 0 ? body.fw[k].dx : 0 }
    body.vis.set(rv);
    // a new body must look like one for POSE_CONFIRM frames running (head + both shoulders seen, sane shoulder width):
    // low thresholds otherwise make the model hallucinate a body on a close-up hand.
    // also: a seen hand bigger than ~0.6 shoulder widths means the 'body' is drawn over a close-up hand (checked continuously).
    const shW = Math.hypot((r[33] - r[36]) * feed.aspect, r[34] - r[37]);
    const handBig = feed.hands.some(h => !h.held && Math.hypot((h.lm[0] - h.lm[27]) * feed.aspect, h.lm[1] - h.lm[28]) > 0.6 * shW);
    const plaus = !handBig && rv[0] > 0.6 && rv[11] > 0.6 && rv[12] > 0.6 && shW > 0.06;
    body.bad = handBig ? (body.bad || 0) + 1 : 0;
    if (body.out && body.bad >= 3) { body.out = null; body.confirm = 0; feed.body = null; return }
    if (!body.out) body.confirm = plaus ? body.confirm + 1 : 0;
    if (!body.out && body.confirm >= POSE_CONFIRM) body.out = { lm: F32(99), world: F32(99), vis: body.vis, t: 0, held: false };
    body.pf++; if (now - body.pfT > 1000) { body.fps = body.pf * 1000 / (now - body.pfT); body.pf = 0; body.pfT = now } }
  function bodyOut(now) { if (!body.out) { feed.body = null; return }
    // between/after pose frames: extrapolate with velocity that decays (tau 0.12 s), so a dropout coasts and stops, never flies off
    const age = Math.max(0, now - body.lt) / 1000, e = 0.12 * (1 - Math.exp(-age / 0.12)), held = age > 0.07;
    if (held && !body.out.held) st.stats.bodyLost++; if (held) st.stats.bodyHeldFrames++;
    const lead = held ? 0 : LEAD; // no look-ahead while coasting through a dropout
    for (let k = 0; k < 99; k++) { body.out.lm[k] = body.lm[k] + body.vel[k] * e + clampL(body.vel[k] * lead); body.out.world[k] = body.wl[k] + body.wvel[k] * e + clampL(body.wvel[k] * lead) }
    body.out.held = held; body.out.t = now / 1000; feed.body = body.out }

  // pose anchor for a hand on arm 'L' (anatomical left, pose 15/17/19) or 'R' (16/18/20): wrist + direction to the knuckles
  function armAnchor(arm) { const B = feed.body; if (!B || B.held) return null; const w = arm === 'L' ? 15 : 16, L = B.lm, A = feed.aspect;
    if (B.vis[w] < 0.3) return null;
    const mx = (L[(w + 2) * 3] + L[(w + 4) * 3]) / 2, my = (L[(w + 2) * 3 + 1] + L[(w + 4) * 3 + 1]) / 2, dx = (mx - L[w * 3]) * A, dy = my - L[w * 3 + 1];
    return { x: L[w * 3], y: L[w * 3 + 1], ang: Math.atan2(dy, dx), len: Math.max(1e-3, Math.hypot(dx, dy)) } }

  // ---- per-frame ----
  // Hands, round 6 (tested offline on the owner's recording with test/handreplay.mjs):
  //  identity: a detection matches the track nearest its PREDICTED wrist (last wrist + velocity), aspect-correct distances; a
  //    track lost for longer than a few frames is kept LOST_KEEP ms (not drawn) and a hand that comes back at the same arm's pose
  //    wrist gets the same id back (each arm has one hand), so ids only change when a hand really leaves. Two detections of one
  //    hand (MediaPipe sometimes returns the same hand twice) are merged (stats.dupDrop).
  //  arm (assignArms): sticky, see there.  hold: a dropped hand rides on its pose wrist with an offset that fades out (HELD_TAU).
  const LOST_KEEP = 1500, HELD_TAU = 0.12, DUP_DIST = 0.035;
  const dI = (ax, ay, bx, by) => Math.hypot((ax - bx) * feed.aspect, ay - by);
  // pose wrists for the hands (image coords, mirrored like the hands), or null when there is no live body
  function poseWrists() { const B = feed.body; if (!B || B.held || !B.lm) return null; const L = B.lm, A = feed.aspect;
    const shW = Math.max(0.05, Math.hypot((L[33] - L[36]) * A, L[34] - L[37]));
    return { L: B.vis[15] >= 0.2 ? [L[45], L[46]] : null, R: B.vis[16] >= 0.2 ? [L[48], L[49]] : null, shW } }
  // the arm whose pose wrist a point clearly sits at ('L'/'R'), else null
  function nearArm(PW, x, y) { if (!PW) return null; const l = PW.L ? dI(x, y, PW.L[0], PW.L[1]) : 9, r = PW.R ? dI(x, y, PW.R[0], PW.R[1]) : 9, m = Math.min(l, r);
    if (m > Math.max(ARM_MATCH, 0.6 * PW.shW)) return null; if (Math.abs(l - r) < Math.max(0.04, 0.15 * PW.shW)) return null; return l < r ? 'L' : 'R' }
  function newTrack(d, now) { const t = { id: st.nextId++, f: Array.from({ length: 63 }, (_, k) => new Euro(k % 3 === 2 ? EURO.beta : EURO.beta * EURO.betaScale)), lt: now, seen: now, born: now, gesture: d.gesture, cand: d.gesture, candN: 0, pinchOn: false, good: new Float32Array(63), anc: null, arm: null, hv: 0, armT: 0, vx: 0, vy: 0, hand: { id: 0, lm: new Float32Array(63), handed: d.handed, gesture: 'None', score: 0, pinch: 0, held: false, arm: null } };
    t.hand.id = t.id; return t }
  function process(res, now) {
    const A = feed.aspect, PW = poseWrists();
    let dets = (res.landmarks || []).map((l, i) => {
      const raw = new Float32Array(63); l.forEach((p, j) => { raw[j * 3] = 1 - p.x; raw[j * 3 + 1] = p.y; raw[j * 3 + 2] = p.z });
      const h = (res.handedness[i] || [])[0] || {}, g = (res.gestures[i] || [])[0] || {};
      // Checked 2026-12-18 against the pose (anatomical, reliable): on our raw camera image MediaPipe's label already names the user's real hand. No swap.
      const handed = h.categoryName === 'Left' ? 'Left' : 'Right';
      return { raw, handed, score: h.score || 0, gesture: g.categoryName || 'None' } });
    // duplicates: two detections whose wrist and knuckles coincide are one hand; keep the more confident one
    if (dets.length > 1) { const pd = (a, b) => [0, 5, 9, 13, 17].reduce((s, j) => s + dI(a.raw[j * 3], a.raw[j * 3 + 1], b.raw[j * 3], b.raw[j * 3 + 1]), 0) / 5;
      dets = dets.filter((d, i) => !dets.some((e, k) => k !== i && pd(d, e) < DUP_DIST && (e.score > d.score || e.score === d.score && k < i)));
      if (dets.length < (res.landmarks || []).length) st.stats.dupDrop = (st.stats.dupDrop || 0) + (res.landmarks.length - dets.length) }
    for (const d of dets) d.parm = nearArm(PW, d.raw[0], d.raw[1]);
    // greedy match. With a live body, a hand's identity IS its arm (each arm has one hand): a detection that clearly sits at one
    // arm's pose wrist (d.parm) goes to that arm's track (live, held or lost), wherever the track was. That is how crossing arms
    // stay right: the pose follows the wrists through a crossing (checked on the owner's video), the hand tracker's own
    // continuity and handedness do not (the old filter blended one hand's track into the other's). Ambiguous detections (near
    // both wrists, the crossing point) match by predicted position. No body: predicted position + handedness vote.
    const wd = (d, a) => PW && PW[a] ? dI(d.raw[0], d.raw[1], PW[a][0], PW[a][1]) : 9;
    const pairs = []; dets.forEach((d, i) => st.tracks.forEach((t, j) => {
      const age = (now - t.seen) / 1000, pdt = Math.min(0.12, (now - t.lt) / 1000), px = t.wx + t.vx * pdt, py = t.wy + t.vy * pdt;
      let c = dI(d.raw[0], d.raw[1], px, py), gate = 0.3 + Math.min(0.35, age * 1.5);
      if (PW && t.arm) {
        if (d.parm && d.parm !== t.arm) { if (st.tracks.some(u => u.arm === d.parm)) return; c += 0.05; t.relabel = d.parm } // its arm has no track at all: a wrong first guess, fix the label
        else if (d.parm) { c = 0.05 * Math.min(c, 1); gate = 9 }
        else { const o = t.arm === 'L' ? 'R' : 'L'; c += 0.5 * Math.max(0, wd(d, t.arm) - wd(d, o)) } }
      else { const agree = t.hv * (d.handed === 'Left' ? 1 : -1); if (agree < 0) c += 0.06 * Math.min(1, -agree * 1.5) }
      if (c < gate) pairs.push([c, i, j]) }));
    pairs.sort((a, b) => a[0] - b[0]); const di = new Set(), tj = new Set(), match = new Map();
    for (const [, i, j] of pairs) if (!di.has(i) && !tj.has(j)) { di.add(i); tj.add(j); match.set(i, st.tracks[j]) }
    const used = [], taken = new Set();
    for (const [i, t] of match) { if (t.relabel && PW && dets[i].parm === t.relabel && t.arm !== t.relabel) { t.arm = t.hand.arm = t.relabel; st.stats.relabel = (st.stats.relabel || 0) + 1 } if (t.arm) taken.add(t.arm) }
    for (const t of st.tracks) t.relabel = null;
    dets.forEach((d, i) => { let t = match.get(i);
      if (!t) { // a new hand: the arm it sits at, else a free arm (handedness first); with a body and both arms taken it is an extra (false) hand
        let a = d.parm; const free = ['L', 'R'].filter(x => !taken.has(x));
        if (!a || taken.has(a)) a = free.length ? (free.includes(d.handed === 'Left' ? 'L' : 'R') ? (d.handed === 'Left' ? 'L' : 'R') : free[0]) : null;
        if (PW && !a) { st.stats.extraHand = (st.stats.extraHand || 0) + 1; return }
        const mv = new Set(match.values()), old = a && st.tracks.find(u => u.arm === a && !mv.has(u) && !used.includes(u)); // that arm's hand, lost or held: the same hand, keep its id
        if (old) { t = old; st.stats.reid = (st.stats.reid || 0) + 1; if (dI(d.raw[0], d.raw[1], t.hand.lm[0], t.hand.lm[1]) > 0.1) t.f.forEach(e => { e.x = null; e.dx = 0 }) }
        else { t = newTrack(d, now); t.arm = a; t.hand.arm = a } if (a) taken.add(a) }
      else if (now - t.seen > 250 && !t.hand.held || dI(d.raw[0], d.raw[1], t.wx + t.vx * 0.06, t.wy + t.vy * 0.06) > 0.18) { if (now - t.seen > 250) st.stats.reid = (st.stats.reid || 0) + 1; if (dI(d.raw[0], d.raw[1], t.hand.lm[0], t.hand.lm[1]) > 0.1) t.f.forEach(e => { e.x = null; e.dx = 0 }) } // found again somewhere else (after a loss, or its arm's hand seen elsewhere): start the filters there (the engine glides a jump)
      const dt = Math.min(0.2, (now - t.lt) / 1000); t.lt = t.seen = now; t.hand.held = false; t.hold = null; const lm = t.hand.lm;
      for (let k = 0; k < 63; k++) lm[k] = t.f[k].f(d.raw[k], dt);
      t.vx = t.f[0].dx; t.vy = t.f[1].dx; t.pwx = t.wx; t.pwy = t.wy; t.pwt = t.wt; t.wx = d.raw[0]; t.wy = d.raw[1]; t.wt = now; t.handed = d.handed;
      t.hv += ((d.handed === 'Left' ? 1 : -1) * Math.max(0.3, d.score) - t.hv) * 0.25; // handedness vote (+1 Left): one frame's label flickers, the vote does not
      if (d.gesture === t.cand) t.candN++; else { t.cand = d.gesture; t.candN = 1 }
      if (t.candN >= GESTURE_FRAMES) t.gesture = t.cand;
      const D = (a, b) => Math.hypot((lm[a * 3] - lm[b * 3]) * feed.aspect, lm[a * 3 + 1] - lm[b * 3 + 1], (lm[a * 3 + 2] - lm[b * 3 + 2]) * feed.aspect);
      const r = D(4, 8) / Math.max(1e-4, D(0, 9)), c = Math.min(1, Math.max(0, (PINCH.open - r) / (PINCH.open - PINCH.closed)));
      if (!t.pinchOn && c > PINCH.on) t.pinchOn = true; else if (t.pinchOn && c < PINCH.off) t.pinchOn = false;
      Object.assign(t.hand, { handed: d.handed, gesture: t.gesture, score: d.score, pinch: t.pinchOn ? Math.max(c, 0.75) : Math.min(c, 0.6) });
      if (LEAD > 0) { const vx = (t.f[0].dx + t.f[27].dx) / 2, vy = (t.f[1].dx + t.f[28].dx) / 2, ox = clampL(vx * LEAD), oy = clampL(vy * LEAD);
        t.lead = [ox, oy]; for (let j = 0; j < 21; j++) { lm[j * 3] += ox; lm[j * 3 + 1] += oy } } else t.lead = null;
      used.push(t) });
    assignArms(used, now, PW);
    for (const t of used) { t.good.set(t.hand.lm); if (t.lead) for (let j = 0; j < 21; j++) { t.good[j * 3] -= t.lead[0]; t.good[j * 3 + 1] -= t.lead[1] } t.anc = t.arm ? armAnchor(t.arm) : null }
    // a dropped hand whose pose wrist is still seen is held there: its last good landmarks move rigidly with the pose
    // wrist->knuckles frame. The wrist offset it had from the pose wrist when it was lost fades out (HELD_TAU), so it sits ON
    // the pose wrist instead of trailing it; no extra filtering (the filters are set to the held pose, so the return blends in).
    const held = [];
    for (const t of st.tracks) { if (used.includes(t)) continue;
      const a = t.arm && t.anc && now - t.seen < HAND_HOLD && !used.some(u => u.arm === t.arm) && !held.some(u => u.arm === t.arm) && armAnchor(t.arm);
      if (!a) { t.hold = null; continue }
      const g = t.good; if (!t.hold) { const ox = g[0] - t.anc.x, oy = g[1] - t.anc.y, PWs = poseWrists(); // fades from the last sighting
        if (Math.hypot(ox * A, oy) > Math.max(0.15, 1.2 * (PWs ? PWs.shW : 0.25))) { t.hold = null; continue } // it was nowhere near its wrist: do not drag it across
        t.hold = { t0: t.seen, ox, oy } }
      const fade = Math.exp(-(now - t.hold.t0) / 1000 / HELD_TAU), ox = t.hold.ox * fade, oy = t.hold.oy * fade;
      const da = a.ang - t.anc.ang, s = Math.min(1.4, Math.max(0.7, a.len / t.anc.len)), co = Math.cos(da) * s, si = Math.sin(da) * s;
      const dt = Math.min(0.2, (now - t.lt) / 1000); t.lt = now; const lm = t.hand.lm;
      for (let j = 0; j < 21; j++) { const k = j * 3, px = (g[k] - g[0]) * A, py = g[k + 1] - g[1], v = [a.x + ox + (co * px - si * py) / A, a.y + oy + si * px + co * py, g[k + 2] * s];
        for (let c = 0; c < 3; c++) { const e = t.f[k + c]; e.dx = dt > 0 && e.x !== null ? (v[c] - e.x) / dt : 0; e.x = v[c]; lm[k + c] = v[c] } }
      t.vx = t.f[0].dx; t.vy = t.f[1].dx; t.wx = lm[0]; t.wy = lm[1]; if (!t.hand.held) st.stats.handLost++; t.hand.held = true; st.stats.handHeldFrames++; held.push(t) }
    const live = used.concat(held);
    // a hand missed for a while keeps its track (not drawn) for LOST_KEEP ms: found again near its predicted place or at its
    // arm's wrist it keeps its id, filters and gesture. A lost track whose arm a live hand now has is dropped.
    st.tracks = live.concat(st.tracks.filter(t => !live.includes(t) && now - t.seen < LOST_KEEP && !(t.arm && live.some(u => u.arm === t.arm))));
    for (const t of st.tracks) if (!live.includes(t)) { t.vx *= 0.7; t.vy *= 0.7 } // a lost hand's predicted place stops drifting
    live.sort((a, b) => a.id - b.id);
    feed.hands = live.map(t => t.hand); feed.t = now / 1000; feed.source = 'camera' }

  // hand -> pose arm. arm 'L' = the arm of pose landmarks 15/17/19/21 (anatomical left = viewer's left in the mirrored
  // picture while facing the camera), 'R' = 16/18/20/22. A track's arm is decided when it is born (the wrist it sits at, else a
  // free arm, else handedness) and then never flips on its own: with a body the matching above sends each arm's hand to that
  // arm's track, so a label can only change to fix a wrong first guess (stats.relabel) or with the pose's own labels (flipArms).
  // Without a body: kept; a new hand takes its handedness vote's arm; two hands never share an arm (the older keeps it).
  function assignArms(ts, now, PW) { const other = a => a === 'L' ? 'R' : 'L';
    for (const t of ts) if (!t.arm) t.arm = nearArm(PW, t.wx, t.wy) || (t.hv > 0 ? 'L' : 'R');
    for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) { const p = ts[i], q = ts[j]; if (p.arm !== q.arm) continue;
      const lose = p.born <= q.born ? q : p; lose.arm = other(p.arm); st.stats.armClash = (st.stats.armClash || 0) + 1 }
    for (const t of ts) t.hand.arm = t.arm }
  // the pose's own labels jumped (face check un-swapped them): every hand's arm flips with them
  function flipArms() { for (const t of st.tracks) if (t.arm) { t.arm = t.arm === 'L' ? 'R' : 'L'; t.hand.arm = t.arm } }

  function draw() { if (!st.previewOn) return; const { cv, ctx } = ui(), v = st.video, W = cv.width, H = cv.height;
    ctx.save(); ctx.translate(W, 0); ctx.scale(-1, 1); ctx.drawImage(v, 0, 0, W, H); ctx.restore();
    ctx.lineCap = 'round';
    if (feed.body) { const L = feed.body.lm, V = feed.body.vis, X = j => L[j * 3] * W, Y = j => L[j * 3 + 1] * H;
      ctx.strokeStyle = '#ff9a3c'; ctx.lineWidth = 3; ctx.beginPath(); POSE_BONES.forEach(([a, b]) => { if (V[a] > 0.4 && V[b] > 0.4) { ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(b), Y(b)) } }); ctx.stroke();
      ctx.fillStyle = '#ffe0b0'; for (let j = 0; j < 33; j++) if (V[j] > 0.4) { ctx.beginPath(); ctx.arc(X(j), Y(j), 2.5, 0, 7); ctx.fill() } }
    if (st.cropBox && performance.now() - st.cropBox.t < 150) { const b = st.cropBox; ctx.strokeStyle = '#7dff7a'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H); ctx.setLineDash([]) }
    feed.hands.forEach(h => { const col = COLORS[(h.id - 1) % COLORS.length], L = h.lm, X = j => L[j * 3] * W, Y = j => L[j * 3 + 1] * H;
      ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.globalAlpha = h.held ? 0.45 : 1; ctx.beginPath(); BONES.forEach(([a, b]) => { ctx.moveTo(X(a), Y(a)); ctx.lineTo(X(b), Y(b)) }); ctx.stroke();
      ctx.fillStyle = '#fff'; for (let j = 0; j < 21; j++) { ctx.beginPath(); ctx.arc(X(j), Y(j), j % 4 === 0 ? 4 : 3, 0, 7); ctx.fill() }
      ctx.font = 'bold 20px system-ui'; ctx.fillStyle = col; ctx.strokeStyle = '#000'; ctx.lineWidth = 4;
      const label = `${h.handed[0]}${h.arm ? '>' + h.arm : ''}${h.held ? ' held' : ''} ${h.gesture}${h.pinch > 0.5 ? ' pinch' : ''}`, lx = Math.min(W - 10 - ctx.measureText(label).width, Math.max(6, X(0) - 40)), ly = Math.min(H - 8, Y(0) + 26);
      ctx.strokeText(label, lx, ly); ctx.fillText(label, lx, ly); ctx.globalAlpha = 1 });
    if (st.stLine !== st.stShown) { st.stShown = st.stLine; ui().st.innerHTML = st.stLine || '' } }

  // ---- zoomed re-acquisition ----
  // When a hand track was lost this frame (fast move, blur, small hand) but its pose wrist is seen, crop a square around the
  // predicted hand (pose wrist + knuckle direction), upscale it to CROP_PX and run a second recognizer (IMAGE mode, 1 hand) on it.
  // Hits are mapped back to full-frame coords and merged into the result before matching. Up to CROP_N (2) crops per frame. ?crop=0 off.
  const CROP_OFF = QS.get('crop') === '0', CROP_PX = 256;
  const CROP_N = +(QS.get('cropN') || 1); // crops per frame (alternating arms). cropN=2 tries both lost arms every frame: measured worse (costs ~5 fps)
  // cropBoxes: crop squares (video px) for arms whose hand is missing from res, best first. cropMerge: map a crop result back.
  function cropBoxes(res, VW, VH, now) {
    if (CROP_OFF || st.cropAuto === false || !st.rec2 || !feed.body || feed.body.held) return [];
    const A = feed.aspect, L = feed.body.lm, dets = res.landmarks || [];
    const near = (x, y) => dets.some(l => Math.hypot((1 - l[0].x - x) * A, l[0].y - y) < 0.12);
    const shW = Math.hypot((L[33] - L[36]) * A, L[34] - L[37]), out = [];
    // candidates: arms whose hand is not in the full-frame result and either a live/held track exists or the wrist is clearly seen
    for (const arm of ['L', 'R']) { const w = arm === 'L' ? 15 : 16; if (feed.body.vis[w] < 0.35) continue;
      const a = armAnchor(arm); if (!a) continue;
      const tr = st.tracks.find(t => t.arm === arm), recent = tr && now - tr.seen < HAND_HOLD;
      if (!recent && feed.body.vis[w] < 0.7) continue;
      // hand centre ~0.45 hand lengths past the wrist along the knuckle direction; pose wrist velocity leads it a little
      const hl = Math.max(0.08, (tr ? Math.hypot((tr.good[27] - tr.good[0]) * A, tr.good[28] - tr.good[1]) * 2.2 : 0), shW * 0.7);
      const cx = a.x + Math.cos(a.ang) * hl * 0.4 / A + body.vel[w * 3] * 0.03, cy = a.y + Math.sin(a.ang) * hl * 0.4 + body.vel[w * 3 + 1] * 0.03;
      if (near(cx, cy) || near(a.x, a.y)) continue;
      const pri = (recent ? 2 : 1) + (st.cropLast === arm ? -0.5 : 0); // alternate arms when only one crop fits
      const sz = Math.min(VH, Math.max(64, hl * 2.2 * VH));
      out.push({ arm, handed: tr ? tr.handed : arm === 'L' ? 'Left' : 'Right', pri, wx: a.x, wy: a.y, gate: Math.max(0.06, shW * 0.45), sz, sx: (1 - cx) * VW - sz / 2, sy: cy * VH - sz / 2 }) }
    out.sort((p, q) => q.pri - p.pri); if (out.length > CROP_N) out.length = CROP_N; if (out.length) st.cropLast = out[0].arm; return out }
  function cropMerge(res, b, r2, VW, VH, now) { st.stats.cropTries++;
    if (!r2 || !r2.landmarks || !r2.landmarks.length) return res;
    const A = feed.aspect, dets = res.landmarks || [], near = (x, y) => dets.some(l => Math.hypot((1 - l[0].x - x) * A, l[0].y - y) < 0.12);
    const l2 = r2.landmarks[0].map(p => ({ x: (b.sx + p.x * b.sz) / VW, y: (b.sy + p.y * b.sz) / VH, z: p.z * b.sz / VW }));
    if (near(1 - l2[0].x, l2[0].y)) return res;
    // the found wrist must sit near the pose wrist, else it is another hand / a false hit (gloves, faces)
    if (Math.hypot((1 - l2[0].x - b.wx) * A, l2[0].y - b.wy) > b.gate) { st.stats.cropRejects = (st.stats.cropRejects || 0) + 1; return res }
    st.stats.cropHits++;
    st.cropBox = { x: 1 - (b.sx + b.sz) / VW, y: b.sy / VH, w: b.sz / VW, h: b.sz / VH, t: now };
    return { landmarks: dets.concat([l2]), handedness: (res.handedness || []).concat([[{ categoryName: b.handed, score: ((r2.handedness[0] || [])[0] || {}).score || 0.5 }]]) /* crop handedness flips: keep the arm's */, gestures: (res.gestures || []).concat([(r2.gestures && r2.gestures[0]) || []]) } }
  function cropPass(res, v, now) { const VW = v.videoWidth, VH = v.videoHeight;
    for (const b of cropBoxes(res, VW, VH, now)) {
      const c = st.cropCv || (st.cropCv = Object.assign(document.createElement('canvas'), { width: CROP_PX, height: CROP_PX })), g = st.cropCtx || (st.cropCtx = c.getContext('2d'));
      g.fillStyle = '#000'; g.fillRect(0, 0, CROP_PX, CROP_PX); g.drawImage(v, b.sx, b.sy, b.sz, b.sz, 0, 0, CROP_PX, CROP_PX);
      const t0 = performance.now(); let r2; try { r2 = st.rec2.recognize(c) } catch (e) { console.error('HandTrack crop', e); break }
      st.stats.cropMs += (performance.now() - t0 - st.stats.cropMs) * 0.1; res = cropMerge(res, b, r2, VW, VH, now) }
    return res }

  // frame timestamps: requestVideoFrameCallback metadata.captureTime (camera capture, performance.now() clock) when sane, else
  // mediaTime mapped onto that clock, so filter dt and velocities follow the real frame spacing even when callbacks are late or
  // bunched. ?frameTs=0 uses callback arrival time (old behaviour).
  const FRAME_TS = QS.get('frameTs') !== '0', WORKER = QS.get('worker') === '1'; // worker: opt-in, measured fewer tracker fps (18-23 vs 27-30) in headless
  function frameTime(now, meta) { if (!FRAME_TS || !meta) return now;
    const c = meta.captureTime; if (c > 0 && c <= now + 1 && now - c < 250) return c;
    if (meta.mediaTime >= 0) { const m = meta.mediaTime * 1000; if (st.mtBase === undefined || Math.abs(st.mtBase + m - now) > 250) st.mtBase = now - m; return st.mtBase + m }
    return now }
  const ema = (k, ms) => { st.stats[k] += (ms - st.stats[k]) * 0.05; if (ms > 40) st.stats.slow = (st.stats.slow || 0) + 1 };
  function finish(hand, ts, v) {
    try { const t0 = performance.now(); process(hand || { landmarks: [] }, ts); st.stats.procMs = (st.stats.procMs || 0) + (performance.now() - t0 - (st.stats.procMs || 0)) * 0.05 } catch (e) { console.error('HandTrack', e) }
    for (const cb of st.cbs) try { cb(feed, ts, v) } catch (e) { console.error('HandTrack onFrame', e) }
    st.frames++; dg.procWin++; if (ts - st.fpsT > 1000) { st.fps = st.frames * 1000 / (ts - st.fpsT); st.frames = 0; st.fpsT = ts; st.camLabel = camInfo() }
    draw() }
  // worker mode: frame -> ImageBitmap -> worker (pose + hands) -> processPose/bodyOut -> crop boxes -> worker crops -> process.
  // One frame in flight; a camera frame that arrives while the worker is busy is skipped (st.stats.wkSkip), never queued.
  function wkFrame(v, ts) { if (st.wkBusy) { st.stats.wkSkip = (st.stats.wkSkip || 0) + 1; return }
    st.wkBusy = true; const every = QS.has('poseEvery') ? POSE_EVERY : 1, runPose = !!st.pose && ++st.poseN % every === 0, t0 = performance.now();
    st.wkJob = { ts, v, VW: v.videoWidth, VH: v.videoHeight, t0 };
    createImageBitmap(v).then(bm => { st.stats.bmMs = (st.stats.bmMs || 0) + (performance.now() - t0 - (st.stats.bmMs || 0)) * 0.05; st.wk.postMessage({ type: 'frame', ts, bm, runPose }, [bm]) },
      e => { console.error('HandTrack bitmap', e); st.wkBusy = false }) }
  function wkMsg(e) { const m = e.data, J = st.wkJob; if (m.type === "err") { console.error("HandTrack worker", m.error); st.stats.wkErr = m.error; if (J) { st.wkBusy = false; st.wkJob = null } return }
    if (!J || m.ts !== J.ts) return;
    if (m.type === 'res') {
      if (m.pose) { ema('poseMs', m.poseMs); try { processPose(m.pose, J.ts) } catch (err) { console.error('HandTrack pose', err) } }
      ema('handMs', m.handMs); bodyOut(J.ts);
      const boxes = m.hand ? cropBoxes(m.hand, J.VW, J.VH, J.ts) : [];
      if (boxes.length) { J.hand = m.hand; J.boxes = boxes; st.wk.postMessage({ type: 'crop', ts: J.ts, boxes: boxes.map(b => ({ sx: b.sx, sy: b.sy, sz: b.sz })) }); return }
      done(m.hand) }
    else if (m.type === 'crop') { let res = J.hand; st.stats.cropMs += (m.ms - st.stats.cropMs) * 0.1;
      J.boxes.forEach((b, i) => { res = cropMerge(res, b, m.r[i], J.VW, J.VH, J.ts) }); done(res) }
    function done(hand) { st.wkBusy = false; st.wkJob = null; st.stats.wkLatMs = (st.stats.wkLatMs || 0) + (performance.now() - J.t0 - (st.stats.wkLatMs || 0)) * 0.05; finish(hand, J.ts, J.v) } }
  async function startWorker() {
    const wk = new Worker(new URL('tracker-worker.js', SELF).href);
    const r = await new Promise(res => { const to = setTimeout(() => res({ type: 'fail', error: 'timeout' }), 30000);
      wk.onmessage = e => { if (e.data.type === 'ready' || e.data.type === 'fail') { clearTimeout(to); res(e.data) } };
      wk.onerror = e => { clearTimeout(to); res({ type: 'fail', error: e.message || 'worker error' }) };
      wk.postMessage({ type: 'init', base: BASE, poseModel: POSE_MODEL, poseConf: POSE_CONF, handTrk: HAND_TRK, pose: !POSE_OFF, crop: !CROP_OFF, delegate: QS.get('wkDelegate') || 'GPU' }) });
    if (r.type !== 'ready') { wk.terminate(); throw new Error(r.error) }
    wk.onmessage = wkMsg; wk.onerror = e => console.error('HandTrack worker', e.message);
    st.wk = wk; st.rec = 'worker'; st.pose = r.pose ? 'worker' : null; st.rec2 = r.crop ? 'worker' : null; st.delegate = r.delegate + ' worker' }
  function frame(rafNow, meta) { if (!st.running) return; const v = st.video, tIn = performance.now();
    camWin(tIn, meta);
    if (v.readyState >= 2 && v.videoWidth) {
      if (BURN) { if (BURN_FOR && tIn - st.runT > BURN_FOR) { BURN = 0; console.info('HandTrack burn off') } else burn(BURN) } // ?burn=ms test load: wastes main-thread time on every camera frame
      if (cvAspect !== v.videoWidth / v.videoHeight) { cvAspect = v.videoWidth / v.videoHeight; const cv = ui().cv; cv.height = Math.round(cv.width / cvAspect) }
      feed.aspect = cvAspect;
      let ts = frameTime(performance.now(), meta); if (ts <= st.lastTs) ts = st.lastTs + 0.01; st.lastTs = ts;
      if (st.wk) wkFrame(v, ts); else {
      // pose first: hands are associated with (and held on) the pose wrists of this frame
      // adaptive: at 50+ fps camera, if pose + hands no longer fit a frame, pose runs every 2nd frame (extrapolated between)
      const every = QS.has('poseEvery') ? POSE_EVERY : st.poseEveryAuto || ((dg.camFps || st.camFps) >= 50 && st.stats.poseMs + st.stats.handMs > 13 ? 2 : 1);
      if (st.pose && ++st.poseN % every === 0) try { const t0 = performance.now(); processPose(st.pose.detectForVideo(v, ts), ts); ema('poseMs', performance.now() - t0) } catch (e) { console.error('HandTrack pose', e) }
      bodyOut(ts);
      let hand = null; try { const t0 = performance.now(); hand = st.rec.recognizeForVideo(v, ts); const t1 = performance.now(); ema('handMs', t1 - t0);
        hand = cropPass(hand, v, ts); st.stats.cropFrameMs += (performance.now() - t1 - st.stats.cropFrameMs) * 0.05 } catch (e) { console.error('HandTrack', e) }
      finish(hand, ts, v) } }
    st.stats.trkMs += (performance.now() - tIn - st.stats.trkMs) * 0.05;
    if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(frame); else requestAnimationFrame(frame) }
  let cvAspect = 0;

  // ---- sharp mode (less motion blur) ----
  // Asks the camera for a short manual exposure (~1/250 s) and 60 fps, only if getCapabilities() says it can. Default off
  // (?sharp=1 or HandTrack.setSharp(true)): a short exposure darkens the picture in a dim room, which can hurt detection more
  // than blur does. Chrome on Windows reports exposureTime in 100 us units (40 = 4 ms). Off restores continuous auto exposure.
  const SHARP_EXP = +(QS.get('sharpExp') || 40);
  function camInfo() { const t = st.stream && st.stream.getVideoTracks()[0]; if (!t) return '';
    const s = t.getSettings ? t.getSettings() : {}; return `${s.width}x${s.height}@${s.frameRate ? Math.round(s.frameRate) : '?'}${s.exposureMode ? ' exp ' + s.exposureMode + (s.exposureTime ? ' ' + s.exposureTime : '') : ''}` }
  async function setSharp(on) { const t = st.stream && st.stream.getVideoTracks()[0]; st.sharpWanted = !!on;
    if (!t || !t.getCapabilities) { st.sharp = 'no track'; return st.sharp }
    const c = t.getCapabilities(), modes = c.exposureMode || [];
    try {
      if (on) { if (!modes.includes('manual') || !c.exposureTime) { st.sharp = 'unsupported'; return st.sharp }
        const et = Math.min(c.exposureTime.max, Math.max(c.exposureTime.min, SHARP_EXP)), adv = { exposureMode: 'manual', exposureTime: et };
        const fr = c.frameRate && c.frameRate.max >= 60 ? { frameRate: 60 } : {};
        await t.applyConstraints(Object.assign({}, fr, { advanced: [adv] })); st.sharp = 'on' }
      else { if (modes.includes('continuous')) await t.applyConstraints({ advanced: [{ exposureMode: 'continuous' }] }); st.sharp = 'off' }
    } catch (e) { console.warn('HandTrack sharp', e); st.sharp = 'failed' }
    const s = t.getSettings(); st.camFps = s.frameRate || st.camFps; console.info('HandTrack sharp', st.sharp, camInfo()); return st.sharp }

  // ---- diagnostics, auto performance mode, camera fps fix ----
  // Once a second (camWin): camera fps MEASURED (MediaStreamTrack.stats.totalFrames when the browser has it, else rVFC
  // presentedFrames), tracker fps (frames processed), ratio = processed / camera frames, frames skipped (presentedFrames gaps),
  // draw fps (the page's own counter, else rAF rate), light = mean luma of the picture 0..255 (every 2 s). Shown in the preview.
  // Auto mode (?auto=0 off): camera >= 12 fps but the tracker processes < 0.8 of its frames for 2 s running -> one cost step
  //   down, in order: face every 3rd frame, face every 4th, crop pass off, pose heavy -> full, full -> lite, pose on every 2nd
  //   frame (extrapolated between; hands stay on every frame) (knobs pinned by the
  //   URL are skipped). One step back up after `hold` s (8; doubled when a step-down follows a step-up within 15 s; max 120) at
  //   ratio >= 0.9. Windows holding a freeze > 300 ms (warm-up) are not counted. Every step is logged with the numbers before and ~2 s after (HandTrack.auto.log, console 'HandTrack auto').
  //   HandTrack.load 0..1: 0 = keeping up with everything on; 0.8 * share of steps taken (+0.2 while still dropping frames);
  //   1 = every step taken and still dropping frames (the renderer should get cheaper).
  // Camera fix (?camfix=0 off): camera <= 20 fps for 3 s -> ask 848x480 (16:9) / 640x480 at >= 30 fps; if still low and the
  //   camera has manual exposure, cap it (exposureTime 300 then 200, 100 us units = 30 / 20 ms) and boost brightness. Each step
  //   gets 3 s; if none helps everything is reverted and the preview asks for more light.
  // Test load: ?burn=ms wastes that much main-thread time on every camera frame (?burnFor=s: only for the first s seconds),
  // ?burnRaf=ms on every animation frame.
  const AUTO = QS.get('auto') !== '0', CAMFIX = QS.get('camfix') !== '0', CF_FORCE = QS.get('camfixForce') === '1', BURN_RAF = +(QS.get('burnRaf') || 0), BURN_FOR = +(QS.get('burnFor') || 0) * 1000;
  let BURN = +(QS.get('burn') || 0); // ?burnFor=s: the burn stops that many seconds after the camera starts (tests the step back up)
  function burn(ms) { const e = performance.now() + ms; while (performance.now() < e); }
  const dg = st.dg = { camFps: 0, trkFps: 0, ratio: 1, rafFps: 0, drawFps: 0, skip: 0, skipWin: 0, skipFps: 0, pf: -1, pfWin: -1, procWin: 0, winT: 0, rafN: 0, totWin: -1, luma: -1, lumaT: 0, src: '' };
  st.load = 0; st.faceEvery = null; st.poseName = QS.get('poseModel') || 'full'; st.poseStart = st.poseName; // must match POSE_MODEL's default st.poseCache = {};
  const vt = () => st.stream && st.stream.getVideoTracks()[0];
  const camTotal = () => { const t = vt(); let s = null; try { s = t && t.stats } catch (e) { } return s && s.totalFrames > 0 ? s.totalFrames : -1 };
  function luma() { const v = st.video; if (!v || v.readyState < 2) return -1;
    const c = st.lumCv || (st.lumCv = Object.assign(document.createElement('canvas'), { width: 32, height: 18 })), g = st.lumCtx || (st.lumCtx = c.getContext('2d', { willReadFrequently: true }));
    g.drawImage(v, 0, 0, 32, 18); const d = g.getImageData(0, 0, 32, 18).data; let s = 0;
    for (let i = 0; i < d.length; i += 4) s += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; return Math.round(s / (d.length / 4)) }
  function camWin(now, meta) {
    if (dg.lastCb) dg.maxGap = Math.max(dg.maxGap || 0, now - dg.lastCb); dg.lastCb = now;
    if (meta && meta.presentedFrames > 0) { if (dg.pf >= 0 && meta.presentedFrames > dg.pf + 1) dg.skip += meta.presentedFrames - dg.pf - 1; dg.pf = meta.presentedFrames }
    if (!dg.winT) { dg.winT = now; dg.pfWin = dg.pf; dg.procWin = 0; dg.totWin = camTotal(); dg.rafN = 0; dg.skipWin = dg.skip; return }
    const el = now - dg.winT; if (el < 1000) return;
    const tot = camTotal(), k = 1000 / el;
    if (tot > 0 && dg.totWin > 0) { dg.camFps = (tot - dg.totWin) * k; dg.src = 'stats' }
    else if (dg.pf >= 0 && dg.pfWin >= 0) { dg.camFps = (dg.pf - dg.pfWin) * k; dg.src = 'rvfc' } else { dg.camFps = st.camFps || 0; dg.src = 'settings' }
    dg.trkFps = dg.procWin * k; dg.ratio = dg.camFps > 0 ? Math.min(1, dg.trkFps / dg.camFps) : 1; dg.rafFps = dg.rafN * k; dg.skipFps = (dg.skip - dg.skipWin) * k;
    const inf = document.getElementById('info'), m = inf && /(\d+) frames a second/.exec(inf.textContent); dg.drawFps = m ? +m[1] : dg.rafFps;
    dg.stall = (dg.maxGap || 0) > 300; dg.gapMs = Math.round(dg.maxGap || 0); dg.maxGap = 0; // a one-off freeze (shader / model warm-up), not steady overload
    dg.winT = now; dg.pfWin = dg.pf; dg.procWin = 0; dg.totWin = tot; dg.rafN = 0; dg.skipWin = dg.skip;
    if (now - dg.lumaT > 2000) { dg.lumaT = now; try { dg.luma = luma() } catch (e) { dg.luma = -1 } }
    try { autoTick(now) } catch (e) { console.error('HandTrack auto', e) }
    try { camFixTick(now) } catch (e) { console.error('HandTrack camfix', e) }
    (dg.hist || (dg.hist = [])).push([+((now - (st.runT || 0)) / 1000).toFixed(1), Math.round(dg.camFps), Math.round(dg.trkFps), Math.round(st.stats.trkMs), A.steps.length, dg.stall ? 1 : 0]); if (dg.hist.length > 150) dg.hist.shift();
    statusLine() }
  function rafLoop() { if (!st.running) { st.rafOn = false; return } dg.rafN++; if (BURN_RAF) burn(BURN_RAF); requestAnimationFrame(rafLoop) }

  const faceMs = () => window.HeadTrack && HeadTrack.running ? +(HeadTrack.ms || 0).toFixed(1) : 0;
  const snapPerf = () => ({ cam: +dg.camFps.toFixed(1), trk: +dg.trkFps.toFixed(1), ratio: +dg.ratio.toFixed(2), trkMs: +st.stats.trkMs.toFixed(1), poseMs: +st.stats.poseMs.toFixed(1), handMs: +st.stats.handMs.toFixed(1), cropMs: +st.stats.cropFrameMs.toFixed(1), faceMs: faceMs(), faceEvery: window.HeadTrack ? HeadTrack.every : 0, draw: Math.round(dg.drawFps), skipPerS: +dg.skipFps.toFixed(1) });
  const pinFace = () => QS.has('headEvery') || !window.HeadTrack, pinPose = () => QS.has('poseModel') || POSE_OFF || !!st.wk || !st.pose;
  const STEPS = [
    { name: 'face every 3rd', pin: pinFace, on: () => { st.faceEvery = 3 }, off: () => { st.faceEvery = null } },
    { name: 'face every 4th', pin: pinFace, on: () => { st.faceEvery = 4 }, off: () => { st.faceEvery = 3 } },
    { name: 'crop off', pin: () => CROP_OFF || !!st.wk, on: () => { st.cropAuto = false }, off: () => { st.cropAuto = true } },
    { name: 'pose full', pin: () => pinPose() || st.poseStart !== 'heavy', on: () => switchPose('full'), off: () => switchPose('heavy') },
    { name: 'pose lite', pin: pinPose, on: () => switchPose('lite'), off: () => switchPose('full') },
    { name: 'pose every 2nd', pin: () => QS.has('poseEvery') || POSE_OFF || !!st.wk || !st.pose, on: () => { st.poseEveryAuto = 2 }, off: () => { st.poseEveryAuto = 0 } }];
  const A = st.auto = { on: AUTO, steps: [], bad: 0, good: 0, hold: 8, lastUp: -1e9, log: [], busy: false, maxed: false, pend: null, pendT: 0 };
  function autoStep(dir, now) { let i;
    if (dir < 0) { const last = A.steps.length ? A.steps[A.steps.length - 1] : -1; i = STEPS.findIndex((s, j) => j > last && !s.pin()); if (i < 0) { A.maxed = true; return false } A.steps.push(i); STEPS[i].on() }
    else { if (!A.steps.length) return false; i = A.steps.pop(); STEPS[i].off(); A.maxed = false }
    const e = { t: +((now - (st.runT || 0)) / 1000).toFixed(1), step: (dir < 0 ? 'down: ' : 'up: undo ') + STEPS[i].name, level: A.steps.length, before: snapPerf(), after: null };
    if (A.pend && !A.pend.after) A.pend.after = 'superseded'; A.log.push(e); if (A.log.length > 40) A.log.shift(); A.pend = e; A.pendT = now;
    console.info('HandTrack auto ' + e.step + ' before ' + JSON.stringify(e.before)); return true }
  function autoTick(now) {
    if (A.pend && !A.busy && now - A.pendT > 1900) { A.pend.after = snapPerf(); console.info('HandTrack auto ' + A.pend.step + ' after ' + JSON.stringify(A.pend.after)); A.pend = null }
    const bad = dg.camFps >= 12 && dg.ratio < 0.8, n = STEPS.filter(s => !s.pin()).length || 1;
    st.load = +Math.min(1, 0.8 * A.steps.length / n + (bad ? 0.2 : 0)).toFixed(2);
    if (!AUTO || A.busy || st.wk || !st.running || now - st.runT < 6000 || dg.stall || CF.busy || (CF.t && now - CF.t < 4000)) return; // not right after a camera change
    A.bad = bad ? A.bad + 1 : 0; A.good = dg.ratio >= 0.9 ? A.good + 1 : 0;
    if (A.bad >= 2) { A.bad = A.good = 0; if (autoStep(-1, now) && now - A.lastUp < 15000) A.hold = Math.min(120, A.hold * 2) }
    else if (A.good >= A.hold && A.steps.length) { A.good = 0; A.lastUp = now; autoStep(1, now) } }
  async function switchPose(m) { if (!st.pose || st.poseName === m) return; A.busy = true;
    try { st.poseCache[st.poseName] = st.pose; const p = st.poseCache[m] || (st.poseCache[m] = await makePose(m)); st.pose = p; st.poseName = m; console.info('HandTrack auto: pose model ' + m) }
    catch (e) { console.warn('HandTrack: pose switch failed', e) }
    finally { A.busy = false; A.bad = A.good = 0; dg.winT = 0; if (A.pend) A.pendT = performance.now() } }

  const CF = st.cf = { state: CAMFIX ? 'idle' : 'off', low: 0, t: 0, log: [], orig: null, busy: false };
  async function cfApply(c, what) { const t = vt(); if (!t || !t.applyConstraints) return false;
    try { await t.applyConstraints(c); const e = { what, ok: true, cam: camInfo() }; CF.log.push(e); console.info('HandTrack camera fix', what, e.cam); return true }
    catch (e) { CF.log.push({ what, ok: false, err: e.name + (e.constraint ? ' ' + e.constraint : '') }); console.info('HandTrack camera fix', what, 'refused', e.name, e.constraint || ''); return false } }
  function relock() { const t = vt(); if (t) st.camFps = t.getSettings().frameRate || st.camFps; st.tracks = []; feed.hands = []; body.swapped = false; body.f = null; body.lt = -1; body.out = null; body.confirm = 0; feed.body = null; dg.winT = 0 }
  function boost(c) { if (!c.brightness || !(c.brightness.max > c.brightness.min)) { CF.log.push({ what: 'no brightness control', ok: false }); return Promise.resolve(false) }
    const b = c.brightness, st_ = b.step || 1, v = Math.round((b.min + 0.75 * (b.max - b.min)) / st_) * st_; return cfApply({ advanced: [{ brightness: v }] }, 'brightness ' + v) }
  function camFixTick(now) {
    if (!CAMFIX || !st.stream || CF.busy) return; const low = dg.camFps > 0 && dg.camFps <= 20 || CF_FORCE; // ?camfixForce=1: test, acts as if the camera were slow
    CF.low = low ? CF.low + 1 : 0;
    if (CF.state === 'idle') { if (CF.low >= 3 && now - st.runT > 4000) cfNext(now, 'res'); return }
    if (CF.state === 'ok' || CF.state === 'failed' || now - CF.t < 3000) return;
    if (!low) { CF.state = 'ok'; CF.log.push({ what: 'camera now ' + Math.round(dg.camFps) + ' fps', ok: true }); return }
    cfNext(now, CF.state === 'res' ? 'exp1' : CF.state === 'exp1' ? 'exp2' : 'revert') }
  async function cfNext(now, step) { const t = vt(); if (!t) return; CF.busy = true; CF.t = now; CF.state = step;
    const c = t.getCapabilities ? t.getCapabilities() : {}, s = t.getSettings();
    try {
      if (step === 'res') { CF.orig = { width: s.width, height: s.height, frameRate: s.frameRate, exposureMode: s.exposureMode, exposureTime: s.exposureTime, brightness: s.brightness };
        CF.log.push({ what: 'camera ' + Math.round(dg.camFps) + ' fps at ' + camInfo() + ': trying faster settings', ok: true, before: snapPerf(), light: dg.luma });
        let ok = false; for (const [w, h] of (s.width / s.height > 1.5 ? [[848, 480]] : []).concat([[640, 480]]))
          if (ok = await cfApply({ width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 60, min: 30 } }, `${w}x${h} at >= 30 fps`)) break;
        if (!ok) ok = await cfApply({ width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 60 } }, '640x480 at up to 60 fps');
        if (ok) relock() }
      else if (step === 'exp1' || step === 'exp2') {
        if (!(c.exposureMode || []).includes('manual') || !c.exposureTime) {
          // no manual exposure: many webcams still take exposure compensation, which lets auto exposure pick shorter (faster) exposures
          const ec = c.exposureCompensation; if (ec && ec.max > ec.min) { if (CF.orig && CF.orig.ec === undefined) CF.orig.ec = s.exposureCompensation; const v = step === 'exp1' ? ec.min + (ec.max - ec.min) * .3 : ec.min;
            await cfApply({ advanced: [{ exposureMode: 'continuous', exposureCompensation: v }] }, 'exposure compensation ' + (+v).toFixed(2)); await boost(c); dg.winT = 0; CF.busy = false; return }
          CF.log.push({ what: 'no manual exposure or exposure compensation on this camera', ok: false }); CF.busy = false; return cfNext(now, 'revert') }
        const et = Math.min(c.exposureTime.max, Math.max(c.exposureTime.min, step === 'exp1' ? 300 : 200));
        await cfApply({ advanced: [{ exposureMode: 'manual', exposureTime: et }] }, 'exposure ' + et + ' (x100 us)'); await boost(c); dg.winT = 0 }
      else { const o = CF.orig || {};
        await cfApply({ width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } }, 'back to 1280x720');
        if ((c.exposureMode || []).includes('continuous') && o.exposureMode !== 'manual') await cfApply({ advanced: [{ exposureMode: 'continuous' }] }, 'auto exposure back');
        if (o.ec != null && c.exposureCompensation) await cfApply({ advanced: [{ exposureCompensation: o.ec }] }, 'exposure compensation back');
        if (o.brightness != null && c.brightness && t.getSettings().brightness !== o.brightness) await cfApply({ advanced: [{ brightness: o.brightness }] }, 'brightness back');
        relock(); CF.state = 'failed' }
    } catch (e) { console.warn('HandTrack camera fix', e); CF.state = 'failed' }
    finally { CF.busy = false } }

  function statusLine() { const s = st.stats, cam = dg.camFps, r = Math.round, dim = cam > 0 && cam <= 20, busy = cam >= 12 && dg.ratio < 0.8;
    const fe = window.HeadTrack && HeadTrack.running ? HeadTrack.every : 0, crop = !CROP_OFF && st.cropAuto !== false && st.rec2;
    const L = [`camera ${r(cam)} fps${dim ? ' <b>(dim light?)</b>' : ''} · tracker ${r(dg.trkFps)}${busy ? ` <b>(busy: misses ${r((1 - dg.ratio) * 100)}%)</b>` : ''}${st.pose ? ` · pose ${r(s.poseMs)} ms` : ''}`,
      `hands ${r(s.handMs)}${crop ? ' · crop ' + r(s.cropFrameMs) : ''}${fe ? ` · face ${r(faceMs())}/${fe}` : ''} ms · draw ${r(dg.drawFps)} · light ${dg.luma >= 0 ? dg.luma : '?'}`];
    if (A.steps.length || A.maxed) L.push(`<i>auto ${A.steps.length}/${STEPS.filter(s => !s.pin()).length}: ${A.steps.length ? STEPS[A.steps[A.steps.length - 1]].name : '-'}${A.maxed ? ' (max)' : ''} · load ${st.load}</i>`);
    if (CF.state !== 'idle' && CF.state !== 'off') L.push(`<i>camera fix: ${CF.state === 'ok' ? 'on' : CF.state === 'failed' ? 'no faster mode' : 'trying ' + CF.state}</i>`);
    if (dim) L.push(CF.state === 'res' || CF.state === 'exp1' || CF.state === 'exp2' || (CF.state === 'idle' && CAMFIX) ? `<b>Camera gives ${r(cam)} fps: trying faster settings...</b>` : `<b>Camera is giving ${r(cam)} fps: more light in the room will make tracking smoother</b>`);
    L.push(`<span style="opacity:.6">${st.camLabel || camInfo()} ${st.delegate || ''} ${st.poseName}${dg.skipFps >= 1 ? ' · skip ' + r(dg.skipFps) + '/s' : ''}</span>`);
    st.stLine = L.join('<br>'); if (!st.previewOn) return; if (st.stLine !== st.stShown) { st.stShown = st.stLine; ui().st.innerHTML = st.stLine } }
  let gpuName;
  function diagInfo() { const t = vt(); let caps = {}, set = {};
    try { set = t ? t.getSettings() : {}; const c = t && t.getCapabilities ? t.getCapabilities() : {};
      for (const k of ['width', 'height', 'frameRate', 'exposureMode', 'exposureTime', 'exposureCompensation', 'brightness', 'iso', 'whiteBalanceMode']) if (c[k] !== undefined) caps[k] = c[k] } catch (e) { }
    if (gpuName === undefined) try { const g = document.createElement('canvas').getContext('webgl'), x = g && g.getExtension('WEBGL_debug_renderer_info'); gpuName = x ? g.getParameter(x.UNMASKED_RENDERER_WEBGL) : ''; const l = g && g.getExtension('WEBGL_lose_context'); if (l) l.loseContext() } catch (e) { gpuName = '' }
    const pick = {}; for (const k of ['width', 'height', 'frameRate', 'exposureMode', 'exposureTime', 'exposureCompensation', 'brightness', 'resizeMode']) if (set[k] !== undefined) pick[k] = set[k];
    return { camera: pick, caps, camFpsSource: dg.src, delegate: st.delegate || '', poseModel: st.poseName, auto: AUTO, camfix: CAMFIX, burn: BURN, burnRaf: BURN_RAF, worker: !!st.wk,
      cores: navigator.hardwareConcurrency || 0, gpu: gpuName, ua: navigator.userAgent, perf: snapPerf(), light: dg.luma, history: '[s, camera fps, tracker fps, tracker ms, auto level, freeze] per second', hist: (dg.hist || []).slice(-60), autoLog: A.log.slice(), camFix: { state: CF.state, log: CF.log.slice() } } }
  // compact per-frame numbers for the recorder: c camera fps, t tracker fps, q ratio, p/h/k/f pose/hands/crop/face ms, fe face every,
  // tm tracker ms per frame, d draw fps, s frames skipped (total), l auto level, ld load, lu light, pm pose model
  function perfSnap() { const s = st.stats; return { c: +dg.camFps.toFixed(1), t: +dg.trkFps.toFixed(1), q: +dg.ratio.toFixed(2), p: +s.poseMs.toFixed(1), h: +s.handMs.toFixed(1), k: +s.cropFrameMs.toFixed(1), f: faceMs(), fe: window.HeadTrack ? HeadTrack.every : 0, tm: +s.trkMs.toFixed(1), d: Math.round(dg.drawFps), s: dg.skip, l: A.steps.length, ld: st.load, lu: dg.luma, pm: st.poseName } }

  async function start() { if (st.running || st.starting) return; st.starting = true; ui();
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw Object.assign(new Error('no camera API (needs https or localhost)'), { name: 'NotSupported' });
      status('starting camera...');
      st.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } } });
      const v = st.video = st.video || Object.assign(document.createElement('video'), { muted: true, playsInline: true, autoplay: true });
      v.srcObject = st.stream; await v.play();
      { const s = (st.stream.getVideoTracks()[0] || { getSettings: () => ({}) }).getSettings(); st.camFps = s.frameRate || 0; console.info('HandTrack camera', s.width + 'x' + s.height, (s.frameRate || '?') + ' fps') }
      if (QS.get('sharp') === '1' || st.sharpWanted) await setSharp(true);
      if (WORKER && !st.rec && typeof Worker === 'function' && typeof createImageBitmap === 'function') { status('loading models (worker)...');
        try { await startWorker() } catch (e) { console.warn('HandTrack: worker failed, inference on the main thread', e) } }
      status('loading hand model...'); st.rec = st.rec || await makeRecognizer();
      if (!POSE_OFF && !st.pose) { status('loading body model...'); try { st.pose = await makePose() } catch (e) { console.warn('HandTrack: no body tracking', e) } }
      st.poseN = 0;
      if (!CROP_OFF && !st.rec2) makeRecognizer('IMAGE', 1).then(r => { st.rec2 = r }, e => console.warn('HandTrack: no crop recognizer', e));
      status(''); st.running = true; st.fpsT = st.runT = performance.now(); st.frames = 0; dg.winT = 0; dg.pf = -1; togglePreview(st.previewOn); frame();
      if (!st.rafOn) { st.rafOn = true; requestAnimationFrame(rafLoop) }
    } catch (e) { console.warn('HandTrack start failed', e); stop();
      status(e.name === 'NotAllowedError' ? 'camera permission denied' : e.name === 'NotFoundError' ? 'no camera found' : 'camera unavailable: ' + (e.message || e.name)) }
    finally { st.starting = false } }
  function stop() { st.running = false; st.wkBusy = false; st.wkJob = null; if (st.stream) st.stream.getTracks().forEach(t => t.stop()); st.stream = null; st.tracks = []; feed.hands = []; st.fps = 0; feed.body = null; body.f = null; body.lt = -1; body.out = null; body.confirm = 0; body.swapped = false; body.offOk.fill(0) }

  window.HandTrack = { _core: { process, st, body, assignArms }, start, stop, togglePreview, setSharp, get sharp() { return st.sharp || 'off' }, get camera() { return camInfo() }, resetBody() { body.swapped = false; body.f = null; body.lt = -1; body.out = null; body.confirm = 0; st.tracks.forEach(t => { t.arm = null }) }, get running() { return st.running }, get fps() { return st.fps }, get load() { return st.load }, get faceEvery() { return AUTO ? st.faceEvery || 2 : null }, get autoOn() { return AUTO }, get auto() { return { steps: A.steps.map(i => STEPS[i].name), maxed: A.maxed, hold: A.hold, log: A.log } }, get camFix() { return { state: CF.state, log: CF.log } }, get diag() { return Object.assign({ perf: snapPerf() }, { camFps: dg.camFps, trkFps: dg.trkFps, ratio: dg.ratio, drawFps: dg.drawFps, skipped: dg.skip, light: dg.luma, src: dg.src }) }, diagInfo, perfSnap, get statusText() { return (st.stLine || '').replace(/<br>/g, ' | ').replace(/<[^>]+>/g, '') }, get delegate() { return st.delegate }, get camFps() { return st.camFps }, get bodyFps() { return body.fps }, get status() { return st.statusMsg },
    get video() { return st.video }, get stream() { return st.stream }, get stats() { return st.stats },
    onFrame(cb) { st.cbs.push(cb); return () => { st.cbs = st.cbs.filter(c => c !== cb) } } };
  const go = () => { ui(); togglePreview(st.previewOn); if (new URLSearchParams(location.search).get('cam') === '1') start() };
  if (document.body) go(); else addEventListener('DOMContentLoaded', go);
})();
