// Head tracker -> window.HandFeed.head (see handbots contract v2). Plain script, load after track.js.
// MediaPipe Tasks Vision FaceLandmarker (vendor/models/face_landmarker.task, global `Vision`), numFaces 1,
// facial transformation matrix + blendshapes, run on the same camera <video> as track.js.
// HandFeed.head = { yaw, pitch, roll (rad), mouth, blinkL, blinkR (0..1), conf 0..1, t (s) } | null
//   yaw > 0: face turns toward the viewer's RIGHT in the MIRRORED preview; pitch > 0: looking up;
//   roll > 0: head tilts clockwise as seen in the mirrored preview. blinkL/blinkR are the viewer's left/right eye in the mirror.
// Cost control: face runs every HEAD_EVERY-th video frame (?headEvery=N, default 2; ?head=0 off). With track.js auto mode on
// (default) it follows HandTrack.faceEvery (2, 3 or 4); with ?auto=0 it backs off to 3 if the hand loop drops below ~24 fps. Between face frames angles are extrapolated with the filtered velocity.
// Dropouts: values are held (velocity decays) for 0.5 s at full conf, then conf decays to 0 over 1 s; angles keep their last value.
// Overlay: a small arrow from the nose drawn on its own canvas layered over track.js's preview (?headAxis=0 off).
(() => {
  const SELF = (document.currentScript && document.currentScript.src) || location.href;
  const BASE = new URL('vendor/', SELF).href;
  const QS = new URLSearchParams(location.search);
  if (QS.get('head') === '0') return;
  let EVERY = Math.max(1, +(QS.get('headEvery') || 2));
  const HOLD = 0.5, FADE = 1.0;
  const feed = window.HandFeed = window.HandFeed || { hands: [], t: 0, aspect: 4 / 3, source: 'camera' };

  // ---- find the camera video track.js uses ----
  let video = null;
  const desc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'srcObject');
  if (desc && desc.set) Object.defineProperty(HTMLMediaElement.prototype, 'srcObject', { configurable: true, get() { return desc.get.call(this) },
    set(s) { desc.set.call(this, s); if (s && this instanceof HTMLVideoElement && s.getVideoTracks && s.getVideoTracks().length) attach(this) } });
  const findVideo = () => (window.HandTrack && HandTrack.video) || [...document.querySelectorAll('video')].find(v => v.srcObject);

  // ---- filters: One Euro on each value, angles unwrapped ----
  const alpha = (cut, dt) => { const r = 2 * Math.PI * cut * dt; return r / (r + 1) };
  class Euro { constructor(mc, b) { this.mc = mc; this.b = b; this.x = null; this.dx = 0 }
    f(v, dt) { if (this.x === null || dt <= 0) { this.x = v; this.dx = 0; return v }
      const d = (v - this.x) / dt; this.dx += alpha(1.0, dt) * (d - this.dx);
      this.x += alpha(this.mc + this.b * Math.abs(this.dx), dt) * (v - this.x); return this.x } }
  const unwrap = (prev, a) => prev == null ? a : prev + Math.atan2(Math.sin(a - prev), Math.cos(a - prev));
  const F = { yaw: new Euro(1.0, 0.6), pitch: new Euro(1.0, 0.6), roll: new Euro(1.0, 0.6), mouth: new Euro(2.5, 0), blinkL: new Euro(4, 0), blinkR: new Euro(4, 0) };
  const S = { raw: {}, lastSeen: -1, lastOut: -1, fl: null, n: 0, busy: false, fps: 0, fc: 0, ft: 0, ms: 0, nose: null, lmYaw: 0 };

  async function make() {
    if (!window.Vision) await new Promise((res, rej) => { const s = document.createElement('script'); s.src = BASE + 'vision_bundle.js'; s.onload = res; s.onerror = rej; document.head.appendChild(s) });
    const { FilesetResolver, FaceLandmarker } = window.Vision; const files = await FilesetResolver.forVisionTasks(BASE + 'wasm');
    const o = d => ({ baseOptions: { modelAssetPath: BASE + 'models/face_landmarker.task', delegate: d }, runningMode: 'VIDEO', numFaces: 1,
      outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true, minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
    try { return await FaceLandmarker.createFromOptions(files, o('GPU')) } catch (e) { console.warn('HeadTrack: GPU failed, CPU', e); return FaceLandmarker.createFromOptions(files, o('CPU')) } }

  // matrix data is column-major (4x4): column 1 = face up axis, column 2 = face forward axis (out of the face),
  // camera space x right (raw image), y up, z toward the camera. Mirroring flips x.
  function angles(m) { const d = m.data;
    const fx = d[8], fy = d[9], fz = d[10], ux = d[4], uy = d[5];
    return { yaw: Math.atan2(-fx, fz), pitch: Math.atan2(fy, Math.hypot(fx, fz)), roll: Math.atan2(-ux, uy) } }

  function result(r, now) { const t = now / 1000;
    if (r.faceLandmarks && r.faceLandmarks.length && r.facialTransformationMatrixes && r.facialTransformationMatrixes.length) {
      const a = angles(r.facialTransformationMatrixes[0]), bs = {};
      ((r.faceBlendshapes && r.faceBlendshapes[0] && r.faceBlendshapes[0].categories) || []).forEach(c => bs[c.categoryName] = c.score);
      const dt = S.lastSeen < 0 ? 0 : Math.min(0.3, t - S.lastSeen);
      const yaw = F.yaw.f(unwrap(F.yaw.x, a.yaw), dt), pitch = F.pitch.f(unwrap(F.pitch.x, a.pitch), dt), roll = F.roll.f(unwrap(F.roll.x, a.roll), dt);
      // MediaPipe's eyeBlinkLeft is the subject's left eye = viewer's RIGHT in the mirror
      const mouth = F.mouth.f(Math.min(1, (bs.jawOpen || 0) * 1.4), dt), blinkL = F.blinkL.f(bs.eyeBlinkRight || 0, dt), blinkR = F.blinkR.f(bs.eyeBlinkLeft || 0, dt);
      const L = r.faceLandmarks[0], nose = L[1], lc = L[234], rc = L[454];
      // landmark cross-check (mirrored): nose toward viewer's right of the cheek midpoint => yaw > 0
      S.lmYaw = ((1 - nose.x) - (1 - (lc.x + rc.x) / 2)) / Math.max(1e-3, Math.abs(rc.x - lc.x));
      // confidence: lower when the face is near profile (mesh unreliable there)
      const conf = Math.max(0.2, Math.min(1, 1.25 - Math.max(0, Math.abs(yaw) - 0.6) * 1.2));
      S.raw = { yaw, pitch, roll, mouth, blinkL, blinkR, conf, vy: F.yaw.dx, vp: F.pitch.dx, vr: F.roll.dx };
      S.nose = { x: 1 - nose.x, y: nose.y, s: Math.abs(rc.x - lc.x) }; S.lastSeen = t
    } }

  // per video frame: output (extrapolated / held / decayed), and every EVERY-th frame a face detection
  function out(now) { const t = now / 1000, R = S.raw; if (S.lastSeen < 0) { feed.head = null; return }
    const age = t - S.lastSeen, k = Math.min(age, 0.15) * Math.max(0, 1 - age / HOLD); // extrapolate a little, fading
    const conf = age <= HOLD ? R.conf : R.conf * Math.max(0, 1 - (age - HOLD) / FADE);
    const h = feed.head || (feed.head = {});
    Object.assign(h, { yaw: R.yaw + R.vy * k, pitch: R.pitch + R.vp * k, roll: R.roll + R.vr * k, mouth: R.mouth, blinkL: R.blinkL, blinkR: R.blinkR, conf, t }) }

  function tick(now) { const v = video;
    if (v.readyState >= 2 && v.videoWidth && S.fl && !S.busy && ++S.n % EVERY === 0) { S.busy = true;
      let ts = performance.now(); if (ts <= S.lts) ts = S.lts + 0.01; S.lts = ts; const t0 = performance.now();
      try { result(S.fl.detectForVideo(v, ts), ts) } catch (e) { console.error('HeadTrack', e) }
      const ms = performance.now() - t0; if (ms < 300) S.ms = S.ms ? S.ms * 0.9 + ms * 0.1 : ms; S.busy = false; S.fc++ } // > 300 ms: model warm-up, kept out of the average
    const p = performance.now(); if (p - S.ft > 1000) { S.fps = S.fc * 1000 / (p - S.ft); S.fc = 0; S.ft = p;
      // back off if the hand loop suffers (keeps hands first)
      // track.js auto mode (HandTrack.faceEvery: 2..4) decides when it is on; else the old rule (hand loop < 24 fps -> 3)
      const hf = window.HandTrack && HandTrack.fps, ae = window.HandTrack && HandTrack.faceEvery;
      if (!QS.get('headEvery')) { if (ae) EVERY = ae; else if (hf) EVERY = hf < 24 ? 3 : 2 } }
    out(performance.now()); draw();
    if (v.srcObject) v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick); else { video = null; S.lastSeen = -1; feed.head = null } }

  async function attach(v) { if (video === v) return; const first = !video; video = v;
    if (!S.fl) { try { S.fl = await make() } catch (e) { console.warn('HeadTrack: no face model', e); return } }
    if (first) (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick)) }

  // ---- small head-axis overlay on top of the largest visible non-WebGL preview canvas ----
  let ov = null;
  function draw() { if (QS.get('headAxis') === '0') return;
    const pv = [...document.querySelectorAll('canvas')].filter(c => c !== ov && c.offsetParent && c.width < 1200).sort((a, b) => b.width - a.width)[0];
    if (!pv || !feed.head || !S.nose) { if (ov) ov.style.display = 'none'; return }
    if (!ov) { ov = document.createElement('canvas'); ov.style.cssText = 'position:fixed;pointer-events:none;z-index:2147483647'; document.body.appendChild(ov) }
    const b = pv.getBoundingClientRect(); Object.assign(ov.style, { display: '', left: b.left + 'px', top: b.top + 'px', width: b.width + 'px', height: b.height + 'px' });
    if (ov.width !== pv.width || ov.height !== pv.height) { ov.width = pv.width; ov.height = pv.height }
    const c = ov.getContext('2d'), W = ov.width, H = ov.height, h = feed.head, x = S.nose.x * W, y = S.nose.y * H, L = Math.max(20, S.nose.s * W * 0.9);
    c.clearRect(0, 0, W, H); c.globalAlpha = 0.4 + 0.6 * h.conf; c.lineCap = 'round'; c.lineWidth = 3;
    const ex = x + Math.sin(h.yaw) * Math.cos(h.pitch) * L, ey = y - Math.sin(h.pitch) * L;
    c.strokeStyle = '#7dff7a'; c.beginPath(); c.moveTo(x, y); c.lineTo(ex, ey); c.stroke(); c.beginPath(); c.arc(ex, ey, 4, 0, 7); c.fillStyle = '#7dff7a'; c.fill();
    c.strokeStyle = '#38e8ff'; c.beginPath(); c.moveTo(x, y); c.lineTo(x + Math.sin(h.roll) * L * 0.6, y - Math.cos(h.roll) * L * 0.6); c.stroke() }

  window.HeadTrack = { get fps() { return S.fps }, get ms() { return S.ms }, get every() { return EVERY }, get lmYaw() { return S.lmYaw }, get running() { return !!video } };
  const v0 = findVideo(); if (v0) attach(v0);
})();
