// BodySolver: turns HandFeed.body (33 pose points, image + world) into a steady 3D skeleton for the engine.
// BodySolver.update(feed, dt) -> S (see handbots-contract-v2): S.j = 35 joints (33 pose + 33 neck + 34 pelvis) in body.lm space
// (x,y 0..1 mirrored image, z same scale as x, toward the camera negative), S.c confidence per joint, torso yaw (unwrapped,
// 0 = facing the camera, +-PI = back), lean, twist, head {yaw,pitch,roll}, wrist[0] (anatomical left arm, pose 15) / wrist[1] (16).
// How: (1) measurement: image x,y + depth from world landmarks (metres, scaled to image units by a fitted k); an L/R-swap and
// depth-flip check keeps the torso yaw continuous through side and back views; (2) occluded joints come from the model:
// learned bone lengths + last well-seen bone direction in the torso frame, easing to a rest pose; (3) critically damped
// springs with adaptive stiffness and velocity feed-forward, prediction through dropouts (0.5 s) then rest pose;
// (4) every frame the output keeps learned bone lengths and joint limits; hands from the hand tracker (arm 'L'/'R') pull
// the wrists with 2-bone IK so arms and hands join. Pure JS, no DOM: also runs in node (test-solver.html, replays).
(function (G) {
  'use strict';
  const N = 35, NECK = 33, PELV = 34, PI = Math.PI, TAU = 2 * PI;
  const { sqrt, abs, min, max, exp, atan2, asin, hypot } = Math;
  const MIR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31, 33, 34];
  // [parent, child, prior length in shoulder widths]; tree rooted at the neck, listed parents first
  const BONES = [[NECK, PELV, 1.45], [NECK, 11, .5], [NECK, 12, .5], [PELV, 23, .3], [PELV, 24, .3],
    [NECK, 0, .62], [0, 2, .1], [0, 5, .1], [2, 1, .045], [2, 3, .05], [5, 4, .045], [5, 6, .05], [0, 7, .4], [0, 8, .4], [0, 9, .14], [0, 10, .14],
    [11, 13, .85], [13, 15, .75], [15, 17, .26], [15, 19, .28], [15, 21, .18], [12, 14, .85], [14, 16, .75], [16, 18, .26], [16, 20, .28], [16, 22, .18],
    [23, 25, 1.25], [25, 27, 1.2], [27, 29, .22], [27, 31, .55], [24, 26, 1.25], [26, 28, 1.2], [28, 30, .22], [28, 32, .55]];
  const NB = BONES.length, PRIOR_SW = 0.34; // metres
  const BI = new Int16Array(N).fill(-1); BONES.forEach((b, i) => { BI[b[1]] = i });
  // rest directions in the torso frame (x: toward the viewer's right when facing = anatomical right, d: down the spine, f: forward)
  const REST = new Float64Array(N * 3), setR = (j, x, d, f) => { const l = hypot(x, d, f) || 1; REST.set([x / l, d / l, f / l], j * 3); const m = MIR[j]; if (m !== j) REST.set([-x / l, d / l, f / l], m * 3) };
  setR(PELV, 0, 1, 0); setR(11, -1, 0, 0); setR(23, -1, 0, 0); setR(0, 0, -1, .3); setR(2, -.5, -.4, .4); setR(1, 1, 0, 0); setR(3, -1, 0, 0);
  setR(7, -.9, .05, -.45); setR(9, -.4, .9, .2); setR(13, -.18, 1, -.05); setR(15, -.05, 1, .3); setR(17, -.2, 1, .1); setR(19, 0, 1, .15); setR(21, .3, .8, .3);
  setR(25, 0, 1, .05); setR(27, 0, 1, -.06); setR(29, 0, .3, -1); setR(31, 0, .25, 1);
  const IM = new Float64Array(35).fill(1); IM[33] = .15; IM[34] = .4; [11, 12, 23, 24].forEach(j => IM[j] = .6);
  const TORSO = new Set([11, 12, 23, 24, NECK, PELV]), LIMB = new Set([13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32]);

  const wrap = a => a - TAU * Math.round(a / TAU), sstep = (a, b, x) => { const t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t) };
  const cl = (x, a, b) => min(b, max(a, x));

  function make() {
    const st = {
      init: false, clock: 0, tMeas: -99, sig: NaN, k: 0, kf: 0, // k: image(iso) units per metre
      L: new Float64Array(NB).fill(0), Ln: new Float64Array(NB), // bone lengths (metres), sample counts
      T: new Float64Array(N * 3), Tp: new Float64Array(N * 3), Vm: new Float64Array(N * 3), s: new Float64Array(N), // targets (iso), their velocity, visibility weight
      P: new Float64Array(N * 3), V: new Float64Array(N * 3), O: new Float64Array(N * 3), // spring state, constrained output (iso)
      ld: new Float64Array(N * 3), occ: new Float64Array(N),
      kx: new Float64Array(N * 3), kv: new Float64Array(N * 3), kP: new Float64Array(N * 3), kout: new Uint8Array(N), vr: new Float64Array(N), kman: new Float64Array(N), kpred: new Float64Array(N * 3), kswap: false, lat: 0, // per-joint Kalman (const velocity, 3D, shared covariance per joint) // last well-seen bone direction (torso frame), seconds unseen
      fr: { x: [1, 0, 0], d: [0, 1, 0], f: [0, 0, -1] }, yawU: 0, yawRaw: 0, yawV: 0, swap: false, flip: false,
      head: { y: 0, p: 0, r: 0, vy: 0, vp: 0, vr: 0, init: false, pb: .35, rel: 0 }, hw: [0, 0], lastHand: [null, null], rc: null, rh: [null, null], rhl: [null, null], rhh: [0, 0], rht: [-9, -9], rhx: new Float64Array(2), rhv: new Float64Array(2), asp: 16 / 9, seenEver: false,
      S: { ok: false, conf: 0, j: new Float32Array(N * 3), c: new Float32Array(N), yaw: 0, lean: 0, twist: 0, head: { yaw: 0, pitch: 0, roll: 0 }, wrist: [[0, 0, 0], [0, 0, 0]], view: 'none', swap: false, flip: false, k: 0 }
    };
    for (let i = 0; i < NB; i++) st.L[i] = BONES[i][2] * PRIOR_SW;
    st.ld.set(REST);
    return st;
  }
  let st = make();

  // ---- Recon: smooth render-time reconstruction of a signal the tracker samples irregularly (10..60 fps; the owner's camera: ~15 fps, 47..110 ms apart).
  // push(tr, ts, x, v?, jump?) at each new sample (tr: this clock now; ts: the sample's own timestamp on any clock, arrival jitter is removed; x: n values;
  // v: optional velocities, else finite differences). eval(t, out, outV) -> position and velocity at time t. C1 everywhere: when a sample changes the model,
  // the difference between where the output was going and the new model fades out with a cubic over `blend` feed intervals (no snap, no velocity jump).
  // Model: cubic Hermite between the last two samples, evaluated `delay` feed intervals in the past; beyond the newest sample it runs on at its speed
  // for `hold` intervals, then coasts to a stop. All in feed intervals, measured (dtF), so 15, 20, 30 and 60 fps all work. jump: a tracking jump (lost/found
  // hand, held toggled): its step is not taken as speed, and it glides in over `jb` intervals.
  function Recon(n, o) {
    const O = Object.assign({ delay: .6, blend: 1.5, acc: 0, hold: 1.5, coast: .08, gap: .3, kv: 1, jb: 2.5, dtMin: 1 / 120, dtMax: .2 }, o || {});
    const X = [new Float64Array(n), new Float64Array(n), new Float64Array(n)], V = [new Float64Array(n), new Float64Array(n)], T = [0, 0, 0];
    const bo = new Float64Array(n), bv = new Float64Array(n), tmp = new Float64Array(n), tmv = new Float64Array(n), Vp = new Float64Array(n);
    const R = { n, O, k: 0, dtF: 1 / 30, off: undefined, tb: -1, Tb: 0 };
    function model(t, out, ov) {
      const td = t - O.delay * R.dtF, t1 = T[0], x1 = X[0], v1 = V[0];
      if (R.k >= 2 && td < t1) { const t0 = T[1], x0 = X[1], v0 = V[1], h = t1 - t0, u = max(0, (td - t0) / h), u2 = u * u, u3 = u2 * u;
        const a = 2 * u3 - 3 * u2 + 1, b = u3 - 2 * u2 + u, c = -2 * u3 + 3 * u2, d = u3 - u2, da = (6 * u2 - 6 * u) / h, db = 3 * u2 - 4 * u + 1, dc = (-6 * u2 + 6 * u) / h, dd = 3 * u2 - 2 * u;
        for (let i = 0; i < n; i++) { out[i] = a * x0[i] + b * h * v0[i] + c * x1[i] + d * h * v1[i]; ov[i] = da * x0[i] + db * v0[i] + dc * x1[i] + dd * v1[i] } return }
      const s = max(0, td - t1), hl = O.hold * R.dtF, tc = O.coast; let e, de; if (s <= hl) { e = s; de = 1 } else { const q = exp(-(s - hl) / tc); e = hl + tc * (1 - q); de = q }
      for (let i = 0; i < n; i++) { out[i] = x1[i] + v1[i] * e; ov[i] = v1[i] * de } }
    R.eval = (t, out, ov) => { model(t, out, ov); if (R.tb >= 0) { const s = t - R.tb; if (s < R.Tb) { const u = s / R.Tb, u2 = u * u, u3 = u2 * u, a = 2 * u3 - 3 * u2 + 1, b = (u3 - 2 * u2 + u) * R.Tb, da = (6 * u2 - 6 * u) / R.Tb, db = 3 * u2 - 4 * u + 1;
        for (let i = 0; i < n; i++) { out[i] += a * bo[i] + b * bv[i]; ov[i] += da * bo[i] + db * bv[i] } } else R.tb = -1 } return out };
    R.reset = () => { R.k = 0; R.tb = -1 };
    R.push = (tr, ts, x, v, jump) => {
      if (ts === undefined || ts === null || !isFinite(ts)) ts = tr; const d = tr - ts; if (R.off === undefined || R.k === 0 || d < R.off || d > R.off + .5) R.off = d; else R.off += (d - R.off) * .02;
      let t = ts + R.off; if (R.k && t <= T[0]) t = T[0] + 1e-4; if (t > tr) t = tr;
      const dm = R.k ? t - T[0] : 0, cont = R.k && dm < O.gap;
      if (cont) R.eval(tr, tmp, tmv); // where the output is now and where it is heading: kept, the difference fades out
      if (cont && dm >= O.dtMin * .5) R.dtF += (min(O.dtMax, max(O.dtMin, dm)) - R.dtF) * (R.k < 3 ? .5 : .15);
      Vp.set(V[0]); X[2].set(X[1]); X[1].set(X[0]); V[1].set(V[0]); T[2] = T[1]; T[1] = T[0]; X[0].set(x); T[0] = t;
      if (!cont) { R.k = 1; V[0].fill(0); R.tb = -1; return R }
      R.k = min(R.k + 1, 3);
      for (let i = 0; i < n; i++) { let vi; if (v) vi = v[i]; else { vi = (X[0][i] - X[1][i]) / dm; if (O.acc && R.k >= 3 && T[1] - T[2] < O.gap) { const d1 = T[1] - T[2], s1 = (X[1][i] - X[2][i]) / d1; vi += O.acc * (vi - s1) * dm / (dm + d1) } }
        if (jump) vi = Vp[i] * .5; else if (O.kv < 1 && R.k >= 3) vi = Vp[i] + (vi - Vp[i]) * O.kv; V[0][i] = vi }
      if (jump) { V[1].set(V[0]); R.k = 2 } // no Hermite back through the jump
      model(tr, bo, bv); for (let i = 0; i < n; i++) { bo[i] = tmp[i] - bo[i]; bv[i] = tmv[i] - bv[i] } R.tb = tr; R.Tb = max(1e-3, (jump ? O.jb : O.blend) * R.dtF);
      return R };
    return R }

  // ---- small vector helpers on flat arrays ----
  const sub = (A, i, B, j) => [A[i * 3] - B[j * 3], A[i * 3 + 1] - B[j * 3 + 1], A[i * 3 + 2] - B[j * 3 + 2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => hypot(a[0], a[1], a[2]);
  const nrm = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l] }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // torso frame from joints: d down the spine, x across (anatomical left -> right), f = d x x (toward the camera = -z when facing it)
  function frameOf(A, wHip = .5) {
    let d = nrm(sub(A, PELV, A, NECK)); if (!isFinite(d[0])) d = [0, 1, 0];
    const s = sub(A, 12, A, 11), h = sub(A, 24, A, 23), a = [s[0] + wHip * h[0], s[1] + wHip * h[1], s[2] + wHip * h[2]], ad = dot(a, d);
    const x = nrm([a[0] - d[0] * ad, a[1] - d[1] * ad, a[2] - d[2] * ad]); return { x, d, f: cross(d, x) } }
  const yawOf = f => atan2(f[0], -f[2]);
  const toW = (fr, l) => [fr.x[0] * l[0] + fr.d[0] * l[1] + fr.f[0] * l[2], fr.x[1] * l[0] + fr.d[1] * l[1] + fr.f[1] * l[2], fr.x[2] * l[0] + fr.d[2] * l[1] + fr.f[2] * l[2]];
  const toL = (fr, w) => [dot(fr.x, w), dot(fr.d, w), dot(fr.f, w)];

  // ---- measurement: feed.body -> st.T (iso: x*asp, y, z*asp), st.s ----
  const M = new Float64Array(N * 3), Mv = new Float64Array(N), MW = new Float64Array(N * 3);
  function measure(B, asp, feed, dt) {
    const L = B.lm, V = B.vis, W = B.world && B.world.length >= 99 ? B.world : null;
    for (let j = 0; j < 33; j++) { M[j * 3] = L[j * 3] * asp; M[j * 3 + 1] = L[j * 3 + 1]; Mv[j] = V[j]; if (W) { MW[j * 3] = W[j * 3]; MW[j * 3 + 1] = W[j * 3 + 1]; MW[j * 3 + 2] = W[j * 3 + 2] } }
    // scale k (iso units per metre): least squares of centred image xy vs world xy over confident joints
    let kk;
    if (W) { let cx = 0, cy = 0, wx = 0, wy = 0, n = 0; const J = [11, 12, 13, 14, 15, 16, 23, 24, 0, 7, 8];
      for (const j of J) if (Mv[j] > .6) { cx += M[j * 3]; cy += M[j * 3 + 1]; wx += MW[j * 3]; wy += MW[j * 3 + 1]; n++ }
      if (n >= 4) { cx /= n; cy /= n; wx /= n; wy /= n; let num = 0, den = 0;
        for (const j of J) if (Mv[j] > .6) { const ax = M[j * 3] - cx, ay = M[j * 3 + 1] - cy, bx = MW[j * 3] - wx, by = MW[j * 3 + 1] - wy; num += ax * bx + ay * by; den += bx * bx + by * by }
        const kn = den > 1e-6 ? num / den : 0; if (kn > .05 && kn < 20) st.k = st.k ? exp(Math.log(st.k) + (Math.log(kn) - Math.log(st.k)) * (1 - exp(-dt / .25))) : kn }
      kk = st.k || 1; for (let j = 0; j < 33; j++) M[j * 3 + 2] = (MW[j * 3 + 2] - (MW[69 + 2] + MW[72 + 2]) / 2) * kk }
    else { for (let j = 0; j < 33; j++) M[j * 3 + 2] = (L[j * 3 + 2] - (L[71] + L[74]) / 2) * asp;
      const sw = hypot(M[36] - M[33], M[37] - M[34], (M[38] - M[35]) * .5); if (Mv[11] > .6 && Mv[12] > .6 && sw > .01) { const kn = sw / PRIOR_SW; st.kf = st.kf ? st.kf + (kn - st.kf) * (1 - exp(-dt / 1.5)) : kn } kk = st.k = st.kf || 1 }
    // virtual joints
    for (let c = 0; c < 3; c++) { M[NECK * 3 + c] = (M[33 + c] + M[36 + c]) / 2; M[PELV * 3 + c] = (M[69 + c] + M[72 + c]) / 2; if (W) { MW[NECK * 3 + c] = (MW[33 + c] + MW[36 + c]) / 2; MW[PELV * 3 + c] = (MW[69 + c] + MW[72 + c]) / 2 } }
    Mv[NECK] = max(Mv[11], Mv[12]); Mv[PELV] = max(Mv[23], Mv[24]);
    // which reading of the picture keeps the torso turning continuously: as given, L/R swapped, depth flipped, or both
    // evidence for facing the camera: the face mesh sees a face (strong), or pose face points very visible (weak: MediaPipe also guesses a face on the back of a head)
    if (feed.head !== undefined) st.headEver = true; const fh = feed.head && feed.head.conf > 0 && abs((feed.t ?? 0) - (feed.head.t ?? feed.t ?? 0)) < .4 ? feed.head.conf : 0;
    // 'no face mesh' only means 'facing away' if the face mesh has been finding this face when the body faced the camera: st.faceRel
    // (EMA over ~6 s, updated while the plain reading looks frontal). On the owner's camera it found the face in 115 of 740 frames
    // (low angle, hair, 15 fps): taken as back evidence that locked the body into a back view for 5 s on a 45-degree twist.
    const faceT = Mv[0] > .9 && Mv[11] > .6 && Mv[12] > .6 && !st.swap && !st.flip && abs(wrap(yawOf(frameOf(M).f))) < .7; if (faceT && feed.head !== undefined) st.faceRel = (st.faceRel ?? .5) + ((fh > .1 ? 1 : 0) - (st.faceRel ?? .5)) * (1 - exp(-dt / 6));
    const backW = sstep(.3, .7, st.faceRel ?? .5), front = max(fh, sstep(.9, .99, (Mv[0] + Mv[2] + Mv[5]) / 3) * .6), back = st.headEver && fh < .1 ? backW : 0;
    st.noFace = fh < .1 ? (st.noFace || 0) + dt : 0;
    const y0 = yawOf(frameOf(M).f), yp = (st.yM ?? y0) + (st.vM || 0) * dt, pred = yp + (st.vM || 0) * .15; let best = null, cur = 0; // a measurement-level yaw track (alpha-beta) with a little look-ahead: a turn in progress carries on through the side view
    for (const sw of [false, true]) for (const fl of [false, true]) {
      const y = wrap(sw ? y0 + PI : y0), yaw = fl ? wrap(-y) : y; // swap L/R: +PI; depth flip (z -> -z) mirrors the facing about the image plane: -yaw
      let c = abs(wrap(yaw - pred)) ** 2 + (sw ? .35 : 0) + (fl ? (back > .5 && st.noFace > .25 ? .1 : .25) : 0);
      if (front > .5 && abs(yaw) > 1.75) c += 2 * front; if (back > 0 && st.noFace > .25 && Mv[11] + Mv[12] > .8) c += back * 2.5 * (1 - sstep(.8, 1.2, abs(yaw))) + .5 * (1 - sstep(1.2, 1.9, abs(yaw))); // no face for a while: not facing the camera
      (st.cs = st.cs || [])[+sw * 2 + +fl] = +c.toFixed(2); if (sw === st.swap && fl === st.flip) cur = c; if (!best || c < best.c) best = { c, sw, fl } }
    // switch reading only when another one has been clearly better for a while (a wrong switch spins the body round)
    if (!st.init) { st.swap = st.flip = false; st.altT = 0 }
    else if ((best.sw !== st.swap || best.fl !== st.flip) && cur - best.c > .3) { const key = +best.sw * 2 + +best.fl; st.altT = st.altK === key ? (st.altT || 0) + dt : dt; st.altK = key; if (st.altT > .1 || cur - best.c > 1.2) { st.swap = best.sw; st.flip = best.fl; st.altT = 0 } }
    else st.altT = 0;
    // facing the camera squarely (nose seen, shoulders wide in the picture vs swMax, a robust reference: rises over ~2 s, falls over ~20 s): the plain reading is right. Force it, so a wrong
    // swap can never stay stuck (hands up in front of the face hide the face mesh and used to let a swapped reading lock in).
    { const sw2 = Math.hypot(M[33] - M[36], M[34] - M[37]); st.swMax = st.swMax ? exp(Math.log(st.swMax) + (Math.log(max(sw2, 1e-4)) - Math.log(st.swMax)) * (1 - exp(-dt / (sw2 > st.swMax ? 2 : 20)))) : sw2; if (st.init && Mv[0] > .6 && Mv[11] > .6 && Mv[12] > .6 && sw2 > .6 * st.swMax && M[33] < M[36]) { if (st.swap || st.flip) { st.swap = st.flip = false; st.forced = (st.forced || 0) + 1 } st.altT = 0 } }
    // quick way back: a swapped/flipped reading while the plain one looks like a front view (nose seen, left shoulder on the left,
    // plain yaw within ~57 degrees), no believable back evidence and no turn in progress, for 0.4 s: back to the plain reading
    { const ok = st.init && (st.swap || st.flip) && Mv[0] > .9 && Mv[11] > .6 && Mv[12] > .6 && M[33] < M[36] && abs(y0) < 1 && back < .5 && abs(st.vM || 0) < 1.5;
      st.backT = ok ? (st.backT || 0) + dt : 0; if (st.backT > .4) { st.swap = st.flip = false; st.altT = st.backT = 0; st.recov = (st.recov || 0) + 1 } }
    { let y = wrap(st.swap ? y0 + PI : y0); if (st.flip) y = wrap(-y); if (st.yM === undefined || !st.init) { st.yM = y; st.vM = 0 } else { const e = wrap(y - yp); st.yM = yp + .45 * e; st.vM = cl((st.vM + .25 * e / max(dt, 1 / 120)) * exp(-dt * .5), -4, 4) } } st.dbg = { y0, pred, front, back, c: best.c };
    const out = st.T, sv = st.s;
    for (let j = 0; j < N; j++) { const m = st.swap ? MIR[j] : j; out[j * 3] = M[m * 3]; out[j * 3 + 1] = M[m * 3 + 1]; out[j * 3 + 2] = st.flip ? -M[m * 3 + 2] : M[m * 3 + 2]; sv[j] = TORSO.has(j) ? sstep(.04, .45, Mv[m]) : sstep(K.vlo, K.vhi, Mv[m]); st.vr[j] = Mv[m] } // MediaPipe's guess of a hidden shoulder/hip is still the best depth cue there is
    // learn bone lengths (metres) from confident frames: count-weighted mean first, then a slow sign (median) tracker
    for (let i = 0; i < NB; i++) { const [a, b] = BONES[i], ma = st.swap ? MIR[a] : a, mb = st.swap ? MIR[b] : b; if (Mv[ma] < .8 || Mv[mb] < .8) continue;
      const m = W ? hypot(MW[ma * 3] - MW[mb * 3], MW[ma * 3 + 1] - MW[mb * 3 + 1], MW[ma * 3 + 2] - MW[mb * 3 + 2]) : hypot(M[ma * 3] - M[mb * 3], M[ma * 3 + 1] - M[mb * 3 + 1], M[ma * 3 + 2] - M[mb * 3 + 2]) / kk;
      if (!(m > 1e-3)) continue; const Lc = st.L[i], n = st.Ln[i];
      if (n < 40) { if (n > 5 && abs(m - Lc) > .5 * Lc) continue; st.L[i] = Lc + (m - Lc) / (n + 2) } else st.L[i] = Lc + Math.sign(m - Lc) * .004 * Lc;
      st.Ln[i] = n + 1 }
    return kk }

  // ---- model fill: walk the tree from the neck; each joint is a blend of its measurement and the model (parent + learned length x direction) ----
  function fillTargets(kk, dt, fresh) {
    const T = st.T, s = st.s, fr = st.fr;
    // the neck: from the shoulders; if one shoulder is hidden, from the seen one and the model
    const sL = s[11], sR = s[12];
    if (min(sL, sR) < .5 && max(sL, sR) > .3 && st.init) { const j = sL > sR ? 11 : 12, d = toW(fr, [st.ld[j * 3], st.ld[j * 3 + 1], st.ld[j * 3 + 2]]), l = st.L[BI[j]] * kk, w = 1 - min(sL, sR) / .5;
      for (let c = 0; c < 3; c++) T[NECK * 3 + c] += (T[j * 3 + c] - d[c] * l - T[NECK * 3 + c]) * w }
    for (let i = 0; i < NB; i++) { const [p, ch] = BONES[i], l = st.L[i] * kk, sc = !fresh ? 0 : LIMB.has(ch) && st.init ? max(s[ch], K.blur * sstep(.08, .45, st.vr[ch]) * (1 - sstep(.15, .6, st.occ[ch]))) : s[ch]; // a blurred fast limb is unsure, not gone: its reading still counts (the Kalman weighs it)
      // update the remembered direction when well seen, else drift back to the rest pose after a moment
      if (sc > .8) { const v = nrm(sub(T, ch, T, p)), lv = toL(fr, v), a = 1 - exp(-dt * 12); for (let c = 0; c < 3; c++) st.ld[ch * 3 + c] += (lv[c] - st.ld[ch * 3 + c]) * a; st.occ[ch] = 0 }
      else { st.occ[ch] += dt; if (st.occ[ch] > .5) { const a = 1 - exp(-dt * .9); for (let c = 0; c < 3; c++) st.ld[ch * 3 + c] += (REST[ch * 3 + c] - st.ld[ch * 3 + c]) * a } }
      const ld = nrm([st.ld[ch * 3], st.ld[ch * 3 + 1], st.ld[ch * 3 + 2]]); st.ld.set(ld, ch * 3);
      let md = toW(fr, ld); if (st.init && LIMB.has(ch) && st.occ[ch] < .6) { const kp = st.kpred, q = nrm([kp[ch * 3] - kp[p * 3], kp[ch * 3 + 1] - kp[p * 3 + 1], kp[ch * 3 + 2] - kp[p * 3 + 2]]); if (isFinite(q[0])) md = q } // blurred fast limb: keep moving along its trajectory
      const mx = [T[p * 3] + md[0] * l, T[p * 3 + 1] + md[1] * l, T[p * 3 + 2] + md[2] * l];
      // measured direction with the learned length (keeps the image direction, fixes the length), blended with the model by visibility
      const ms = [T[ch * 3], T[ch * 3 + 1], T[ch * 3 + 2]]; // seen: the measurement itself (lengths are enforced on the output, where noise is already filtered)
      for (let c = 0; c < 3; c++) T[ch * 3 + c] = mx[c] + (ms[c] - mx[c]) * sc }
  }

  // ---- constraints on the output: lengths along the tree, joint limits, no arm through the torso ----
  function constrain(O, kk) {
    // position-based: each bone shares its length error between its ends (the neck moves least), so no error piles up along a chain
    const lengths = (only, it) => { for (let k = 0; k < it; k++) for (let i = 0; i < NB; i++) { const [p, ch] = BONES[i]; if (only && !LIMB.has(ch)) continue; const v = sub(O, ch, O, p), vl = len(v), l = st.L[i] * kk; if (vl < 1e-9) continue;
      const wp = TORSO.has(p) && LIMB.has(ch) ? IM[p] * K.imT : IM[p], wc = IM[ch], e = (vl - l) / vl / (wp + wc); for (let c = 0; c < 3; c++) { O[p * 3 + c] += v[c] * e * wp; O[ch * 3 + c] -= v[c] * e * wc } } };
    lengths(false, 6);
    const fr = frameOf(O), sw = (st.L[1] + st.L[2]) * kk, spine = st.L[0] * kk;
    // knees bend forward only; elbows never bend forward much while the hand hangs below the shoulder (eased in by hand height: no snap)
    for (const [h, k, a] of [[23, 25, 27], [24, 26, 28]]) { const m = [(O[h * 3] + O[a * 3]) / 2, (O[h * 3 + 1] + O[a * 3 + 1]) / 2, (O[h * 3 + 2] + O[a * 3 + 2]) / 2], q = [O[k * 3] - m[0], O[k * 3 + 1] - m[1], O[k * 3 + 2] - m[2]], c = dot(q, fr.f); if (c < 0) for (let i = 0; i < 3; i++) O[k * 3 + i] -= 2 * c * fr.f[i] }
    for (const [s, e, w] of [[11, 13, 15], [12, 14, 16]]) { const below = sstep(.2 * sw, .45 * sw, dot(sub(O, w, O, s), fr.d)); if (!below) continue; const m = [(O[s * 3] + O[w * 3]) / 2, (O[s * 3 + 1] + O[w * 3 + 1]) / 2, (O[s * 3 + 2] + O[w * 3 + 2]) / 2], q = [O[e * 3] - m[0], O[e * 3 + 1] - m[1], O[e * 3 + 2] - m[2]], c = dot(q, fr.f) - .25 * sw; if (c > 0) for (let i = 0; i < 3; i++) O[e * 3 + i] -= 2 * c * below * fr.f[i] }
    // elbows and wrists stay out of the torso block (pushed to the nearer of front/back)
    for (const j of [13, 14, 15, 16]) { const q = sub(O, j, O, NECK), l = toL(fr, q), hx = .42 * sw, fz = .32 * sw, bz = -.3 * sw;
      if (abs(l[0]) < hx && l[1] > .15 * sw && l[1] < spine && l[2] > bz && l[2] < fz) { const nl = [l[0], l[1], l[2] > (fz + bz) / 2 - .05 * sw ? fz : bz], w = toW(fr, nl); for (let c = 0; c < 3; c++) O[j * 3 + c] = O[NECK * 3 + c] + w[c] } }
    lengths(true, 4) }

  // two-bone IK: shoulder s fixed, wrist w moved to target (keeps its own depth), elbow e keeps its bend plane; fingers follow the wrist
  function ik(O, s, e, w, tgt, a, b, wgt) {
    if (wgt <= 0) return; const W0 = [O[w * 3], O[w * 3 + 1], O[w * 3 + 2]], t = [W0[0] + (tgt[0] - W0[0]) * wgt, W0[1] + (tgt[1] - W0[1]) * wgt, W0[2]];
    const S = [O[s * 3], O[s * 3 + 1], O[s * 3 + 2]]; let d = [t[0] - S[0], t[1] - S[1], t[2] - S[2]], dl = len(d); const lo = abs(a - b) + 1e-4, hi = (a + b) * .999;
    if (dl > hi) { const xy = hypot(d[0], d[1]); if (xy < hi) d[2] = Math.sign(d[2] || 1) * sqrt(hi * hi - xy * xy); else { d = [d[0] / xy * hi, d[1] / xy * hi, 0] } dl = len(d) } // reach: keep the image position, give up depth first
    if (dl < lo) { d = nrm(d).map(v => v * lo); dl = lo }
    const n = [d[0] / dl, d[1] / dl, d[2] / dl], x = (a * a - b * b + dl * dl) / (2 * dl), h = sqrt(max(0, a * a - x * x));
    let pe = sub(O, e, O, s); const pn = dot(pe, n); pe = [pe[0] - n[0] * pn, pe[1] - n[1] * pn, pe[2] - n[2] * pn]; if (len(pe) < 1e-6) pe = Math.abs(n[1]) < .9 ? [0, 1, 0].map((v, i) => v - n[i] * n[1]) : [1, 0, 0]; pe = nrm(pe);
    const nw = [S[0] + d[0], S[1] + d[1], S[2] + d[2]], sh = [nw[0] - W0[0], nw[1] - W0[1], nw[2] - W0[2]];
    for (let c = 0; c < 3; c++) { O[e * 3 + c] = S[c] + n[c] * x + pe[c] * h; O[w * 3 + c] = nw[c] }
    for (const f of w === 15 ? [17, 19, 21] : [18, 20, 22]) for (let c = 0; c < 3; c++) O[f * 3 + c] += sh[c] }

  function restTargets(kk) { // the rest pose hung from the current neck, in the current torso frame
    const R = new Float64Array(N * 3); for (let c = 0; c < 3; c++) R[NECK * 3 + c] = st.P[NECK * 3 + c];
    let f = nrm([st.fr.f[0], 0, st.fr.f[2]]); if (!isFinite(f[0])) f = [0, 0, -1]; const d = [0, 1, 0], fr = { x: cross(f, d), d, f }; // upright, same facing
    for (let i = 0; i < NB; i++) { const [p, ch] = BONES[i], d = toW(fr, [REST[ch * 3], REST[ch * 3 + 1], REST[ch * 3 + 2]]), l = st.L[i] * kk; for (let c = 0; c < 3; c++) R[ch * 3 + c] = R[p * 3 + c] + d[c] * l }
    return R }

  // ---- per-joint Kalman filter (constant velocity, white-acceleration noise growing with speed), robust update:
  // measurement noise from visibility, Huber-weighted by the innovation, so one wild frame is down-weighted; two in a row are believed
  // tuned on real fastbench replays (test/fastbench.sh traces re-solved offline) + test-solver.html scenarios; lead: extra prediction (s), vlo/vhi: limb visibility ramp,
  // imT: how little torso joints move for limb length errors, cw: how much the constraints may move a well-seen joint in the picture plane
  // rc: output rebuilt between tracker frames by Recon (rcD delay, rcB blend, in feed intervals); rch: the hands' IK targets too (rchj: a jump, in shoulder widths)
  const K = { ikg: 1, ikn: .4, ikf: 1, rc: 1, rcD: .6, rcB: 1.5, rch: 1, rchj: .35, q0: .5, q1: 300, r: .02, g: 2.5, off: 0, w0: 25, w1: 200, blur: .7, rv: 3, qa: 10, gp: 1, ge: 1, gv: 1, lead: 0, ik: 1, vlo: .02, vhi: .35, imT: .2, cw: .6 };
  function kalman(gap, kk, reset) {
    const sw = max(.05, (st.L[1] + st.L[2]) * kk), T = st.T, X = st.kx, V = st.kv, Pc = st.kP;
    for (let j = 0; j < N; j++) { const i = j * 3;
      if (reset) { for (let c = 0; c < 3; c++) { X[i + c] = T[i + c]; V[i + c] = 0 } Pc[i] = (K.r * sw) ** 2; Pc[i + 1] = 0; Pc[i + 2] = (2 * sw) ** 2; st.kout[j] = 0; continue }
      const dt = gap, sp = hypot(V[i], V[i + 1], V[i + 2]) / sw, q = sw * sw * (K.q0 + K.q1 * sstep(.2, 3, sp)) * (1 + K.qa * st.kman[j]); // manoeuvre: surprises raise the process noise at once
      let p11 = Pc[i], p12 = Pc[i + 1], p22 = Pc[i + 2]; p11 += dt * (2 * p12 + dt * p22) + q * dt * dt * dt / 3; p12 += dt * p22 + q * dt * dt / 2; p22 += q * dt;
      const xp = [X[i] + V[i] * dt, X[i + 1] + V[i + 1] * dt, X[i + 2] + V[i + 2] * dt], y = [T[i] - xp[0], T[i + 1] - xp[1], T[i + 2] - xp[2]];
      const sv = st.s[j]; let r = (K.r * sw) ** 2 * (1 + K.rv * (1 - sv) * (1 - sv));
      const d = len(y) / sqrt(3 * (p11 + r)); st.kman[j] = st.kman[j] * .5 + max(0, d - 1.5); if (d > K.g) { if (st.kout[j]) st.kout[j] = 0; else { r *= (d / K.g) ** 2; st.kout[j] = 1 } } else st.kout[j] = 0; // Huber-like: a lone outlier counts much less
      const k1 = p11 / (p11 + r), k2 = p12 / (p11 + r);
      for (let c = 0; c < 3; c++) { X[i + c] = xp[c] + k1 * y[c]; V[i + c] = cl(V[i + c] + k2 * y[c], -8, 8) }
      Pc[i] = (1 - k1) * p11; Pc[i + 1] = (1 - k1) * p12; Pc[i + 2] = p22 - k2 * p12 } }

  function update(feed, dt) {
    dt = cl(+dt || 0, 0, .1); st.clock += dt; const S = st.S, t = st.clock;
    const asp = (feed && feed.aspect) || st.asp; st.asp = asp;
    const B = feed && feed.body && feed.body.lm && feed.body.lm.length >= 99 && feed.body.vis ? feed.body : null;
    const live = B && !B.held && max(B.vis[11], B.vis[12]) > .3 && (st.init || min(B.vis[11], B.vis[12]) > .5);
    let fresh = false;
    if (live) { const L = B.lm, sig = L[0] + L[34] * 3.1 + L[46] * 7.3 + L[70] * 1.7 + L[49] * 5.9; if (sig !== st.sig) { st.sig = sig; fresh = true } }
    const kk0 = st.k || 1;
    if (fresh) { st.Tp.set(st.T); const dm = st.init ? max(1 / 120, t - st.tMeas) : 0; const gp = min(dm, .2); for (let i = 0; i < N * 3; i++) st.kpred[i] = st.kx[i] + st.kv[i] * gp;
      const kk = measure(B, asp, feed, max(dt, dm || dt)); fillTargets(kk, max(dt, dm || dt), true);
      st.lat = feed && feed.t !== undefined && B.t !== undefined ? cl(feed.t - B.t, 0, .1) : 0; // the measurement is already this old when it arrives
      if (!st.init) { st.P.set(st.T); st.V.fill(0); st.Vm.fill(0); st.init = true; st.seenEver = true; st.fr = frameOf(st.T); st.yawU = yawOf(st.fr.f) }
      const gap = t - st.tMeas; if (gap > .4) st.tReacq = t; const kr = !st.kinit || gap > .5 || st.swap !== st.kswap || dm === 0; kalman(max(gap, 1 / 120), st.k || 1, kr); st.kinit = true; st.kswap = st.swap; st.Vm.set(st.kv);
      if (K.off) st.kx.set(st.T);
      if (K.rc) { if (!st.rc || st.rc.O.delay !== K.rcD || st.rc.O.blend !== K.rcB) st.rc = Recon(N * 3, { delay: K.rcD, blend: K.rcB }); if (kr) st.rc.reset(); st.rc.push(t, B.t ?? feed.t, st.kx) } // the filtered joints, as samples of a smooth path
      st.tMeas = t }
    if (!st.init) { S.ok = false; S.conf = 0; return S }
    const kk = st.k || kk0, age = t - st.tMeas + st.lat + K.lead, sw = (st.L[1] + st.L[2]) * kk;
    // the target now: last measurement + decaying-velocity prediction (0.2 s), easing to the rest pose after 0.5 s without data
    const tau = .2, pe = tau * (1 - exp(-age / tau)), rw = sstep(.5, 2, age), R = rw > 0 ? restTargets(kk) : null;
    const X = new Float64Array(N * 3), XV = new Float64Array(N * 3), rc = K.rc && st.rc && st.rc.k ? st.rc : null;
    if (rc) { rc.eval(t, X, XV); if (R) for (let i = 0; i < N * 3; i++) { const j = (i / 3) | 0; if (j !== NECK) X[i] += (R[i] - X[i]) * rw } } // between tracker frames: the rebuilt path (C1), not a jump at each frame
    else for (let i = 0; i < N * 3; i++) { const j3 = i - i % 3, gm = sstep(.25 * K.gp, 1.2 * K.gp, hypot(st.Vm[j3], st.Vm[j3 + 1], st.Vm[j3 + 2]) / max(sw, 1e-3)); let x = st.kx[i] + st.Vm[i] * pe * gm; if (R) { const j = (i / 3) | 0; x = x + (R[i] - x) * rw * (j === NECK ? 0 : 1) } X[i] = x }
    // critically damped springs, adaptive stiffness (still: soft and steady; moving: stiff, with velocity feed-forward), substeps for any frame rate
    const steps = max(1, Math.ceil(dt / (1 / 120))), h = dt / steps, P = st.P, Vv = st.V, ff = age < .5 ? exp(-age / tau) : 0;
    for (let j = 0; j < N; j++) { const i = j * 3, e = hypot(X[i] - P[i], X[i + 1] - P[i + 1], X[i + 2] - P[i + 2]) / max(sw, 1e-3), vm = (rc ? hypot(XV[i], XV[i + 1], XV[i + 2]) : hypot(st.Vm[i], st.Vm[i + 1], st.Vm[i + 2])) / max(sw, 1e-3);
      const g = max(sstep(.025 * K.ge, .3 * K.ge, e), sstep(.15 * K.gv, 1.5 * K.gv, vm)), w = min((K.w0 + K.w1 * g) * (age > .5 ? .5 : 1), t - (st.tReacq ?? -9) < .5 ? 8 + 60 * (t - st.tReacq) : 1e9), f = ff * g; // back after a dropout: glide in, no snap
      for (let c = 0; c < 3; c++) { let p = P[i + c], v = Vv[i + c]; const x = X[i + c], vt = rc ? XV[i + c] * g : st.Vm[i + c] * f; for (let s = 0; s < steps; s++) { v = (v + (w * w * (x - p) + 2 * w * vt) * h) / (1 + 2 * w * h + w * w * h * h); p += v * h } P[i + c] = p; Vv[i + c] = v } }
    // output: lengths + limits, then the hands pull the wrists
    const O = st.O; O.set(P); constrain(O, kk); if (K.cw < 1) for (let j = 0; j < N; j++) { const a = 1 - (1 - K.cw) * st.s[j] * (j === 0 || j > 10 ? 1 : 0); if (a < 1) for (let c = 0; c < 2; c++) O[j * 3 + c] = P[j * 3 + c] + (O[j * 3 + c] - P[j * 3 + c]) * a } // well-seen joints: in the picture plane the constraints only nudge them (the image xy is the most reliable thing MediaPipe gives); depth stays fully constrained
    const hands = (feed && feed.hands) || [];
    for (let a = 0; a < 2; a++) { const hd = hands.find(q => q && q.lm && q.arm === (a ? 'R' : 'L')); let want = hd && K.ik ? (hd.held ? .3 : .85) * min(1, (hd.score ?? 1) / .6) : 0;
      if (want > 0 && K.ikg && st.init) { const own = a ? 16 : 15, oth = a ? 15 : 16, hx = hd.lm[0] * asp, hy = hd.lm[1], dO = hypot(hx - st.T[own * 3], hy - st.T[own * 3 + 1]), dX = hypot(hx - st.T[oth * 3], hy - st.T[oth * 3 + 1]); want *= (1 - sstep(K.ikn * sw, K.ikf * sw, dO)) * (dX < dO * .7 ? 0 : 1) } // a hand far from its arm's measured wrist (a wrong arm label, a held hand left behind) must not drag the arm across: on the owner's feed that swung the drawn elbows while the pose barely moved // hand.arm is anatomical, as wrist[0]/[1]
      st.hw[a] += (want - st.hw[a]) * (1 - exp(-dt * 8));
      if (hd && K.rch) { // the hand's wrist as a smooth path too (the hand tracker steps at its own frame rate; pulling the arm to the raw steps made the arms stutter)
        const Rh = st.rh[a] || (st.rh[a] = Recon(2, { delay: .5, blend: 1.5, kv: .7, jb: 3 })), x = [hd.lm[0] * asp, hd.lm[1]], lx = st.rhl[a];
        if (!lx || lx[0] !== x[0] || lx[1] !== x[1]) { let jump = !!hd.held !== !!st.rhh[a]; if (Rh.k && !jump) { Rh.eval(t, st.rhx, st.rhv); if (hypot(x[0] - st.rhx[0], x[1] - st.rhx[1]) > K.rchj * sw) jump = true }
          if (t - st.rht[a] > .5) Rh.reset(); Rh.push(t, feed.t, x, null, jump); st.rhl[a] = x; st.rhh[a] = !!hd.held; st.rht[a] = t } }
      if (K.rch && st.rh[a] && st.rh[a].k && t - st.rht[a] < .5) { st.rh[a].eval(t, st.rhx, st.rhv); st.lastHand[a] = [st.rhx[0], st.rhx[1]] } else if (hd) st.lastHand[a] = [hd.lm[0] * asp, hd.lm[1]]; if (st.hw[a] > .01 && st.lastHand[a]) { const [s, e, w] = a ? [12, 14, 16] : [11, 13, 15]; ik(O, s, e, w, st.lastHand[a], st.L[BI[e]] * kk, st.L[BI[w]] * kk, st.hw[a]) } }
    // torso frame, continuous yaw, lean, twist
    // the facing angle comes from the measurement-level yaw track (continuous through side and back views), critically damped: never jumps even when a depth reading flips
    const fr = frameOf(O); st.fr = fr; { const x = st.yM ?? yawOf(fr.f), e = x - st.yawU, w = 6 + 12 * sstep(.05, .6, abs(e)); for (let s2 = 0; s2 < steps; s2++) { st.yawV += (w * w * (x - st.yawU) - 2 * w * st.yawV) * h; st.yawU += st.yawV * h } }
    const yx = v => atan2(v[2], v[0]), syaw = yx(sub(O, 12, O, 11)), hyaw = yx(sub(O, 24, O, 23));
    S.yaw = st.yawU; S.twist = -wrap(syaw - hyaw); S.lean = atan2(-fr.d[0], fr.d[1]);
    // head: pose estimate from nose/ears/eyes in the torso frame, fused with the face mesh when it sees the face
    const em = [(O[21] + O[24]) / 2, (O[22] + O[25]) / 2, (O[23] + O[26]) / 2], ed = Math.max(1e-4, hypot(O[24] - O[21], O[25] - O[22], O[26] - O[23])), nz = [O[0] - em[0], O[1] - em[1], O[2] - em[2]];
    const relY = asin(cl(dot(nz, fr.x) / (.55 * ed), -1, 1)), ratio = -dot(nz, fr.d) / (.55 * ed), eyeL = sub(O, 5, O, 2);
    let hy = st.yawU + relY * 1.1, hp = asin(cl(ratio + st.head.pb, -1, 1)), hr = atan2(dot(eyeL, fr.d), dot(eyeL, fr.x)), hconf = sstep(.3, .8, (st.s[0] + st.s[7] + st.s[8]) / 3) * (age < .5 ? 1 : 0);
    const FH = feed && feed.head, fw = FH && FH.conf > .2 && (feed.t === undefined || FH.t === undefined || abs(feed.t - FH.t) < .4) ? sstep(.2, .7, FH.conf) : 0;
    if (fw > 0) { const fy = st.yawU + wrap(FH.yaw - st.yawU); if (fw > .6 && hconf > .5) st.head.pb += (cl(Math.sin(FH.pitch) - ratio, -.2, .9) - st.head.pb) * (1 - exp(-dt * .3)); hy += (fy - hy) * fw; hp += (FH.pitch - hp) * fw; hr += (FH.roll - hr) * fw }
    const H = st.head, tw = max(fw, hconf); if (!H.init) { H.y = hy; H.p = hp; H.r = hr; H.init = true }
    const relT = cl(wrap(hy - st.yawU), -1.5, 1.5); H.rel += ((tw > 0 ? relT : H.rel * .0) - H.rel) * (1 - exp(-dt * (tw > 0 ? 4 + 8 * tw : .8)));
    const hT = [st.yawU + H.rel, tw > 0 ? hp : H.p * (1 - (1 - exp(-dt * .8))), tw > 0 ? hr : H.r * exp(-dt * .8)];
    for (const [k, kv, x] of [['y', 'vy', hT[0]], ['p', 'vp', hT[1]], ['r', 'vr', hT[2]]]) { const w = 10 + 20 * sstep(.05, .5, abs(x - H[k])); for (let s = 0; s < steps; s++) { H[kv] += (w * w * (x - H[k]) - 2 * w * H[kv]) * h; H[k] += H[kv] * h } }
    S.head.yaw = H.y; S.head.pitch = H.p; S.head.roll = H.r;
    // out: lm space
    const fade = age < .15 ? 1 : exp(-(age - .15) / .6);
    for (let j = 0; j < N; j++) { S.j[j * 3] = O[j * 3] / asp; S.j[j * 3 + 1] = O[j * 3 + 1]; S.j[j * 3 + 2] = O[j * 3 + 2] / asp; S.c[j] = (.15 + .85 * st.s[j]) * fade }
    for (let a = 0; a < 2; a++) { const w = a ? 16 : 15; S.wrist[a][0] = S.j[w * 3]; S.wrist[a][1] = S.j[w * 3 + 1]; S.wrist[a][2] = S.j[w * 3 + 2]; if (st.hw[a] > .3) S.c[w] = max(S.c[w], st.hw[a]) }
    S.conf = ((S.c[11] + S.c[12]) / 2) * (.7 + .3 * (S.c[23] + S.c[24]) / 2); S.ok = age < 3; S.k = kk; S.swap = st.swap; S.flip = st.flip;
    const ay = abs(wrap(st.yawU)); S.view = ay < .6 ? 'front' : ay < 2.3 ? 'side' : 'back';
    return S }

  const api = { update, reset() { st = make() }, get state() { return st }, tune: K, BONES, MIR, Recon };
  G.BodySolver = api; if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
