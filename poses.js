// Poses: body-pose detectors on top of HandFeed + BodySolver, for effects that run only while a posture is held.
// Poses.update(feed, S, dt) -> P, once per drawn frame (S = BodySolver.update output, or null). Contract: side-session note handbots-summon.md.
//   P.summon[a] (a = anatomical arm: 0 left / pose 15, 1 right / pose 16, like S.wrist and hand.arm 'L'/'R') =
//     { on 0..1 (smoothed; enters after the pose is held ~0.35 s, leaves after ~0.4 s out of it), raw 0..1 (this frame's score),
//       palm [x,y,z] palm centre in body.lm space (x,y 0..1 mirrored, z like lm), wrist, elbow (same space),
//       up [x,y,z] unit palm normal (out of the palm; palm up -> [0,-1,0]), fwd unit forearm direction (elbow -> wrist),
//       roll (rad, continuous: 0 palm straight up, + palm turning outward / thumb side down, - turning in toward palm-down; same sense on both arms),
//       lift -1..1 (sine of the forearm's elevation: + hand above the elbow), open 0..1 (fist 0, flat 1), spread 0..1 (thumb-pinky spread),
//       speed (wrist, iso image units/s), elbowDeg, conf }
//   Round 2: three summon kinds per arm, only one at a time: P.summon[a].kind = 'tray' (A: elbow ~90, forearm forward, palm up) |
//     'offer' (B: whole arm straight out forward or to the side at about shoulder height, palm up) | 'stop' (C: arm straight out, hand bent up
//     ~90 at the wrist, fingers up, palm facing out along the arm). on/raw are for the arm's current kind (one gate per arm on the best kind's
//     score; a switch needs the new kind above enter and kindMargin over the current one for tIn s, then a {type:'kind', arm, kind, from} event).
//     P.summon[a].score = { tray, offer, stop } raw scores; P.summon[a].kinds[k] = the same fields with that kind's own on (cross-fades on a
//     switch), raw and roll. hand = unit wrist -> middle MCP. For 'stop', roll = the fingers around the forearm (0 straight up, + tilting outward),
//     push = wrist speed along fwd in shoulder widths/s (+ = away from the body); a fast thrust fires {type:'push', arm, v}. enter / leave carry kind.
//   Round 3: kind 'beam' = the same stop shape with the arm mostly in the image plane (3D angle from the camera axis > 49 deg, back to
//     'stop' below 41: hysteresis); any arm direction works (forward, sideways, a little behind, diagonal, across). The palm normal counts by
//     how face-on the hand is (edge-on / palm away / hand lost: the bent-up wrist implies palm out). Both carry dir (unit beam / push
//     direction, iso) and axDeg; push events carry kind. P.sword[a] = { on, raw (grip score), state, hilt [lm], blade (unit, iso), up (blade
//     flat normal), tip [lm, one forearm out], len (iso units), speed (tip image speed, iso units/s), conf }; events sword-on / sword-off /
//     slash {v sw/s, dir [x,y]}. Grip = closed fist, thumb on top, forearm level..50 deg up, in front of the body, away from the face, held
//     still 0.4 s (and 0.5 s after any fast motion: punches); leaves when the hand is held open 0.4 s, lost 2 s, or the arm hangs 1.2 s.
//   Round 4: events clap {v, at}, snap {arm, at}, throw {arm, v [iso units/s], speed sw/s, dir, at, delay}, pull-on / release {arm, dir,
//     stretch, at} / pull-off, wings-on / wings-off, point-on / point-off. P.pull = { on, state idle|armed|pulling, a, b (palms, lm), dist,
//     stretch (sw), dir (a -> b, iso) }; P.prayer = { on (wings 0..1), state, raw, held s, at, side (+1 put the cross screen-right), apart };
//     P.points[a] / P.point (the stronger) = { on, raw, state, arm, origin (index MCP, lm), tip, dir (iso), dir2 (image unit), flat (0 = at the camera) }.
//   up / fwd live in the isotropic image frame: x right on screen (mirrored, = anatomical right when facing the camera), y down,
//   z away from the camera (toward it negative); it is body.lm with x and z multiplied by the aspect (as BodySolver works inside).
//   P.events: this frame's [{ type: 'enter' | 'leave' | 'flick', arm, t, pose? }] (flick: a fast forearm jerk while summoning).
//   P.poses[name] = { on, raw, arm? } for summon (either arm) and the future poses: arms_t, arms_up, cross, prayer, point_fwd, shield, charge.
// Palm normal: cross(indexMCP - wrist, pinkyMCP - wrist) of the hand landmarks, iso frame. That frame is a mirror image of the real world
// (left-handed), so for an anatomical RIGHT hand the palm normal is -cross, for a LEFT hand +cross (checked in test/poses.test.mjs on
// fakehand.js's hands and on the owner's recording). Chirality comes from hand.arm (which arm the hand sits on), else hand.handed.
// Falls back to the pose's own hand points (15/17/19, 16/18/20) when the hand tracker has no hand on that arm.
// Pure JS, no DOM: runs in node (test/poses.test.mjs). Poses.debug: last features, gate states and counters for probes. Poses.tune: thresholds.
(function (G) {
  'use strict';
  const { abs, min, max, exp, hypot, atan2, acos, sqrt, PI } = Math, TAU = 2 * PI;
  const cl = (x, a, b) => min(b, max(a, x)), sstep = (a, b, x) => { const t = cl((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t) };
  const band = (lo0, lo1, hi1, hi0, x) => sstep(lo0, lo1, x) * (1 - sstep(hi1, hi0, x));
  const wrap = a => a - TAU * Math.round(a / TAU);
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => hypot(a[0], a[1], a[2]);
  const nrm = a => { const l = len(a); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0] };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const perp = (v, n) => sub(v, mul(n, dot(v, n)));
  const UP = [0, -1, 0];

  // thresholds (degrees where noted); see the contract for the pose itself
  const K = {
    elbowLo: [48, 62], elbowHi: [126, 146], // A tray: elbow bent ~60..125 (overlaps B's straight band a little, so a half-bent arm picks one, see kindMargin)
    liftLo: [-.62, -.42], liftHi: [.72, .88], // forearm from ~25 deg below horizontal to ~50 above (not hanging, not vertical)
    palmCos: [.47, .74], // palm normal within ~50 deg of straight up (soft 42..62)
    openLo: [.18, .42], // open-ish hand
    enter: .6, leave: .35, tIn: .35, tOut: .4, onTau: .1, // hysteresis gate
    flickW: 9, flickV: 6, flickGap: .4, // flick: forearm angular speed (rad/s) or wrist speed (shoulder widths/s)
    euroMin: 2.2, euroBeta: .6, // One Euro on the vectors
    // B offer: whole arm straight (elbow > ~150), shoulder -> wrist from ~30 deg below to ~45 above horizontal, forward or out to the side, palm up
    straightO: [128, 150], elevO: [-.66, -.46, .68, .82], // elev = sine of the shoulder -> wrist elevation
    // C stop: arm straight out, hand bent up ~90 at the wrist (angle forearm / wrist->middle MCP ~70..110), fingers up, palm normal along +fwd
    straightS: [130, 150], elevS: [-.62, -.42, .66, .8], wristCos: [.4, .6], handUp: [.4, .7], palmFwd: [.35, .65],
    pointK: .85, // B and C: an index-only point (point_fwd) scores x(1 - pointK)
    kindMargin: .12, // switching kinds while on: the new kind must beat the current one by this, above enter, for tIn seconds
    pushV: 1.8, pushTau: .05, pushGap: .5, pushD: .15, pushWin: .15, // C push event: palm speed along fwd (shoulder widths/s), smoothing, min gap, and moved >= pushD shoulder widths along fwd in the last pushWin s
    // Round 3: stop vs beam by the arm's angle from the camera axis (deg, 3D): beam when it is above sideHi, back to stop below sideLo (hysteresis), +-sideSoft
    sideLo: 41, sideHi: 49, sideSoft: 4,
    palmPrior: .85, // palm-out evidence when the palm normal is unreliable (hand edge-on to the camera, palm away, hand lost): the bent-up wrist implies it
    // sword grip: a closed fist, thumb on top, forearm level or raised, in front of the body, away from the face, held still gripT s
    gripEnter: .6, gripT: .4, gripOpen: [.18, .4], gripCurl: [1.2, 1.45], gripThumb: [.2, .5], gripLift: [-.5, -.25, .72, .9], // forearm from ~25 deg below level up to ~50 deg raised (a fist raised higher is a cheer / a wave, not a sword)
    gripFront: [.05, .3], gripFace: [.45, .75],
    gripStill: [.5, 1.0], gripSpin: [1.2, 2.5], gripFast: 2.5, gripCalm: .5, // still: wrist speed (sw/s); spin: forearm rad/s; fast motion (> gripFast sw/s, a punch) blocks the grip for gripCalm s
    swordOpen: .6, swordOut: .4, swordLost: 2, swordHang: 1.2, // the sword leaves after the hand is open > swordOpen for swordOut s, or lost swordLost s, or the arm hangs swordHang s
    swordTilt: .35, // blade = knuckle line (pinky -> index MCP) + swordTilt x the hand direction (tilts it forward over the fingers)
    slashV: 4.5, slashD: .45, slashWin: .15, slashGap: .3, slashTau: .03, // slash: blade tip speed > slashV sw/s and moved > slashD sw in slashWin s
  };
  function swordState() { return { state: false, ti: 0, to: 0, lost: 0, hang: 0, on: 0, fastT: -9, slashT: -9, blade: null, up: null, f0: null, hilt: null, lastTip: null, tv: 0, ring: [], wr: [],
    bl: Euro(3, 4, 2), ul: Euro(3, 4, 2), hp: Euro(3, 5, 3), n: 0 } }
  // minimal rotation taking unit a to unit b, applied to v
  function rotTo(a, b, v) { const k = cross(a, b), s = len(k), c = dot(a, b); if (s < 1e-6) return v.slice(); const u = mul(k, 1 / s), ang = atan2(s, c), co = Math.cos(ang), si = Math.sin(ang), kv = cross(u, v), kd = dot(u, v);
    return [0, 1, 2].map(i => v[i] * co + kv[i] * si + u[i] * kd * (1 - co)) }
  const KINDS = ['tray', 'offer', 'stop', 'beam'];
  const kObj = f => Object.fromEntries(KINDS.map(k => [k, f(k)]));

  // ---- One Euro filter on n values ----
  function Euro(n, mc, beta, dc = 1) {
    const x = new Float64Array(n), dx = new Float64Array(n); let init = false;
    const al = (c, dt) => { const r = 2 * PI * c * dt; return r / (r + 1) };
    return {
      reset() { init = false },
      f(v, dt, mcO) { if (!init) { for (let i = 0; i < n; i++) { x[i] = v[i]; dx[i] = 0 } init = true; return Array.from(x) }
        const ad = al(dc, dt); let sp = 0; for (let i = 0; i < n; i++) { dx[i] += ((v[i] - x[i]) / dt - dx[i]) * ad; sp += dx[i] * dx[i] }
        const a = al((mcO || mc) + beta * sqrt(sp), dt); for (let i = 0; i < n; i++) x[i] += (v[i] - x[i]) * a; return Array.from(x) } } }

  // ---- hysteresis gate: raw score -> on/off with hold times, smoothed on ----
  function Gate(o) {
    const g = { o: Object.assign({ enter: K.enter, leave: K.leave, tIn: K.tIn, tOut: K.tOut, tau: K.onTau }, o || {}), state: false, ti: 0, to: 0, on: 0, raw: 0, n: 0 };
    g.step = (raw, dt) => { const O = g.o; g.raw = raw; let ev = null;
      if (!g.state) { if (raw > O.enter) g.ti += dt; else g.ti = max(0, g.ti - dt * (raw < O.leave ? 3 : 1)); if (g.ti >= O.tIn) { g.state = true; g.ti = 0; g.to = 0; g.n++; ev = 'enter' } }
      else { if (raw < O.leave) g.to += dt; else g.to = max(0, g.to - dt * (raw > O.enter ? 3 : 1)); if (g.to >= O.tOut) { g.state = false; g.to = 0; g.ti = 0; ev = 'leave' } }
      g.on += ((g.state ? 1 : 0) - g.on) * (1 - exp(-dt / O.tau)); if (g.on < 1e-3) g.on = 0; if (g.on > .999) g.on = 1; return ev };
    return g }

  // per-kind on: each kind's smoothed on follows (gate on and this kind), so a kind switch cross-fades
  function kindOn(s, dt) { const a = 1 - exp(-dt / K.onTau); for (const k of KINDS) { let v = s.kon[k] + ((s.gate.state && s.kind === k ? 1 : 0) - s.kon[k]) * a; if (v < 1e-3) v = 0; if (v > .999) v = 1; s.kon[k] = v } }

  const POSES = ['arms_t', 'arms_up', 'cross', 'prayer', 'point_fwd', 'shield', 'charge'];
  function armState() {
    return { up: Euro(3, K.euroMin, K.euroBeta), fwd: Euro(3, K.euroMin, K.euroBeta), hd: Euro(3, K.euroMin, K.euroBeta), sc: Euro(4, 1.5, .3), pos: Euro(3, 3, 1.5), gate: Gate(),
      roll: 0, rollRaw: null, rollS: 0, rollSRaw: null, lastUp: null, upAge: 9, lastHd: null, lastW: null, lastWr: null, wring: [], spd: 0, w: 0, push: 0, pushD: 0, pushT: -9, lastFwd: null, flickT: -9,
      kind: 'tray', cand: null, kt: 0, kon: kObj(() => 0), side: false, out: null, f: {}, sword: swordState() } }
  function make() {
    const st = { t: 0, arm: [armState(), armState()], gates: {}, asp: 16 / 9,
      dbg: { frames: 0, src: 'none', f: [null, null], gates: {}, enters: [0, 0], kindEnters: kObj(() => [0, 0]), switches: [0, 0], pushes: [0, 0], onFrames: [0, 0], kindFrames: kObj(() => [0, 0]), poseOnFrames: {}, events: [],
        swordEnters: [0, 0], slashes: [0, 0], swordFrames: [0, 0], sw: [null, null], counts: {} } };
    for (const p of POSES) st.gates[p] = Gate({ tIn: .3, tOut: .35 });
    const blank = () => { const o = { on: 0, raw: 0, kind: 'tray', palm: [0, 0, 0], wrist: [0, 0, 0], elbow: [0, 0, 0], up: [0, -1, 0], fwd: [0, 0, -1], roll: 0, lift: 0, open: 0, spread: 0, speed: 0, push: 0, elbowDeg: 0, conf: 0, dir: [0, 0, -1], score: kObj(() => 0) };
      o.kinds = Object.fromEntries(KINDS.map(k => [k, Object.assign({}, o, { kind: k })])); return o };
    const blankS = () => ({ on: 0, raw: 0, state: false, hilt: [0, 0, 0], blade: [0, -1, 0], up: [1, 0, 0], tip: [0, 0, 0], len: 0, speed: 0, conf: 0 });
    const blankP = a => ({ on: 0, raw: 0, state: false, arm: a, origin: [0, 0, 0], tip: [0, 0, 0], dir: [0, 0, -1], dir2: [0, 0], flat: 0 });
    st.P = { t: 0, summon: [blank(), blank()], sword: [blankS(), blankS()], events: [], poses: { summon: { on: 0, raw: 0, arm: -1 } },
      pull: { on: 0, state: 'idle', a: [0, 0, 0], b: [0, 0, 0], dist: 0, stretch: 0, dir: [1, 0, 0] }, prayer: { on: 0, state: false, raw: 0, held: 0, at: [0, 0, 0], side: 1, apart: 0 },
      points: [blankP(0), blankP(1)], point: blankP(-1) };
    st.r4 = { arm: [r4Arm(), r4Arm()], clap: { ring: [], cand: null, lastT: -9, armed: true }, pull: { tog: 0, armT: -9, state: 'idle', minOpen: [1, 1], fast: [0, 0], lost: 0, low: 0, back: 0, last: null }, pr: { held: 0, wings: false, apartT: 0, on: 0 } };
    for (const p of POSES) st.P.poses[p] = { on: 0, raw: 0, arm: -1 };
    return st }
  let st = make();

  // ---- body joints in the iso frame, from S (preferred), else body.world (metres; same axes), else body.lm ----
  function joints(feed, S, asp) {
    const B = feed && feed.body && feed.body.lm && feed.body.lm.length >= 99 ? feed.body : null;
    if (S && S.ok && S.j && S.j.length >= 105 && S.conf > .15) {
      const J = S.j, C = S.c; return { src: 'S', p: j => [J[j * 3] * asp, J[j * 3 + 1], J[j * 3 + 2] * asp], c: j => C[j], lm: j => [J[j * 3], J[j * 3 + 1], J[j * 3 + 2]],
        hasNP: true, held: false } }
    if (!B) return null;
    const L = B.lm, V = B.vis || new Float32Array(33).fill(1), W = B.world && B.world.length >= 99 ? B.world : null;
    const vp = (A, j) => j === 33 ? mul(add(vp(A, 11), vp(A, 12)), .5) : j === 34 ? mul(add(vp(A, 23), vp(A, 24)), .5) : [A[j * 3], A[j * 3 + 1], A[j * 3 + 2]];
    const vc = j => j === 33 ? min(V[11], V[12]) : j === 34 ? min(V[23], V[24]) : V[j];
    const lm = j => vp(L, j);
    if (W) return { src: 'world', p: j => vp(W, j), c: vc, lm, held: !!B.held };
    return { src: 'lm', p: j => { const v = vp(L, j); return [v[0] * asp, v[1], v[2] * asp] }, c: vc, lm, held: !!B.held } }

  // the hand on anatomical arm a: hand.arm, else (no body) handedness
  function handOf(feed, a) {
    const hs = (feed && feed.hands) || [], want = a ? 'R' : 'L';
    let h = hs.find(q => q && q.lm && q.lm.length >= 63 && q.arm === want);
    if (!h && !hs.some(q => q && q.arm)) h = hs.find(q => q && q.lm && q.lm.length >= 63 && q.handed === (a ? 'Right' : 'Left'));
    return h || null }

  // palm normal of 21 hand landmarks (lm space, z like x) for an anatomical arm (0 L, 1 R): unit, iso frame
  function palmNormal(lm, a, asp) {
    const P = j => [lm[j * 3] * asp, lm[j * 3 + 1], lm[j * 3 + 2] * asp], w = P(0), i = sub(P(5), w), p = sub(P(17), w), c = cross(i, p), q = len(c) / max(1e-9, len(i) * len(p));
    return { n: nrm(mul(c, a ? -1 : 1)), q, r2: abs(c[2]) / max(1e-9, hypot(i[0], i[1]) * hypot(p[0], p[1])) } } // q: |sin| of the index/pinky angle (0 degenerate); r2: the same in the image plane (0 = hand edge-on: the normal rests on depth)
  // the same from pose points (wrist, pinky, index): in metres or iso, same axes
  function posePalm(J, a) {
    const w = J.p(a ? 16 : 15), p = sub(J.p(a ? 18 : 17), w), i = sub(J.p(a ? 20 : 19), w), c = cross(i, p), q = len(c) / max(1e-9, len(i) * len(p));
    return { n: nrm(mul(c, a ? -1 : 1)), q, r2: abs(c[2]) / max(1e-9, hypot(i[0], i[1]) * hypot(p[0], p[1])), c: min(J.c(a ? 16 : 15), J.c(a ? 18 : 17), J.c(a ? 20 : 19)) } }
  // finger openness / spread from hand landmarks (3D, iso)
  function fingers(lm, asp) {
    const P = j => [lm[j * 3] * asp, lm[j * 3 + 1], lm[j * 3 + 2] * asp], w = P(0), d = j => len(sub(P(j), w)), pl = max(1e-6, d(9));
    let o = 0; const ext = []; for (const [m, t] of [[5, 8], [9, 12], [13, 16], [17, 20]]) { const r = d(t) / max(1e-6, d(m)); ext.push(r); o += r }
    o /= 4; const open = sstep(1.12, 1.75, o), spread = sstep(.85, 1.9, len(sub(P(4), P(20))) / pl);
    const palm = mul(add(add(P(0), P(5)), add(add(P(9), P(13)), P(17))), .2), dir = nrm(sub(P(9), w));
    return { open, spread, ext, palm, pl, dir } }

  const F = {}; // scratch for the future poses

  // ---- Round 3 SWORD: the 'grip' gesture (closed fist, thumb on top, forearm level or raised, in front of the body, not at the face, held
  // still gripT s) -> sword-on; it stays through any swing until the hand is held open (or lost / the arm hangs); 'slash' on a fast blade tip.
  // Blade = the knuckle line (pinky MCP -> index MCP, out past the thumb) tilted forward over the fingers; while the hand landmarks are lost
  // (motion blur in a fast swing) it is carried rigidly with the forearm. All directions in the iso frame (as summon's up / fwd).
  function swordStep(X, P, D) {
    const { s, a, h, fg, pn, J, fwd, lift, wLm, Wr, El, swImg, locW, nose, asp, hdF, open, dt, blocked } = X, w = s.sword, t = st.t;
    // wrist speed over the last ~0.1 s (shoulder widths/s): averages tracker jitter, still sees a punch
    const wI = [wLm[0] * asp, wLm[1]], faN = nrm(sub(Wr, El)); w.wr.push([t, wI, faN]); while (w.wr.length > 2 && w.wr[1][0] <= t - .1) w.wr.shift(); const w0 = w.wr[0], wdt = t - w0[0];
    const sp = wdt > .03 ? hypot(wI[0] - w0[1][0], wI[1] - w0[1][1]) / wdt / max(swImg, .03) : 0; if (sp > K.gripFast) w.fastT = t;
    const spin = wdt > .03 ? acos(cl(dot(faN, w0[2]), -1, 1)) / wdt : 0; // forearm turn rate over the same window (rad/s)
    const live = h && fg && !h.held && (h.score ?? .9) > .4;
    const Hp = j => [h.lm[j * 3] * asp, h.lm[j * 3 + 1], h.lm[j * 3 + 2] * asp];
    let kl = null, bladeM = null, upM = null, g = 0, gf = null;
    if (live) { kl = nrm(sub(Hp(5), Hp(17))); bladeM = nrm(add(kl, mul(nrm(sub(Hp(9), Hp(0))), K.swordTilt))); upM = nrm(perp(pn.n, bladeM));
      const curled = 1 - sstep(K.gripCurl[0], K.gripCurl[1], max(...fg.ext)), fist = max((1 - sstep(K.gripOpen[0], K.gripOpen[1], fg.open)) * curled, h.gesture === 'Closed_Fist' ? .9 : 0);
      const tU = sstep(K.gripThumb[0], K.gripThumb[1], dot(kl, UP)), lF = band(...K.gripLift, lift), fz = sstep(K.gripFront[0], K.gripFront[1], locW[2]), hz = band(-1.1, -.8, 1.3, 1.6, locW[1]);
      const dFace = hypot((wLm[0] - nose[0]) * asp, wLm[1] - nose[1]) / max(swImg, .03), nF = sstep(K.gripFace[0], K.gripFace[1], dFace);
      const still = (1 - sstep(K.gripStill[0], K.gripStill[1], sp)) * (1 - sstep(K.gripSpin[0], K.gripSpin[1], spin)), calm = t - w.fastT > K.gripCalm ? 1 : 0;
      const xL = X.loc(J.p(15))[0], xR = X.loc(J.p(16))[0], crossed = xL > .02 && xR < -.02 ? 0 : 1; // forearms crossed in an X: not a grip
      g = fist * tU * lF * fz * hz * nF * still * calm * crossed * (blocked ? 0 : 1); gf = [fist, tU, lF, fz, hz, nF, still, calm, crossed].map(x => +x.toFixed(2)) }
    let ev = null;
    if (!w.state) { // hold time: grows above enter, decays below it (fast below .35), resets on fast motion; a hand drop for a frame or two keeps it
      if (t - w.fastT <= K.gripCalm) w.ti = 0; else if (!live) w.ti = max(0, w.ti - .5 * dt); else if (g > K.gripEnter) w.ti += dt; else w.ti = max(0, w.ti - dt * (g < .35 ? 3 : 1)); if (w.ti >= K.gripT) { w.state = true; w.ti = 0; w.to = 0; w.lost = 0; w.hang = 0; w.n++; ev = 'sword-on'; w.bl.reset(); w.ul.reset() } }
    else { if (live && open > K.swordOpen && h.gesture !== 'Closed_Fist') w.to += dt; else w.to = max(0, w.to - 2 * dt);
      w.lost = live ? 0 : w.lost + dt; w.hang = lift < -.75 && locW[1] > 1 ? w.hang + dt : 0;
      if (w.to >= K.swordOut || w.lost >= K.swordLost || w.hang >= K.swordHang) { w.state = false; w.ti = 0; ev = 'sword-off' } }
    w.on += ((w.state ? 1 : 0) - w.on) * (1 - exp(-dt / K.onTau)); if (w.on < 1e-3) w.on = 0; if (w.on > .999) w.on = 1;
    // blade: measured while the hand is seen (light One Euro: carried as one solid piece), else rotated with the forearm from the last seen
    let blade, upv;
    if (bladeM) { blade = nrm(w.bl.f(bladeM, dt)); upv = nrm(perp(w.ul.f(upM, dt), blade)); w.blade = blade; w.up = upv; w.f0 = fwd.slice() }
    else if (w.blade && w.f0) { blade = rotTo(w.f0, fwd, w.blade); upv = rotTo(w.f0, fwd, w.up) }
    else { blade = nrm(add(perp(UP, fwd), mul(fwd, .3))); upv = nrm(cross(fwd, blade)) }
    // hilt: the fist centre (lm space); without the hand, the pose's wrist pushed toward its hand points
    let hilt;
    if (live) { const m = [5, 9, 13, 17].reduce((q, j) => add(q, Hp(j)), [0, 0, 0]), c = add(mul(m, .9 / 4), mul(Hp(0), .1)); hilt = [c[0] / asp, c[1], wLm[2] + (c[2] - Hp(0)[2]) / asp] }
    else { const q = mul(add(J.lm(a ? 18 : 17), J.lm(a ? 20 : 19)), .5); hilt = add(wLm, mul(sub(q, wLm), .8)) }
    hilt = w.hp.f(hilt, dt);
    // tip: one forearm length out along the blade (image iso units); speed = its image-plane speed; slash on a fast swing
    const iso = v => [v[0] * asp, v[1], v[2] * asp], Lb = len(sub(iso(wLm), iso(X.eLm))), hI = iso(hilt), tipI = add(hI, mul(blade, Lb));
    let tv = 0, tdir = [0, 0]; if (w.lastTip) { const dx = tipI[0] - w.lastTip[0], dy = tipI[1] - w.lastTip[1]; tv = hypot(dx, dy) / dt } w.lastTip = tipI; w.tv += (tv - w.tv) * (1 - exp(-dt / K.slashTau));
    w.ring.push([t, tipI]); while (w.ring.length > 2 && w.ring[1][0] <= t - K.slashWin) w.ring.shift();
    const r0 = w.ring[0][1], mv = hypot(tipI[0] - r0[0], tipI[1] - r0[1]); if (mv > 1e-9) tdir = [(tipI[0] - r0[0]) / mv, (tipI[1] - r0[1]) / mv];
    const sws = max(swImg, .03), out = P.sword[a];
    if (ev) { P.events.push({ type: ev, arm: a, t }); if (ev === 'sword-on') D.swordEnters[a]++ }
    if (w.state && w.tv > K.slashV * sws && mv > K.slashD * sws && t - w.slashT > K.slashGap) { w.slashT = t; D.slashes[a]++; P.events.push({ type: 'slash', arm: a, v: +(w.tv / sws).toFixed(2), dir: tdir.map(x => +x.toFixed(3)), t }) }
    if (w.state) D.swordFrames[a]++;
    Object.assign(out, { on: w.on, raw: g, state: w.state, hilt, blade, up: upv, tip: [tipI[0] / asp, tipI[1], tipI[2] / asp], len: Lb, speed: w.tv, conf: live ? 1 : w.state ? max(0, 1 - w.lost / K.swordLost) : 0 });
    D.sw[a] = { g: +g.toFixed(2), gf, state: w.state, ti: +w.ti.toFixed(2), to: +w.to.toFixed(2), lost: +w.lost.toFixed(2), sp: +sp.toFixed(2), tv: +(w.tv / sws).toFixed(2), blade: blade.map(x => +x.toFixed(2)), kl: kl && kl.map(x => +x.toFixed(2)) } }
  function swordGone(s, a, P, dt) { const w = s.sword, o = P.sword[a]; if (w.state) { w.lost += dt; if (w.lost >= K.swordLost) { w.state = false; P.events.push({ type: 'sword-off', arm: a, t: st.t }) } } else w.ti = 0;
    w.on += ((w.state ? 1 : 0) - w.on) * (1 - exp(-dt / K.onTau)); if (w.on < 1e-3) w.on = 0; o.on = w.on; o.state = w.state; o.raw = 0; o.speed = 0; w.lastTip = null; w.ring = []; w.wr = [] }


  // ---- Round 4: clap, snap, throw, pull apart, prayer wings, point ray (see the Round 4 queue in handbots-summon.md) ----
  Object.assign(K, {
    clapD: .5, clapFrom: 1.0, clapV: 4, clapConfirm: .1, clapGap: .35, clapFace: [.35, .5], clapStay: 1.2, // palms seen facing each other (> clapFace[1]) within clapFace[0] s before contact // palms (image, shoulder widths) from > clapFrom to < clapD at > clapV sw/s; confirmed clapConfirm s later (no pass-through / crossing)
    snapPre: .35, snapIdx: .2, snapMidPre: 1.3, snapIdxOut: 1.8, snapPreT: .08, snapWin: .3, snapPost: .8, snapMid: 1.2, snapThumb: .8, snapGap: .5, // thumb-middle tips < snapPre palm sizes (index apart), then within snapWin s: tips > snapPost apart, middle curled, thumb out
    windZ: -.05, windX: .65, windY: [-1.3, .25], windEl: 125, windT: .1, windWin: .7, throwV: 7, throwExt: 30, throwFwd: .5, windFist: .2, throwOpen: .5, throwWait: .3, throwGap: .6, // wind-up: wrist at/behind the shoulder plane, elbow bent; throw: wrist > throwV sw/s, elbow opened, hand open
    pullD: .5, pullTog: .25, pullApart: .9, pullArmWin: 2, pullOpen: .4, pullFlick: 4, pullStay: 1.5, pullLost: .4, // pull apart: palms together pullTog s, then apart > pullApart sw; release = a hand opening by pullOpen, or flicking away
    wingsHold: .2, wingsApart: .9, wingsKeep: 2.5, // wings: the prayer held wingsHold s past its own enter; fold when the hands are > wingsApart sw apart for wingsKeep s
    pointIdx: [1.45, 1.75], pointRest: [1.25, 1.55], // index extended / the other fingers curled (tip/MCP distance ratios to the wrist)
  });
  function r4Arm() { return { windT: -9, windHold: 0, windEl: 180, peak: 0, peakV: null, pend: null, throwT: -9, lastW: null, v3: [0, 0, 0], spd3: 0, preDur: 0, preEnd: -9, snapT: -9, openHist: [], pt: Gate({ tIn: .25, tOut: .3, enter: .55, leave: .3 }) } }
  function round4(P, D, A, X, dt) {
    const R = st.r4, t = st.t, cnt = k => D.counts[k] = (D.counts[k] || 0) + 1, ev = e => { P.events.push(Object.assign(e, { t })); cnt(e.type) }, r3 = v => v.map(x => +x.toFixed(3));
    const asp = st.asp, iso2 = v => [v[0] * asp, v[1]], Hp = (h, j) => [h.lm[j * 3] * asp, h.lm[j * 3 + 1], h.lm[j * 3 + 2] * asp];
    // ---- per arm: snap, throw, point ----
    for (let a = 0; a < 2; a++) { const S = R.arm[a], X1 = A[a], o = P.points[a];
      if (!X || !X1) { S.lastW = null; S.spd3 = 0; S.pend = null; const g = o; S.pt.step(0, dt); g.on = S.pt.on; g.raw = 0; g.state = S.pt.state; continue }
      const { fg, h, live, swImg } = X1, sws = max(swImg, .03);
      // wrist velocity (3D, shoulder widths/s, in the J frame = iso image axes)
      const Wj = X1.Wj; let v = [0, 0, 0]; if (S.lastW) v = mul(sub(Wj, S.lastW), 1 / dt / X.sw); S.lastW = Wj; const k = 1 - exp(-dt / .04); S.v3 = add(S.v3, mul(sub(v, S.v3), k)); S.spd3 = len(S.v3);
      S.openHist.push([t, live ? X1.open : null]); while (S.openHist.length > 2 && S.openHist[1][0] < t - .5) S.openHist.shift();
      // SNAP (hand landmarks): thumb + middle tips pressed (index apart) >= snapPreT, then within snapWin: tips apart, middle curled into the palm, thumb out
      if (live) { const pl = max(1e-6, fg.pl), d = (i, j) => len(sub(Hp(h, i), Hp(h, j))) / pl, dTM = d(4, 12), dTI = d(4, 8), pc = mul(add(add(Hp(h, 0), Hp(h, 5)), add(Hp(h, 9), Hp(h, 17))), .25), dTP = len(sub(Hp(h, 4), pc)) / pl;
        const pre = dTM < K.snapPre && dTI > dTM + K.snapIdx && fg.ext[1] > K.snapMidPre, // middle tip on the thumb tip, the middle finger NOT curled in (pointing tucks the thumb over a curled middle)
          post = dTM > K.snapPost && fg.ext[1] < K.snapMid && dTP > K.snapThumb && fg.ext[0] < K.snapIdxOut; if (pre) S.snapShapeT = t;
        if (pre) S.preDur += dt; else { if (S.preDur >= K.snapPreT) S.preEnd = t; S.preDur = 0 }
        if (post && t - S.preEnd < K.snapWin && t - S.snapT > K.snapGap) { S.snapT = t; S.preEnd = -9; const c = mul(add(Hp(h, 4), Hp(h, 12)), .5); ev({ type: 'snap', arm: a, at: r3([c[0] / asp, c[1], X1.wLm[2]]) }) }
        D.f[a] && (D.f[a].snap = { dTM: +dTM.toFixed(2), dTI: +dTI.toFixed(2), dTP: +dTP.toFixed(2), mid: +fg.ext[1].toFixed(2), pre, post }) }
      // THROW: wind-up (wrist at / behind the shoulder plane, not low, elbow bent) then within windWin a fast wrist (> throwV sw/s) with the elbow opening
      // and the hand open (at the peak, or seen open within throwWait after it; a closed fist cancels: a punch)
      const rel = sub(X1.Wr, X1.Sh), wind = rel[2] < K.windZ && abs(rel[0]) < K.windX && rel[1] > K.windY[0] && rel[1] < K.windY[1] && X1.elbowDeg < K.windEl && X1.armC > .3; // wrist behind the shoulder plane, beside / above the shoulder (not out to the side), elbow bent
      if (live) { S.lastOpen = X1.open; S.lastOpenT = t } const opNow = live ? X1.open : t - (S.lastOpenT ?? -9) < .6 ? S.lastOpen : null; // the hand held / lost: its last look
      if (wind) { S.windHold += dt; if (opNow !== null) S.windOpen = max(S.windOpen ?? 0, opNow); if (S.windHold >= K.windT) { S.windT = t; S.windEl = min(S.windEl, X1.elbowDeg); S.windZ = min(S.windZ ?? 9, rel[2]) } } else S.windHold = 0;
      if (t - S.windT > K.windWin) { S.windEl = 180; S.windZ = 9; if (!wind) S.windOpen = null }
      const windOk = S.windOpen == null || S.windOpen > K.windFist; // a tight fist all through the wind-up is a hook / haymaker, not a throw
      if (S.spd3 > K.throwV && t - S.windT < K.windWin && X1.elbowDeg - S.windEl > K.throwExt && rel[2] - S.windZ > K.throwFwd && windOk) { /* fast, the elbow opening, the wrist come forward from behind the shoulder */ if (S.spd3 > S.peak) { S.peak = S.spd3; S.peakV = S.v3.slice(); S.peakAt = X1.wLm } }
      else if (S.peak > 0 && (S.spd3 < .85 * S.peak || t - S.windT >= K.windWin)) { // past the peak: release now if the hand is open, else wait for a look at it
        if (t - S.throwT > K.throwGap) S.pend = { t, v: S.peakV, at: S.peakAt, spd: S.peak }; S.peak = 0 }
      if (S.peak > 0 && S.spd3 > K.throwV && !(t - S.windT < K.windWin)) S.peak = 0;
      if (S.pend) { const seen = S.openHist.filter(q => q[0] >= S.pend.t - .05 && q[1] !== null), op = seen.length ? max(...seen.map(q => q[1])) : null;
        if (op !== null && op > K.throwOpen) { const vi = mul(S.pend.v, sws); ev({ type: 'throw', arm: a, v: r3(vi), speed: +S.pend.spd.toFixed(2), dir: r3(nrm(vi)), at: r3(S.pend.at), delay: +(t - S.pend.t).toFixed(2) }); S.throwT = t; S.pend = null; S.windT = -9 }
        else if (t - S.pend.t > K.throwWait || (live && X1.open < .25 && t - S.pend.t > .1)) { cnt('throw-cancel'); S.pend = null } }
      // POINT: index out, the other fingers curled, hand seen; ray = index MCP -> tip (iso), blended a little with the hand direction
      let pr = 0; if (live) { const ex = fg.ext; pr = sstep(K.pointIdx[0], K.pointIdx[1], ex[0]) * (1 - sstep(K.pointRest[0], K.pointRest[1], (ex[1] + ex[2] + ex[3]) / 3)); if (h.gesture === 'Pointing_Up') pr = max(pr, .9) }
      if (st.arm[a].sword.state || t - (S.snapShapeT ?? -9) < .4 || t - S.snapT < .6) pr = 0; // not while holding a sword or making a snap
      const pe = S.pt.step(pr, dt); if (pe) ev({ type: pe === 'enter' ? 'point-on' : 'point-off', arm: a });
      if (live) { const b = Hp(h, 5), tp = Hp(h, 8), dir = nrm(add(sub(tp, b), mul(sub(b, Hp(h, 0)), .3))), f2 = hypot(dir[0], dir[1]), zOf = q => X1.wLm[2] + (q[2] - Hp(h, 0)[2]) / asp;
        Object.assign(o, { origin: r3([b[0] / asp, b[1], zOf(b)]), tip: r3([tp[0] / asp, tp[1], zOf(tp)]), dir: r3(dir), dir2: f2 > 1e-6 ? [dir[0] / f2, dir[1] / f2] : [0, 0], flat: +f2.toFixed(3) }) }
      Object.assign(o, { on: S.pt.on, raw: pr, state: S.pt.state, arm: a });
      D.f[a] && (D.f[a].r4 = { wind, rel: r3(rel), windT: +(t - S.windT).toFixed(2), spd3: +S.spd3.toFixed(2), point: +pr.toFixed(2) }) }
    { const best = P.points[0].on >= P.points[1].on ? 0 : 1; Object.assign(P.point, P.points[best], { arm: P.points[best].on > 0 ? best : -1 }) }
    // ---- two hands ----
    const both = X && A[0] && A[1], pa = both ? A[0].palmRaw : null, pb = both ? A[1].palmRaw : null, sws = both ? max(A[0].swImg, .03) : .1;
    const d = both ? hypot((pb[0] - pa[0]) * asp, pb[1] - pa[1]) / sws : 9, order = both ? (pb[0] - pa[0]) * asp / sws : 0; // order: left arm's palm left of the right arm's (> 0), crossed < 0
    let face = null; if (both && A[0].live && A[1].live && A[0].up && A[1].up) { const lr = nrm([(pb[0] - pa[0]) * asp, pb[1] - pa[1], (pb[2] - pa[2]) * asp]), nL = A[0].up, nR = A[1].up; face = min(-dot(nL, nR), dot(nL, lr), -dot(nR, lr)) } // palms facing each other along the line between them
    // CLAP: from > clapFrom to < clapD fast, then confirmed clapConfirm s later: still close and the wrists not crossed (forearms crossing pass through)
    { const C = R.clap; C.ring.push([t, d, face, order]); while (C.ring.length > 2 && C.ring[1][0] < t - .45) C.ring.shift();
      if (d > .8) C.armed = true;
      if (!C.cand && C.armed && d < K.clapD && t - C.lastT > K.clapGap) { let tf = null; for (let i = C.ring.length - 1; i >= 0; i--) if (C.ring[i][1] > K.clapFrom) { tf = C.ring[i][0]; break }
        const fc = max(-1, ...C.ring.filter(q => q[0] > t - K.clapFace[0] && q[2] !== null).map(q => q[2])), ord = min(...C.ring.filter(q => q[0] > t - .3).map(q => q[3]));
        if (tf !== null) { const v = (K.clapFrom - K.clapD) / max(1e-3, t - tf); if (v > K.clapV) { if (fc > K.clapFace[1] && ord > -.15) C.cand = { t, v, at: [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2] }; else cnt('clap-reject') } } }
      if (C.cand && both) { C.cand.dMax = max(C.cand.dMax || 0, d); C.cand.oMin = min(C.cand.oMin ?? 9, order) }
      if (C.cand && t - C.cand.t >= K.clapConfirm) { // confirmed: the hands stayed close (no fly-through) and never crossed over in the window
        if (both && C.cand.dMax < K.clapStay && C.cand.oMin > -.15) { ev({ type: 'clap', v: +C.cand.v.toFixed(2), at: r3(C.cand.at) }); C.lastT = C.cand.t; C.armed = false } else cnt('clap-reject'); C.cand = null } }
    // PRAYER -> wings: the prayer pose held wingsHold s past its enter; fold when the hands are far apart for wingsKeep s
    { const W = R.pr, g = st.gates.prayer, o = P.prayer; W.held = g.state ? W.held + dt : 0;
      if (!W.wings && W.held >= K.wingsHold) { W.wings = true; W.apartT = 0; ev({ type: 'wings-on' }) }
      if (W.wings) { if (!g.state && (d > K.wingsApart || !both)) W.apartT += dt; else if (g.state) W.apartT = 0; if (W.apartT >= K.wingsKeep) { W.wings = false; ev({ type: 'wings-off' }) } }
      W.on += ((W.wings ? 1 : 0) - W.on) * (1 - exp(-dt / .25)); if (W.on < 1e-3) W.on = 0; if (W.on > .999) W.on = 1;
      const bx = X ? (X.J.lm(11)[0] + X.J.lm(12)[0]) / 2 : .5;
      Object.assign(o, { on: W.on, state: W.wings, raw: P.poses.prayer.raw, held: +W.held.toFixed(2), apart: +min(d, 9).toFixed(2), side: bx < .5 ? 1 : -1 }); if (both) o.at = r3(mul(add(pa, pb), .5)) }
    // PULL APART: palms together pullTog s -> armed; apart > pullApart within pullArmWin s at chest / shoulder height -> pulling (pull-on);
    // release = one hand opening by pullOpen above its lowest openness while pulling, or one hand flicking > pullFlick sw/s (the other still);
    // back together / hands dropped / lost -> pull-off with no release
    { const U = R.pull, o = P.pull;
      if (!both) { U.lost += dt; if (U.state === 'pulling' && U.lost > K.pullLost) { U.state = 'idle'; ev({ type: 'pull-off' }) } if (U.state === 'armed' && U.lost > K.pullLost) U.state = 'idle'; U.tog = 0 }
      else { U.lost = 0; const midY = (A[0].Wr[1] + A[1].Wr[1]) / 2, high = midY > -.8 && midY < .9, front = (A[0].Wr[2] + A[1].Wr[2]) / 2 > -.1;
        const calm = R.arm[0].spd3 < 1.5 && R.arm[1].spd3 < 1.5, facing = (face !== null && face > .3) || P.poses.prayer.raw > .4;
        if (U.state === 'pulling' && d < K.pullD) { U.back += dt; if (U.back > .15) { U.state = 'idle'; U.tog = 0; ev({ type: 'pull-off', why: 'together' }) } } else U.back = 0;
        if (d < K.pullD && high && front && calm && (facing || U.tog > 0)) { U.tog += dt; if (U.tog >= K.pullTog) { if (U.state === 'pulling') { U.state = 'armed'; ev({ type: 'pull-off', why: 'together' }) } else U.state = 'armed'; U.armT = t } } else U.tog = 0;
        if (U.state === 'armed' && t - U.armT > K.pullArmWin) U.state = 'idle';
        if (U.state === 'armed' && d > K.pullApart && high) { U.state = 'pulling'; U.minOpen = [A[0].open, A[1].open]; U.back = 0; ev({ type: 'pull-on' }) }
        if (U.state === 'pulling') { for (const a of [0, 1]) U.minOpen[a] = min(U.minOpen[a], A[a].live ? A[a].open : 1);
          let rel = -1; for (const a of [0, 1]) if (A[a].live && A[a].open - U.minOpen[a] > K.pullOpen && A[a].open > .55) rel = a;
          if (rel < 0) { const s0 = R.arm[0].spd3, s1 = R.arm[1].spd3; if (s0 > K.pullFlick && s1 < K.pullStay) rel = 0; else if (s1 > K.pullFlick && s0 < K.pullStay) rel = 1 }
          U.low = high ? 0 : U.low + dt;
          if (rel >= 0) { const from = rel ? pb : pa, to = rel ? pa : pb, dir = nrm([(to[0] - from[0]) * asp, to[1] - from[1], (to[2] - from[2]) * asp]); ev({ type: 'release', arm: rel, dir: r3(dir), stretch: +(d - K.pullD).toFixed(2), at: r3(from) }); U.state = 'idle' }
          else if (U.low > .3) { U.state = 'idle'; ev({ type: 'pull-off', why: 'dropped' }) } } }
      const on = U.state === 'pulling'; o.on += ((on ? 1 : 0) - o.on) * (1 - exp(-dt / .08)); if (o.on < 1e-3) o.on = 0; if (o.on > .999) o.on = 1; o.state = U.state;
      if (both) { o.a = r3(pa); o.b = r3(pb); o.dist = +d.toFixed(3); o.stretch = +max(0, d - K.pullD).toFixed(3); o.dir = r3(nrm([(pb[0] - pa[0]) * asp, pb[1] - pa[1], (pb[2] - pa[2]) * asp])) } }
    D.r4 = { d: +min(d, 9).toFixed(2), pull: R.pull.state, wings: R.pr.wings, clapCand: !!R.clap.cand } }

  function update(feed, S, dt) {
    dt = cl(+dt || 0, 1 / 240, .1); st.t += dt; const P = st.P, D = st.dbg; P.t = st.t; P.events = []; D.frames++;
    const asp = (feed && feed.aspect) || st.asp; st.asp = asp;
    const J = joints(feed, S, asp); D.src = J ? J.src : 'none';
    // torso frame (x anatomical left -> right, d down the spine, f toward the camera), shoulder width
    let fr = null, sw = 0, neck = null, conf = 0;
    if (J) { const l = J.p(11), r = J.p(12); neck = mul(add(l, r), .5); sw = len(sub(r, l)); conf = min(J.c(11), J.c(12)) * (J.held ? .5 : 1);
      let d = nrm(sub(J.p(34), neck)); if (!(len(d) > .5) || min(J.c(23), J.c(24)) < .2 && J.src !== 'S') d = [0, 1, 0];
      const x = nrm(perp(sub(r, l), d)); fr = { x, d, f: cross(d, x) } }
    const ok = J && sw > 1e-4 && conf > .2;
    const loc = v => [dot(sub(v, neck), fr.x) / sw, dot(sub(v, neck), fr.d) / sw, dot(sub(v, neck), fr.f) / sw]; // torso-local, shoulder widths
    const A = [];
    for (let a = 0; a < 2; a++) {
      const s = st.arm[a], o = P.summon[a], f = s.f, h = handOf(feed, a);
      if (!ok) { const ev = s.gate.step(0, dt); if (ev) P.events.push({ type: ev, arm: a, kind: s.kind, t: st.t }); kindOn(s, dt); o.on = s.gate.on; o.raw = 0; o.conf = 0; o.push = s.push = 0; s.wring = [];
        for (const k of KINDS) { o.kinds[k].on = s.kon[k]; o.kinds[k].raw = 0; o.score[k] = 0 } D.f[a] = null; A[a] = null; s.lastW = null; s.lastWr = null; swordGone(s, a, P, dt); continue }
      const [js, je, jw] = a ? [12, 14, 16] : [11, 13, 15], Sh = J.p(js), El = J.p(je), Wr = J.p(jw), ua = sub(El, Sh), fa = sub(Wr, El);
      const armC = min(J.c(je), J.c(jw)) * (J.held ? .5 : 1), elbowDeg = acos(cl(dot(nrm(mul(ua, -1)), nrm(fa)), -1, 1)) * 180 / PI;
      const fwd = s.fwd.f(nrm(fa), dt);
      // palm normal: hand landmarks, else the pose's hand points, else the last one for a moment
      let up = null, upC = 0, fg = null, upR = 0, pnH = null;
      if (h) { const pn = palmNormal(h.lm, a, asp); pnH = pn; fg = fingers(h.lm, asp); upC = sstep(.15, .4, pn.q) * cl((h.score ?? .9) / .6, 0, 1) * (h.held ? .25 : 1); if (upC > .05) { up = pn.n; upR = sstep(.15, .45, pn.r2) } }
      if (!up || upC < .3) { const pp = posePalm(J, a); const c = sstep(.2, .5, pp.q) * sstep(.3, .7, pp.c) * .6; if (c > upC && len(pp.n) > .5) { const r = sstep(.15, .45, pp.r2); upR = up ? (upR * upC + r * c) / (upC + c) : r; up = up ? nrm(add(mul(up, upC), mul(pp.n, c))) : pp.n; upC = max(upC, c) } }
      if (up) { s.lastUp = up; s.upAge = 0 } else { s.upAge += dt; if (s.lastUp && s.upAge < .4) { up = s.lastUp; upC = .3 * (1 - s.upAge / .4); upR = .5 } }
      const upF = up ? nrm(s.up.f(up, dt)) : (s.lastUp ? s.up.f(s.lastUp, dt) : [0, -1, 0]);
      const sc = s.sc.f([fg ? fg.open : h && /Open/.test(h.gesture || '') ? .8 : .5, fg ? fg.spread : .5, 0, 0], dt), open = cl(sc[0], 0, 1), spread = cl(sc[1], 0, 1);
      const lift = cl(-fwd[1], -1, 1), palmCos = dot(upF, UP);
      // roll around the forearm: reference = straight up (or the body's forward when the forearm is near vertical), thumb side = lateral
      let ref = perp(UP, fwd); if (len(ref) < .35) ref = add(ref, mul(perp(fr.f, fwd), .35 - len(ref))); ref = nrm(ref);
      const side = mul(cross(fwd, ref), a ? -1 : 1), np = perp(upF, fwd), rr = atan2(dot(np, side), dot(np, ref));
      if (s.rollRaw === null) s.roll = rr; else s.roll += wrap(rr - s.rollRaw); s.rollRaw = rr; if (s.roll > 1.5 * PI) s.roll -= TAU; if (s.roll < -1.5 * PI) s.roll += TAU;
      // positions (lm space): wrist, elbow from the solver/pose; palm from the hand
      const lmOf = v => J.src === 'world' ? null : [v[0] / asp, v[1], v[2] / asp];
      const wLm = J.src === 'world' ? J.lm(jw) : lmOf(Wr), eLm = J.src === 'world' ? J.lm(je) : lmOf(El);
      let palm; if (h && fg) palm = [fg.palm[0] / asp, fg.palm[1], wLm[2] + (fg.palm[2] / asp - h.lm[2])];
      else { const q = [jw, a ? 18 : 17, a ? 20 : 19].map(j => J.lm(j)); palm = mul(add(add(q[0], q[1]), q[2]), 1 / 3) } // the pose's hand points
      const palmRaw = palm; palm = s.pos.f(palm, dt);
      // speed (iso image units/s) and the flick
      const wIso = [wLm[0] * asp, wLm[1], wLm[2] * asp]; let v = 0; if (s.lastW) v = hypot(wIso[0] - s.lastW[0], wIso[1] - s.lastW[1]) / dt; s.lastW = wIso; s.spd += (v - s.spd) * (1 - exp(-dt / .06));
      let w = 0; if (s.lastFwd) w = acos(cl(dot(s.lastFwd, nrm(fa)), -1, 1)) / dt; s.lastFwd = nrm(fa); s.w += (w - s.w) * (1 - exp(-dt / .05));
      const l11 = J.lm(11), l12 = J.lm(12), swImg = hypot((l12[0] - l11[0]) * asp, l12[1] - l11[1]);
      // hand direction (wrist -> middle MCP): hand landmarks, else the pose's hand points (index / pinky), else the last one
      let hd = null, hdC = 0;
      if (fg && upC > .05) { hd = fg.dir; hdC = upC }
      else { const jp = a ? 18 : 17, ji = a ? 20 : 19, v = sub(mul(add(J.p(jp), J.p(ji)), .5), Wr); if (len(v) > 1e-6) { hd = nrm(v); hdC = .5 * sstep(.3, .7, min(J.c(jp), J.c(ji))) } }
      const hdF = hd ? nrm(s.hd.f(hd, dt)) : (s.lastHd || UP); if (hd) s.lastHd = hdF;
      // C's roll: the hand (fingers) around the forearm, 0 = fingers straight up, + = fingers tilting outward; same sense on both arms
      { const hp = perp(hdF, fwd), rr = atan2(dot(hp, side), dot(hp, ref)); if (s.rollSRaw === null) s.rollS = rr; else s.rollS += wrap(rr - s.rollSRaw); s.rollSRaw = rr; if (s.rollS > 1.5 * PI) s.rollS -= TAU; if (s.rollS < -1.5 * PI) s.rollS += TAU }
      // push: wrist speed along fwd, shoulder widths/s (+ = away from the body)
      { let pv = 0; if (s.lastWr) pv = dot(sub(Wr, s.lastWr), fwd) / dt / sw; s.lastWr = Wr; s.push += (pv - s.push) * (1 - exp(-dt / K.pushTau));
        const ring = s.wring; ring.push([st.t, Wr]); while (ring.length > 2 && ring[1][0] <= st.t - K.pushWin) ring.shift(); s.pushD = dot(sub(Wr, ring[0][1]), fwd) / sw }
      // ---- the three kinds' scores ----
      const mE = band(K.elbowLo[0], K.elbowLo[1], K.elbowHi[0], K.elbowHi[1], elbowDeg), mL = band(K.liftLo[0], K.liftLo[1], K.liftHi[0], K.liftHi[1], lift);
      const mP = sstep(K.palmCos[0], K.palmCos[1], palmCos), mO = sstep(K.openLo[0], K.openLo[1], open), mC = sstep(.15, .45, armC) * sstep(.1, .35, upC);
      const tray = mE * mL * mP * (.35 + .65 * mO) * mC;
      // the whole arm (shoulder -> wrist) in the torso frame: elevation, forward, outward
      const dA = nrm(sub(Wr, Sh)), dl = [dot(dA, fr.x), dot(dA, fr.d), dot(dA, fr.f)], elev = -dl[1], outw = dl[0] * (a ? 1 : -1);
      const mDir = sstep(-.45, -.2, dl[2]) * sstep(-.55, -.3, outw); // forward or out to the side; not behind the body, not far across it
      let pt = 0; if (fg) pt = sstep(1.45, 1.75, fg.ext[0]) * (1 - sstep(1.25, 1.55, (fg.ext[1] + fg.ext[2] + fg.ext[3]) / 3)); if (h && h.gesture === 'Pointing_Up') pt = max(pt, .9);
      const mPt = 1 - K.pointK * pt;
      const oS = sstep(K.straightO[0], K.straightO[1], elbowDeg), oV = band(...K.elevO, elev);
      const offer = oS * oV * mDir * mP * (.45 + .55 * mO) * mPt * mC; // a fist cannot start B but keeps it (the vortex pulls down into an orb)
      // C stop / beam: arm straight out in ANY direction (3D), hand bent up ~90 at the wrist, palm out along the arm. The palm normal is
      // trusted by how face-on the hand is to the camera (upR); edge-on (arm sideways) or palm away / hand lost, the bent-up wrist implies
      // palm out (palmPrior), and only a confident palm-toward-the-body reading vetoes it.
      const hf = dot(hdF, fwd), sS = sstep(K.straightS[0], K.straightS[1], elbowDeg), sV = band(...K.elevS, elev), sW = band(-K.wristCos[1], -K.wristCos[0], K.wristCos[0], K.wristCos[1], hf);
      const pf = dot(upF, fwd), rel = upC * (.35 + .65 * upR), velo = upC * (.6 + .4 * upR);
      const sU = sstep(K.handUp[0], K.handUp[1], dot(hdF, UP)), sF = (rel * sstep(K.palmFwd[0], K.palmFwd[1], pf) + (1 - rel) * K.palmPrior) * (1 - sstep(.3, .7, -pf) * velo), sC = sstep(.15, .45, armC) * sstep(.1, .35, max(upC, hdC));
      const mDirS = sstep(-.7, -.45, dl[2]) * sstep(-.85, -.6, outw); // any direction out from the body: forward, sideways (a little behind ok), diagonal, across the front
      const baseS = sS * sV * mDirS * sW * sU * sF * (.25 + .75 * mO) * mPt * sC;
      // split by the arm's angle from the camera axis (3D shoulder -> wrist, blended with the forearm): toward / away from the camera = stop, in the image plane = beam
      const dAx = nrm(add(dA, fwd)), axDeg = acos(cl(abs(dAx[2]), 0, 1)) * 180 / PI; s.side = axDeg > (s.side ? K.sideLo : K.sideHi);
      const cS = s.side ? K.sideLo : K.sideHi, fS = 1 - sstep(cS - K.sideSoft, cS + K.sideSoft, axDeg), stop = baseS * fS, beam = baseS * (1 - fS);
      const SC = { tray, offer, stop, beam }, best = KINDS.reduce((b, k) => SC[k] > SC[b] ? k : b, 'tray'), raw = SC[best];
      // one gate per arm on the best kind's score (enter / leave as before); the kind is the best one at enter, and switches only when another
      // kind beats it by kindMargin, above enter, for tIn seconds (so a half-bent arm between A and B does not flicker)
      swordStep({ s, a, h, fg, pn: pnH, J, fwd, lift, wLm, eLm, Wr, El, swImg, locW: loc(Wr), loc, nose: J.lm(0), asp, hdF, open, dt, blocked: s.gate.state || st.r4.pull.state !== 'idle' }, P, D);
      const ev = s.gate.step(s.sword.state ? 0 : raw, dt);
      if (ev === 'enter') { s.kind = best; s.cand = null; s.kt = 0; D.enters[a]++; D.kindEnters[best][a]++ }
      else if (s.gate.state) {
        if (best !== s.kind && SC[best] > K.enter && SC[best] > SC[s.kind] + K.kindMargin) { if (s.cand !== best) { s.cand = best; s.kt = 0 } s.kt += dt;
          if (s.kt >= K.tIn) { const from = s.kind; s.kind = best; s.cand = null; s.kt = 0; D.switches[a]++; D.kindEnters[best][a]++; P.events.push({ type: 'kind', arm: a, kind: best, from, t: st.t }) } }
        else { s.kt = max(0, s.kt - 2 * dt); if (s.kt === 0) s.cand = null } }
      if (ev) P.events.push({ type: ev, arm: a, kind: s.kind, t: st.t });
      kindOn(s, dt);
      if (s.gate.state && s.kind !== 'stop' && s.kind !== 'beam' && st.t - s.flickT > K.flickGap && (s.w > K.flickW || s.spd > K.flickV * max(swImg, .05))) { s.flickT = st.t; P.events.push({ type: 'flick', arm: a, kind: s.kind, t: st.t }) }
      if (s.gate.state && (s.kind === 'stop' || s.kind === 'beam') && s.push > K.pushV && s.pushD > K.pushD && st.t - s.pushT > K.pushGap) { s.pushT = st.t; D.pushes[a]++; P.events.push({ type: 'push', arm: a, kind: s.kind, v: +s.push.toFixed(2), t: st.t }) }
      const rollK = k => k === 'stop' || k === 'beam' ? s.rollS : s.roll, dirB = nrm(add(mul(fwd, .6), mul(dA, .4)));
      Object.assign(o, { on: s.gate.on, raw, kind: s.kind, palm, wrist: wLm, elbow: eLm, up: upF, fwd, hand: hdF, roll: rollK(s.kind), lift, open, spread, speed: s.spd, push: s.push, elbowDeg, conf: armC * upC, dir: dirB, axDeg });
      for (const k of KINDS) { o.score[k] = SC[k]; Object.assign(o.kinds[k], o, { kind: k, on: s.kon[k], raw: SC[k], roll: rollK(k), kinds: undefined, score: undefined }) }
      if (s.gate.state) { D.onFrames[a]++; D.kindFrames[s.kind][a]++ }
      const r2 = x => +x.toFixed(2);
      D.f[a] = { src: J.src, hand: h ? (h.held ? 'held' : 'live') : 'none', kind: s.kind, elbowDeg: +elbowDeg.toFixed(1), lift: r2(lift), elev: r2(elev), palmCos: r2(palmCos), palmFwd: r2(pf), upR: r2(upR), axDeg: r2(axDeg), side: s.side, handFwd: r2(hf), handUp: r2(dot(hdF, UP)), point: r2(pt),
        up: upF.map(r2), fwd: fwd.map(r2), roll: r2(s.roll), rollS: r2(s.rollS), open: r2(open), spread: r2(spread), push: r2(s.push), pushD: r2(s.pushD), upC: r2(upC), hdC: r2(hdC), armC: r2(armC),
        m: [mE, mL, mP, mO, mC].map(r2), mo: [oS, oV, mDir, mP, mO, mPt, mC].map(r2), ms: [sS, sV, mDirS, sW, sU, sF, mO, mPt, sC].map(r2), sc: { tray: r2(tray), offer: r2(offer), stop: r2(stop), beam: r2(beam) }, raw: r2(raw), on: r2(s.gate.on), state: s.gate.state };
      A[a] = { Sh: loc(Sh), El: loc(El), Wr: loc(Wr), elbowDeg, dir: nrm(sub(Wr, Sh)), fwd, up: up ? upF : null, upC, fg, h, armC, palmRaw, wLm, open, pt, swImg, Wj: Wr, live: !!(h && fg && !h.held) } }
    // summon, either arm
    const ps = P.poses.summon; ps.on = max(P.summon[0].on, P.summon[1].on); ps.raw = max(P.summon[0].raw, P.summon[1].raw); ps.arm = P.summon[0].on >= P.summon[1].on ? (ps.on > 0 ? 0 : -1) : 1;
    // ---- future poses (not wired to effects yet) ----
    const raws = {}, arms = {};
    if (ok && A[0] && A[1]) {
      const [L, R] = A, nose = loc(J.p(0)), noseC = J.c(0), fL = d => [dot(d, fr.x), dot(d, fr.d), dot(d, fr.f)], dLoc = [fL(L.dir), fL(R.dir)], fwdLoc = [fL(L.fwd), fL(R.fwd)];
      const c2 = sstep(.15, .45, min(L.armC, R.armC)), pf = D.pf = {}, fac = (nm, ...m) => { pf[nm] = m.map(x => +x.toFixed(2)); return m.reduce((a, b) => a * b, 1) }; // D.pf: each pose's factors, for probes
      // T-pose: both arms straight, out to the sides, horizontal
      raws.arms_t = c2 * min(...[0, 1].map(a => sstep(135, 158, A[a].elbowDeg) * sstep(.72, .9, dLoc[a][0] * (a ? 1 : -1)) * (1 - sstep(.35, .55, abs(dLoc[a][1])))));
      // both hands above the head
      const headY = noseC > .3 ? nose[1] : -.75; raws.arms_up = c2 * min(...[0, 1].map(a => sstep(.05, .35, headY - A[a].Wr[1]) * sstep(-.1, .2, -A[a].El[1])));
      // forearms crossed in an X in front of the chest: each wrist past the midline, elbows on their own side, at chest height, in front
      raws.cross = c2 * sstep(.02, .2, L.Wr[0]) * sstep(.02, .2, -R.Wr[0]) * sstep(.0, .2, -L.El[0]) * sstep(.0, .2, R.El[0]) * band(-.3, .05, 1.3, 1.6, (L.Wr[1] + R.Wr[1]) / 2) * sstep(-.25, .05, (L.Wr[2] + R.Wr[2]) / 2);
      // prayer: wrists together on the midline in front of the chest, palms facing each other
      { const dw = len(sub(L.Wr, R.Wr)), mid = mul(add(L.Wr, R.Wr), .5), pfc = L.up && R.up ? 1 - sstep(-.6, -.2, dot(L.up, R.up)) : .7;
        let tips = .7; if (L.h && R.h && L.fg && R.fg) { const t = (h, j) => [h.lm[j * 3] * asp, h.lm[j * 3 + 1], h.lm[j * 3 + 2] * asp]; tips = 1 - sstep(.35, .7, len(sub(t(L.h, 12), t(R.h, 12))) / max(1e-6, (L.fg.pl + R.fg.pl) / 2)) }
        raws.prayer = fac('prayer', c2, 1 - sstep(.3, .55, dw), 1 - sstep(.2, .4, abs(mid[0])), band(-.35, -.05, .75, .95, mid[1]), sstep(-.3, 0, mid[2]), .4 + .6 * pfc, .5 + .5 * tips, L.fg && R.fg ? sstep(.25, .55, -(L.fg.dir[1] + R.fg.dir[1]) / 2) : .7, band(25, 40, 135, 150, (L.elbowDeg + R.elbowDeg) / 2)) }
      // point forward: one arm straight toward the camera, index out, the other fingers curled
      { let best = 0, ba = -1; for (let a = 0; a < 2; a++) { const X = A[a]; let idx = .45; if (X.fg) idx = sstep(1.45, 1.75, X.fg.ext[0]) * (1 - sstep(1.25, 1.55, (X.fg.ext[1] + X.fg.ext[2] + X.fg.ext[3]) / 3)); if (X.h && X.h.gesture === 'Pointing_Up') idx = max(idx, .9);
          const r = sstep(.15, .45, X.armC) * sstep(140, 160, X.elbowDeg) * sstep(.45, .72, dLoc[a][2]) * idx; if (r > best) { best = r; ba = a } } raws.point_fwd = best; arms.point_fwd = ba }
      // shield: forearm vertical in front of the face, palm out to the camera
      { let best = 0, ba = -1; for (let a = 0; a < 2; a++) { const X = A[a], fy = -fwdLoc[a][1], hx = abs(X.Wr[0] - (noseC > .3 ? nose[0] : 0)), hy = X.Wr[1] - headY, palmOut = X.up ? sstep(.3, .65, dot(X.up, fr.f)) : 0;
          const r = sstep(.15, .45, X.armC) * sstep(.6, .85, fy) * (1 - sstep(.45, .75, hx)) * band(-.75, -.45, .35, .65, hy) * palmOut * (X.fg ? .5 + .5 * sstep(.25, .5, X.fg.open) : .8) * (1 - sstep(150, 165, X.elbowDeg)); if (r > best) { best = r; ba = a } } raws.shield = best; arms.shield = ba }
      // charge: both hands cupped together beside one hip
      { const dw = len(sub(L.Wr, R.Wr)), mid = mul(add(L.Wr, R.Wr), .5), hipY = loc(J.p(34))[1], pfc = L.up && R.up ? 1 - sstep(-.4, .1, dot(L.up, R.up)) : .7, cup = L.fg && R.fg ? band(.1, .3, .85, .97, (L.fg.open + R.fg.open) / 2) : .7;
        raws.charge = fac('charge', c2, 1 - sstep(.45, .75, dw), band(-.55, -.3, .3, .55, mid[1] - hipY), sstep(.06, .22, abs(mid[0])), .4 + .6 * pfc, .75 + .25 * cup); arms.charge = mid[0] < 0 ? 0 : 1 } }
    for (const p of POSES) { const g = st.gates[p], r = raws[p] || 0, ev = g.step(r, dt), o = P.poses[p]; o.on = g.on; o.raw = r; o.arm = arms[p] ?? -1;
      if (ev) P.events.push({ type: ev, pose: p, arm: o.arm, t: st.t }); if (g.state) D.poseOnFrames[p] = (D.poseOnFrames[p] || 0) + 1; D.gates[p] = +r.toFixed(2) }
    round4(P, D, A, ok ? { J, fr, sw, loc, asp } : null, dt);
    if (P.events.length) { D.events.push(...P.events.map(e => Object.assign({}, e, { t: +e.t.toFixed(2) }))); if (D.events.length > 40) D.events.splice(0, D.events.length - 40) }
    D.on = [+P.summon[0].on.toFixed(2), +P.summon[1].on.toFixed(2)]; D.kind = [P.summon[0].kind, P.summon[1].kind]; D.t = +st.t.toFixed(2);
    return P }

  const api = { update, reset() { st = make() }, get debug() { return st.dbg }, get state() { return st }, tune: K, POSES, KINDS, _palmNormal: palmNormal, _fingers: fingers };
  G.Poses = api; if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
