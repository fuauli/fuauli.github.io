// A pretend hand for tests without a camera: ?fake=1 (cycles gestures) or ?fake=open|fist|point|pinch|two (two open hands) | twocycle (two hands cycling gestures) | body | bodyfull | bodycycle (a pretend person: HandFeed.body, 33 pose points) | turn (a person turning 360, head turning and nodding) | side (side-on).
// It fills the same object the camera tracker fills (see CONTRACT in README): window.HandFeed = { hands: [...], t, aspect }.
// Landmark order is MediaPipe's: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky.
(() => {
  const q = new URLSearchParams(location.search).get('fake'); if (!q) return;
  const out = window.HandFeed = window.HandFeed || { hands: [], t: 0, aspect: 16 / 9, source: 'fake' }, jank = new URLSearchParams(location.search).get('jank') === '1';
  // ?jank=1: frames reach the page like a real tracker under load: 40-70 ms late, 30-120 ms apart, now and then a 150-260 ms stall then a bunch, ~6% of frames lose the hands
  const feed = jank ? { hands: [], t: 0, aspect: out.aspect, source: 'fake' } : out, ring = []; let nextT = 0, lat = .05;
  // finger bases in hand units (wrist at 0, palm up = -y in image space), length of each of 3 bones
  const F = [[-.34, -.30, [.27, .22, .19], -.95], [-.20, -.92, [.40, .24, .20], -.20], [0, -.96, [.44, .27, .21], 0], [.19, -.90, [.40, .25, .20], .17], [.35, -.78, [.31, .20, .18], .34]];
  const build = (cx, cy, s, curls, spin, mirror) => { const lm = new Float32Array(63); const put = (j, x, y, z) => { const c = Math.cos(spin), n = Math.sin(spin); lm[j * 3] = cx + (x * c - y * n) * s * mirror / feed.aspect; lm[j * 3 + 1] = cy + (x * n + y * c) * s; lm[j * 3 + 2] = z * s }; put(0, 0, 0, 0);
    F.forEach(([bx, by, L, a], f) => { let x = bx * .55, y = by * .55 + (f ? 0 : .2), z = 0, g = 0; const thumb = f === 0; if (thumb) { x = -.18; y = -.18 }
      put(1 + f * 4, x, y, z); for (let b = 0; b < 3; b++) { g += curls[f] * (b ? 1.15 : .75); const dx = Math.sin(a) * Math.cos(g), dy = -Math.cos(a) * Math.cos(g), dz = -Math.sin(g); x += dx * L[b] * (thumb ? .9 : 1); y += dy * L[b]; z += dz * L[b]; put(2 + f * 4 + b, x, y, z) } }); return lm };
  const G = { open: [0, 0, 0, 0, 0], fist: [1.1, 1.35, 1.35, 1.35, 1.35], point: [.9, 0, 1.35, 1.35, 1.35], pinch: [.55, .75, .1, .1, .1], victory: [1, 0, 0, 1.35, 1.35] };
  const NAME = { open: 'Open_Palm', fist: 'Closed_Fist', point: 'Pointing_Up', pinch: 'None', victory: 'Victory' };
  const seq = ['open', 'point', 'pinch', 'fist', 'open', 'victory'];
  // FAST MOVES (round 4): ?fake=fastpunch (both fists punching at the camera, ~6 m/s), fastwave (both arms waving fast, 3 Hz), dance (steps, sways, a full spin every 6 s, arm swings, knees).
  // A person in body units (shoulder half-width .42, 1 unit = .45 m, +z toward the camera), turned by th and drawn like 'turn': lm + vis + world + head + hands at the wrists.
  const FASTM = ['fastpunch', 'fastwave', 'dance'];
  const ik = (S, W, a, b, pole) => { let d = [W[0] - S[0], W[1] - S[1], W[2] - S[2]], l = Math.hypot(...d); const m = (a + b) * .985; if (l > m) { d = d.map(v => v / l * m); l = m } const u = d.map(v => v / l), x = (l * l + a * a - b * b) / (2 * l), h = Math.sqrt(Math.max(0, a * a - x * x)), pd = pole[0] * u[0] + pole[1] * u[1] + pole[2] * u[2]; let q = pole.map((v, i) => v - u[i] * pd); const ql = Math.hypot(...q) || 1; q = q.map(v => v / ql); return [[S[0] + u[0] * x + q[0] * h, S[1] + u[1] * x + q[1] * h, S[2] + u[2] * x + q[2] * h], [S[0] + d[0], S[1] + d[1], S[2] + d[2]]] };
  const fast = t => { const A = feed.aspect, dn = q === 'dance', u = dn ? .2 : .3, sy = dn ? .3 : .36, ease = x => x * x * (3 - 2 * x); let cx = .5, by = 0, th = 0; const hr = .25 * Math.sin(t * 1.7), nod = .12 * Math.sin(t * 2.3), rl = .1 * Math.sin(t * 1.9), fist = [0, 0], W = [], pole = o => [o * .6, .8, -.5];
    if (q === 'fastpunch') { th = .12 * Math.sin(t * 2.2); for (const s of [0, 1]) { const o = s ? 1 : -1, p = (t + s * .225) % .45, e = p < .075 ? Math.sin(p / .075 * Math.PI / 2) : p < .22 ? Math.cos((p - .075) / .145 * Math.PI / 2) ** 2 : 0; fist[s] = 1; th += .1 * e * -o; W[s] = [o * (.3 - .2 * e), .45 - .38 * e, .45 + .55 * e] } }
    else if (q === 'fastwave') { th = .1 * Math.sin(t * .9); for (const s of [0, 1]) { const o = s ? 1 : -1, a = t * Math.PI * 2 * 3 + s * Math.PI; W[s] = [o * (.75 + .4 * Math.sin(a)), -.5 + .2 * Math.cos(a * 2), .2 + .15 * Math.cos(a)] } }
    else { const ph = t * Math.PI * 2 * .9, sp = t % 6, spin = sp > 4.6 && sp < 5.8 ? ease((sp - 4.6) / 1.2) * Math.PI * 2 : 0; cx = .5 + .13 * Math.sin(ph); by = .05 * Math.abs(Math.sin(ph)); th = .7 * Math.sin(t * Math.PI * 2 * .45) + spin;
      for (const s of [0, 1]) { const o = s ? 1 : -1, a = t * Math.PI * 2 * 1.8 + (s ? Math.PI : 0); W[s] = [o * (.4 + .35 * Math.sin(a)), .35 - .75 * Math.max(0, Math.sin(a + 1)), .35 + .4 * Math.cos(a)] } }
    const c = Math.cos(th), sn = Math.sin(th), J = [];
    const face = (j, x, y, z) => { let a = x, b = y + .5, e = z; [b, e] = [b * Math.cos(nod) - e * Math.sin(nod), b * Math.sin(nod) + e * Math.cos(nod)]; [a, e] = [a * Math.cos(hr) + e * Math.sin(hr), -a * Math.sin(hr) + e * Math.cos(hr)]; J[j] = [a, b - .5 + by, e] };
    face(0, 0, -.47, .22); [[1, -.03], [2, -.06], [3, -.09], [4, .03], [5, .06], [6, .09]].forEach(([j, d]) => face(j, d, -.53, .17)); face(7, -.19, -.5, 0); face(8, .19, -.5, 0); face(9, -.05, -.39, .18); face(10, .05, -.39, .18);
    J[11] = [-.42, by, 0]; J[12] = [.42, by, 0]; for (const s of [0, 1]) { const o = s ? 1 : -1, [E, Wc] = ik(J[11 + s], [W[s][0], W[s][1] + by, W[s][2]], .55, .5, pole(o)); J[13 + s] = E; J[15 + s] = Wc;
      J[17 + s] = [Wc[0] + .03 * o, Wc[1] + .12, Wc[2]]; J[19 + s] = [Wc[0], Wc[1] + .14, Wc[2]]; J[21 + s] = [Wc[0] - .03 * o, Wc[1] + .1, Wc[2] + .03] }
    J[23] = [-.26, 1 + by, 0]; J[24] = [.26, 1 + by, 0]; for (const s of [0, 1]) { const o = s ? 1 : -1, lf = dn ? .35 * Math.max(0, Math.sin(t * Math.PI * 2 * .9 + s * Math.PI)) : 0; J[25 + s] = [.25 * o, 1.95 + by - lf * .4, lf * .8]; J[27 + s] = [.24 * o, 2.85 + by - lf, lf * .2 - .1]; J[29 + s] = [.23 * o, 2.93 + by - lf, lf * .2 - .18]; J[31 + s] = [.3 * o, 2.97 + by - lf, lf * .2 + .08] }
    const lm = new Float32Array(99), vis = new Float32Array(33), world = new Float32Array(99);
    J.forEach(([x, y, z], j) => { const wx = x * c + z * sn, wz = -x * sn + z * c; lm[j * 3] = cx + wx * u / A; lm[j * 3 + 1] = sy + y * u; lm[j * 3 + 2] = -wz * u; world[j * 3] = wx * .45; world[j * 3 + 1] = (y - 1) * .45; world[j * 3 + 2] = -wz * .45;
      const lat = j >= 11 ? (j % 2 ? -1 : 1) : 0, f = j < 11 ? Math.cos(th + hr) : -lat * sn; vis[j] = j < 11 ? (f > 0 ? .97 : .35) : Math.max(.6, Math.min(.99, .8 + .4 * f)); if (!dn && j >= 25) vis[j] = .06; if (lm[j * 3 + 1] > 1.02) vis[j] = Math.min(vis[j], .1) });
    const fc = Math.cos(th + hr); feed.head = fc > .25 ? { yaw: Math.atan2(Math.sin(th + hr), fc), pitch: nod, roll: rl, mouth: 0, blinkL: 0, blinkR: 0, conf: .9, t } : null;
    feed.body = { lm, vis, world, t }; feed.hands = [];
    if (c > .35) for (const sd of [0, 1]) { const x = lm[(15 + sd) * 3], y = lm[(15 + sd) * 3 + 1], wz = -lm[(15 + sd) * 3 + 2] / u, f = fist[sd] > .5; feed.hands.push({ lm: build(x, y + .02, .33 * u * (1 + .45 * Math.max(-.5, wz)), f ? G.fist : G.open, .2 * (sd ? 1 : -1), sd ? 1 : -1), handed: sd ? 'Right' : 'Left', gesture: f ? 'Closed_Fist' : 'Open_Palm', score: .9, pinch: 0, arm: sd ? 'R' : 'L' }) } };
  // ---- SUMMON / POSES block (pose agent; poses.js and test/poses.test.mjs use the same person) ----
  // ?fake=summon: the right arm holds the summon pose (elbow ~90 deg, forearm forward, palm up) while the wrist slowly rolls, the forearm lifts and
  // lowers and the fingers open and close; the left arm hangs. summon2: both arms. poses: cycles rest, summon, arms_t, arms_up, cross, prayer,
  // point_fwd, shield, charge (4 s each, 0.6 s blends). A 3D person (x anatomical right, y down, z toward the camera) with real 3D hands.
  // Round 2 kinds: ?fake=offer: the right arm straight out, palm up, sweeping from forward to the side and back, rising and dipping, the hand
  // closing to a fist for ~1 s every 6 s; the left arm hangs. stop: the right arm straight out, hand bent up ~90 at the wrist, palm to the
  // camera, fingers turning a little, a fast forward push (shoulder thrust, 0.3 body units in 0.1 s) every 3 s. summon3: the right arm cycles
  // tray -> offer -> stop (5 s each, 0.8 s smooth blends) while the left arm holds the kind one step behind (stop, tray, offer), so the two differ.
  // Round 3: ?fake=beam: the right arm straight out to the SIDE, hand bent up, palm out along the arm, sweeping a little, pushing along the arm
  // every 3 s. sword: a 12 s cycle: rest, a fist forms in front (thumb on top) and holds still (sword-on), 4 fast slashes, back to guard, the
  // hand opens (sword-off), rest. grabdragon: a 14 s cycle: the open right hand hunts over the stage in a figure 8, pinches (pinch 1) at 3 s,
  // drags in wide loops with a whip shake, flings up-right fast at 10 s and lets go; the person steps side to side. feed.fakeInfo = { mode,
  // grab 0/1, phase } for engine probes. Round 4: clap (8 s: 4 fast claps, then a slow join = a pull), pull (10 s: palms meet, pull apart
  // drawing the right hand into a fist, hold, it opens = release at 4.5 s; then apart and back together = pull-off), snap (every 2.5 s, at
  // 1.4 s), prayer (10 s: palms together 2.5..6.5 s: wings ~2.9 s, fold ~9.6 s), throw (3.5 s: wind-up behind the shoulder, throw at 1.75 s),
  // point (the right index sweeping around, 1 s at the camera every 6 s, the hand open 4.5..5.2 s).
  const SUMM = ['summon', 'summon2', 'poses', 'offer', 'stop', 'summon3', 'beam', 'sword', 'grabdragon', 'clap', 'pull', 'snap', 'prayer', 'throw', 'point'];
  const summon = (() => {
    const add = (a, b) => a.map((v, i) => v + b[i]), sb = (a, b) => a.map((v, i) => v - b[i]), mu = (a, s) => a.map(v => v * s), dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const ln = a => Math.hypot(a[0], a[1], a[2]), nr = a => mu(a, 1 / (ln(a) || 1)), cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const rot = (v, k, g) => { k = nr(k); const c = Math.cos(g), s = Math.sin(g), kv = cr(k, v), kd = dt(k, v); return v.map((x, i) => x * c + kv[i] * s + k[i] * kd * (1 - c)) };
    const SH = [[-.42, 0, 0], [.42, 0, 0]], UA = .55, FA = .5, OPEN = [0, 0, 0, 0, 0], FIST = [1, 1.1, 1.1, 1.1, 1.1], POINT = [.9, 0, 1.1, 1.1, 1.1], CUP = [.3, .45, .45, .45, .45];
    const ik2 = (S, W, pole) => { let d = sb(W, S), l = ln(d); const m = (UA + FA) * .995; if (l > m) { d = mu(d, m / l); l = m } const u = mu(d, 1 / l), x = (l * l + UA * UA - FA * FA) / (2 * l), h = Math.sqrt(Math.max(0, UA * UA - x * x)); const q = nr(sb(pole, mu(u, dt(pole, u)))); return [add(S, add(mu(u, x), mu(q, h))), add(S, d)] };
    // 21 hand points: wrist W, finger direction f, palm normal n (out of the palm), side 1 right / -1 left hand, size s, curls thumb..pinky, spread
    const hand3 = (W, f, n, side, s, curl, spread) => { f = nr(f); n = nr(sb(n, mu(f, dt(n, f)))); const t = side > 0 ? cr(f, n) : cr(n, f), P = [W], tn = add(mu(t, -1), n);
      P[1] = add(W, add(mu(t, .14 * s), mu(f, .1 * s))); { let d = nr(add(add(mu(t, .75 + .3 * spread), mu(f, .6)), mu(n, .25))), p = P[1]; for (let b = 0; b < 3; b++) { d = nr(rot(d, cr(d, nr(tn)), -curl[0] * .45)); d = nr(add(d, mu(tn, curl[0] * .35))); p = add(p, mu(d, [.16, .12, .1][b] * s)); P[2 + b] = p } }
      [[.5, .12, .26, .16, .13, .14], [.52, .03, .28, .17, .13, 0], [.5, -.06, .26, .16, .12, -.12], [.44, -.15, .2, .13, .11, -.25]].forEach(([fl, tl, l1, l2, l3, sa], i) => { const m = add(W, add(mu(f, fl * s), mu(t, tl * s))); P[5 + i * 4] = m; let d = nr(add(f, mu(t, sa * spread))), p = m;
        const ax = nr(cr(f, n)); [l1, l2, l3].forEach((L, b) => { d = rot(d, ax, curl[i + 1] * (b ? 1.35 : 1)); p = add(p, mu(d, L * s)); P[6 + i * 4 + b] = p }) }); return P };
    const rest = (a, t) => { const o = a ? 1 : -1, sw = .04 * Math.sin(t * .8 + a); return { W: [o * .5, 1.02, .05 + sw], pole: [o * .3, 0, -1], n: [-o, 0, 0], curl: [.3, .3, .3, .3, .3], spread: .3 } };
    const fwdArm = (a, up, out, depth, roll, curl, spread) => { const o = a ? 1 : -1, W = add(SH[a], [o * out, up, depth]), pole = [o * .2, .3, -1], [El, Wr] = ik2(SH[a], W, pole); return { W, pole, n: rot([0, -1, 0], nr(sb(Wr, El)), roll * o), curl, spread } };
    const live = (a, t, ph) => { const k = t + ph, c = .25 - .25 * Math.cos(k * 1.3); return fwdArm(a, .55 + .17 * Math.sin(k * .9), .1 + .08 * Math.sin(k * .4), .5 - .06 * Math.sin(k * .9), .55 * Math.sin(k * .6), [c, c, c * 1.1, c * 1.2, c * 1.3], .5 + .4 * Math.sin(k * .7)) };
    // Round 2: B offer / C stop arms (az 0 forward .. 1 out to the side, el degrees up); sh = shoulder offset (a push thrusts the shoulder forward)
    const armDir = (a, az, el) => { const o = a ? 1 : -1, A2 = az * Math.PI / 2, E = el * Math.PI / 180; return [o * Math.sin(A2) * Math.cos(E), -Math.sin(E), Math.cos(A2) * Math.cos(E)] };
    const pole2 = (a, az) => [(a ? 1 : -1) * .2 * (1 - az), 1, -.4 * az];
    const offerA = (a, t, ph) => { const k = t + ph, o = a ? 1 : -1, az = .5 - .48 * Math.cos(k * .55), el = 8 + 14 * Math.sin(k * .8), W = add(SH[a], mu(armDir(a, az, el), 1.04)), pole = pole2(a, az), [El, Wr] = ik2(SH[a], W, pole);
      const m = k % 6, c = m > 4 && m < 5.2 ? Math.min(1, 1.6 * Math.sin((m - 4) / 1.2 * Math.PI)) : 0;
      return { W, pole, n: rot([0, -1, 0], nr(sb(Wr, El)), .45 * Math.sin(k * .7) * o), curl: [c, c * 1.1, c * 1.1, c * 1.1, c * 1.1], spread: .5 + .4 * Math.sin(k * .9) } };
    const thrust = k => { const p = ((k % 3) + 3) % 3; return p < .1 ? .3 * (1 - Math.cos(p / .1 * Math.PI)) / 2 : p < .4 ? .3 : p < 1.2 ? .3 * (1 + Math.cos((p - .4) / .8 * Math.PI)) / 2 : 0 };
    const stopA = (a, t, ph) => { const k = t + ph, o = a ? 1 : -1, az = .2 + .15 * Math.sin(k * .5), el = 5 + 10 * Math.sin(k * .7), W = add(SH[a], mu(armDir(a, az, el), 1.04)), pole = pole2(a, az), [El, Wr] = ik2(SH[a], W, pole);
      const d = nr(sb(Wr, El)), up = nr(sb([0, -1, 0], mu(d, dt([0, -1, 0], d)))), T = (90 + 10 * Math.sin(k * 1.1)) * Math.PI / 180, rl = .3 * Math.sin(k * .6) * o; // the wrist bend, relative to the forearm
      return { W, pole, f: rot(add(mu(d, Math.cos(T)), mu(up, Math.sin(T))), d, rl), n: rot(add(mu(up, -Math.cos(T)), mu(d, Math.sin(T))), d, rl), curl: [.1, 0, 0, 0, .05], spread: .6, sh: [0, 0, thrust(k - 1.5)] } };
    const KS = ['tray', 'offer', 'stop'], kindArm = (kd, a, t, ph) => kd === 'tray' ? live(a, t, ph) : kd === 'offer' ? offerA(a, t, ph) : stopA(a, t, ph);
    const SEQ = ['rest', 'summon', 'arms_t', 'arms_up', 'cross', 'prayer', 'point_fwd', 'shield', 'charge'];
    const POSE = (nm, t) => { const both = f => [f(0), f(1)];
      if (nm === 'summon') return [rest(0, t), live(1, t, 0)];
      if (nm === 'arms_t') return both(a => { const o = a ? 1 : -1; return { W: add(SH[a], [o * 1.04, 0, 0]), pole: [0, 1, -.2], f: [o, 0, 0], n: [0, 1, 0], curl: OPEN } });
      if (nm === 'arms_up') return both(a => { const o = a ? 1 : -1; return { W: add(SH[a], [o * .15, -1.02, .05]), pole: [o, 0, 0], f: [0, -1, 0], n: [-o, 0, 0], curl: OPEN } });
      if (nm === 'cross') return [{ W: [.2, .35, .5], pole: [-1, .5, -.2], n: [0, 0, -1], curl: CUP }, { W: [-.2, .3, .55], pole: [1, .5, -.2], n: [0, 0, -1], curl: CUP }];
      if (nm === 'prayer') return [{ W: [-.045, .55, .5], pole: [-1, .6, -.3], f: [0, -1, .15], n: [1, 0, 0], curl: OPEN, spread: 0 }, { W: [.045, .55, .5], pole: [1, .6, -.3], f: [0, -1, .15], n: [-1, 0, 0], curl: OPEN, spread: 0 }];
      if (nm === 'point_fwd') return [rest(0, t), { W: add(SH[1], [.03, .05, 1.04]), pole: [1, 1, 0], f: [0, 0, 1], n: [-.7, .7, 0], curl: POINT }];
      if (nm === 'shield') return [rest(0, t), { el: [.12, .25, .4], W: [.12, -.25, .4], f: [0, -1, 0], n: [0, 0, 1], curl: OPEN }];
      if (nm === 'charge') return [{ W: [.15, .75, .35], pole: [-.3, 1, -.5], f: [0, 0, 1], n: [1, 0, 0], curl: CUP }, { W: [.27, .72, .35], pole: [1, .5, -.6], f: [0, 0, 1], n: [-1, 0, 0], curl: CUP }];
      return [rest(0, t), rest(1, t)] };
    // thumbN: the palm normal that puts the thumb on top of a fist (sword grip) for hand direction f: thumb t = up, perpendicular to f
    const thumbN = (a, f) => { const t = nr(sb([0, -1, 0], mu(f, dt([0, -1, 0], f)))); return a ? cr(t, f) : cr(f, t) };
    const solve = (a, sp) => { const so = sp.sh || [0, 0, 0], Sh = add(SH[a], so); let El, Wr; if (sp.el) { El = add(sp.el, so); Wr = add(sp.W, so) } else[El, Wr] = ik2(Sh, add(sp.W, so), sp.pole); const f = sp.f || nr(sb(Wr, El)); return { Sh, El, Wr, f, n: sp.n || thumbN(a, f), curl: sp.curl || OPEN, spread: sp.spread ?? .5, pinch: sp.pinch || 0, gesture: sp.gesture, snap: sp.snap || 0 } };
    const mix = (A, B, w) => ({ Sh: add(A.Sh, mu(sb(B.Sh, A.Sh), w)), El: add(A.El, mu(sb(B.El, A.El), w)), Wr: add(A.Wr, mu(sb(B.Wr, A.Wr), w)), f: nr(add(A.f, mu(sb(B.f, A.f), w))), n: nr(add(add(A.n, mu(sb(B.n, A.n), w)), [0, 0, 1e-3])), curl: A.curl.map((v, i) => v + (B.curl[i] - v) * w), spread: A.spread + (B.spread - A.spread) * w, pinch: A.pinch + (B.pinch - A.pinch) * w, gesture: w < .5 ? A.gesture : B.gesture, snap: w < .5 ? A.snap : B.snap });
    const ez = x => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x) };
    // ---- Round 4 fakes: clap, pull, snap, prayer, throw, point ----
    const lerp3 = (A, B, w) => add(A, mu(sb(B, A), w));
    const palmsIn = (a, W, curl = OPEN, f = [0, -.6, .8]) => ({ W, pole: [(a ? 1 : -1) * .4, .8, -.5], f: nr(f), n: [a ? -1 : 1, 0, 0], curl, spread: .1 });
    // clap: an 8 s cycle: 4 fast claps (0.12 s in, 0.1 s together, 0.5 s apart) then a slow join (1 s in, 0.5 s held, apart): 4 claps
    const clapSpec = t => { const p = t % 8; let g = 1; if (p < 4.8) { const r = p % 1.2; g = r < .12 ? 1 - ez(r / .12) : r < .22 ? 0 : r < .72 ? ez((r - .22) / .5) : 1 } else g = p < 5.8 ? 1 - ez(p - 4.8) : p < 6.3 ? 0 : ez((p - 6.3) / .8);
      return [0, 1].map(a => palmsIn(a, [(a ? 1 : -1) * (.06 + .6 * g), .5, .5])) };
    // pull: a 10 s cycle: hands meet palm to palm (1 s), pull apart (the right hand closes like drawing a bow), hold the string, the right hand
    // opens = release at 4.5 s, arms down; then 6..9 s: together, apart, back together (pull-off, no release), arms down
    const pullSpec = t => { const p = t % 10, tog = a => [(a ? 1 : -1) * .06, .45, .5], far = (a, s) => [(a ? 1 : -1) * (.06 + s), .45 + (a ? .03 : 0), .5];
      const arm = (a, W, curl) => palmsIn(a, W, curl);
      if (p < 1) return [rest(0, t), rest(1, t), 0];
      if (p < 1.5) return [0, 1].map(a => mix(solve(a, rest(a, t)), solve(a, arm(a, tog(a))), ez((p - 1) / .5))).concat(1);
      if (p < 2.2) return [arm(0, tog(0)), arm(1, tog(1)), 0];
      if (p < 3) { const e = ez((p - 2.2) / .8); return [arm(0, far(0, .7 * e)), arm(1, far(1, .7 * e), OPEN.map((v, i) => FIST[i] * ez((p - 2.2) / .4))), 0] }
      if (p < 4.5) { const v = .05 * Math.sin((p - 3) * 9); return [arm(0, far(0, .7 + v)), arm(1, far(1, .7 + v), FIST), 0] }
      if (p < 4.6) return [arm(0, far(0, .7)), arm(1, far(1, .7), FIST.map(v => v * (1 - ez((p - 4.5) / .1)))), 0];
      if (p < 5.5) return [0, 1].map(a => mix(solve(a, arm(a, far(a, .7))), solve(a, rest(a, t)), ez((p - 4.6) / .9))).concat(1);
      if (p < 6) return [rest(0, t), rest(1, t), 0];
      if (p < 6.5) return [0, 1].map(a => mix(solve(a, rest(a, t)), solve(a, arm(a, tog(a))), ez((p - 6) / .5))).concat(1);
      if (p < 7.2) return [arm(0, tog(0)), arm(1, tog(1)), 0];
      if (p < 8.6) { const e = p < 7.8 ? ez((p - 7.2) / .6) : p < 8.0 ? 1 : 1 - ez((p - 8) / .6); return [arm(0, far(0, .7 * e)), arm(1, far(1, .7 * e)), 0] }
      if (p < 9) return [arm(0, tog(0)), arm(1, tog(1)), 0];
      return [0, 1].map(a => mix(solve(a, arm(a, tog(a))), solve(a, rest(a, t)), ez((p - 9) / .8))).concat(1) };
    // snap: the right hand up in front of the shoulder, every 2.5 s: relaxed, thumb + middle pressed 0.6 s, SNAP (one frame), held 0.6 s, relaxed
    const snapSpec = t => { const p = t % 2.5, st = p < .8 ? 0 : p < 1.4 ? 1 : p < 2 ? 2 : 0; return { el: add(SH[1], [.12, .5, .25]), W: add(SH[1], [.08, .02, .38]), f: nr([-.15, -1, .3]), n: nr([-.6, 0, 1]), curl: [.3, .3, .3, .5, .5], spread: .3, snap: st, gesture: 'None' } };
    // snapHand: re-shape 21 points for the snap stages (1 = thumb tip pressed on the middle tip, 2 = middle in the palm, thumb out)
    const snapHand = (hp, W, f, n, side, s, stage) => { if (!stage) return hp;
      const P2 = stage === 1 ? hand3(W, f, n, side, s, [.45, .35, .55, 1.1, 1.1], .3) : hand3(W, f, n, side, s, [0, .45, 1.45, 1.1, 1.1], .8);
      if (stage === 1) { P2[4] = P2[12].slice(); P2[3] = add(mu(P2[2], .5), mu(P2[4], .5)) } return P2 };
    // prayer: a 10 s cycle: rest, palms together in front of the chest 2.5..6.5 s, hands apart and down, rest
    const prayerSpec = t => { const p = t % 10, PR = POSE('prayer', t); if (p < 2) return [rest(0, t), rest(1, t), 0]; if (p < 2.5) return [rest(0, t), rest(1, t), PR, ez((p - 2) / .5)];
      if (p < 6.5) return [PR[0], PR[1], 0]; if (p < 7.2) return [PR[0], PR[1], [rest(0, t), rest(1, t)], ez((p - 6.5) / .7)]; return [rest(0, t), rest(1, t), 0] };
    // throw: a 3.5 s cycle: rest, wind up (hand cupped, back behind the raised shoulder) 0.8..1.3 s, held, a fast throw forward (0.15 s) opening the hand, follow-through, rest
    const throwSpec = t => { const p = t % 3.5, WB = add(SH[1], [.12, -.3, -.35]), WF = add(SH[1], [-.05, .2, 1.0]), WT = add(SH[1], [-.15, .55, .8]), pole = [.5, .6, -.4];
      const A1 = (W, curl) => ({ W, pole, n: [0, 0, 1], curl, spread: .4 });
      if (p < .8) return [rest(1, t), rest(1, t), 0]; if (p < 1.3) return [rest(1, t), A1(WB, CUP), ez((p - .8) / .5)]; if (p < 1.6) return [A1(WB, CUP), A1(WB, CUP), 0];
      if (p < 1.75) { const e = ez((p - 1.6) / .15); return [A1(WB, CUP), A1(WF, CUP.map(v => v * (1 - ez((p - 1.6) / .1)))), e] }
      if (p < 2) return [A1(WF, OPEN), A1(WT, OPEN), ez((p - 1.75) / .25)]; return [A1(WT, OPEN), rest(1, t), ez((p - 2) / .8)] };
    // point: the right arm points around (index out), slowly sweeping; 1 s at the camera every 6 s; the hand opens 4.5..5.2 s
    const pointSpec = t => { const p = t % 6, az = p > 3.4 && p < 4.4 ? 0 : .35 + .55 * Math.sin(t * .7), el = p > 3.4 && p < 4.4 ? 0 : 10 + 25 * Math.sin(t * .9), d = armDir(1, az, el), W = add(SH[1], mu(d, 1.02));
      return { W, pole: pole2(1, az), f: d, n: rot([0, 1, 0], d, -.6), curl: p > 4.5 && p < 5.2 ? OPEN : POINT, spread: .2 } };
    // beam: arm straight out to the side (az ~1), hand bent up ~90 at the wrist, palm out along the arm; pushes = shoulder thrust along the arm
    const beamA = (a, t, ph) => { const k = t + ph, az = 1 + .12 * Math.sin(k * .5), el = 5 + 12 * Math.sin(k * .7), d0 = armDir(a, az, el), W = add(SH[a], mu(d0, 1.04)), pole = pole2(a, Math.min(1, az)), [El, Wr] = ik2(SH[a], W, pole);
      const d = nr(sb(Wr, El)), up = nr(sb([0, -1, 0], mu(d, dt([0, -1, 0], d)))), T = (90 + 10 * Math.sin(k * 1.1)) * Math.PI / 180, rl = .25 * Math.sin(k * .6) * (a ? 1 : -1);
      return { W, pole, f: rot(add(mu(d, Math.cos(T)), mu(up, Math.sin(T))), d, rl), n: rot(add(mu(up, -Math.cos(T)), mu(d, Math.sin(T))), d, rl), curl: [.1, 0, 0, 0, .05], spread: .6, sh: mu(d0, thrust(k - 1.5)) } };
    // sword: guard = fist in front of the chest, forearm forward, thumb on top (n from thumbN); slashes between high-out and low-across
    const grip = (a, W, curl) => ({ W, pole: [(a ? 1 : -1) * .3, .6, -1], curl: curl || FIST, spread: .2 });
    const swordSpec = (a, t) => { const o = a ? 1 : -1, p = t % 12, G0 = add(SH[a], [o * .05, .45, .55]), HI = add(SH[a], [o * .3, -.1, .5]), LO = add(SH[a], [-o * .5, .7, .45]);
      if (p < 1.5) return [rest(a, t), rest(a, t), 0];
      if (p < 2) return [rest(a, t), grip(a, G0), ez((p - 1.5) / .5)];
      if (p < 3.6) return [grip(a, G0), grip(a, G0), 0];
      if (p < 4) return [grip(a, G0), grip(a, HI), ez((p - 3.6) / .4)];
      if (p < 9) { const q = p - 4, i = Math.floor(q / 1.25), r = q - i * 1.25, A = i % 2 ? LO : HI, B = i % 2 ? HI : LO; return [grip(a, A), grip(a, B), ez(r / .22)] }
      if (p < 9.6) return [grip(a, HI), grip(a, G0), ez((p - 9) / .6)];
      if (p < 10) return [grip(a, G0), grip(a, G0), 0];
      if (p < 11.5) return [grip(a, G0), grip(a, G0, OPEN), ez((p - 10) / .2)];
      return [grip(a, G0, OPEN), rest(a, t), ez((p - 11.5) / .5)] };
    // grabdragon: the right hand hunts open, pinches, drags in loops (a whip shake 6..7 s), flings up-right at 10 s and lets go
    const PINCH = [.6, .75, .35, .4, .45];
    const grabSpec = t => { const p = t % 14, w = 1.1, o = 1; let c, pin = 0;
      if (p < 3.25) c = [.35 + .55 * Math.sin(w * p), .15 + .3 * Math.sin(2 * w * p), .45];
      if (p >= 3 && p < 10.3) pin = ez((p - 3) / .25);
      if (p >= 3.25 && p < 10) { const q = p - 3.25, b = [.35 + .55 * Math.sin(w * 3.25), .15 + .3 * Math.sin(2 * w * 3.25), .45], g = ez(q / .8), lp = [.2 + .45 * Math.cos(q * 1.4), .2 + .35 * Math.sin(q * 1.4), .45 + .1 * Math.sin(q * .7)];
        c = add(mu(b, 1 - g), mu(lp, g)); if (p > 6 && p < 7) c = add(c, [.15 * Math.sin((p - 6) * 4 * 2 * Math.PI), .08 * Math.sin((p - 6) * 8 * 2 * Math.PI), 0]) }
      const L10 = [.2 + .45 * Math.cos(6.75 * 1.4), .2 + .35 * Math.sin(6.75 * 1.4), .45 + .1 * Math.sin(6.75 * .7)];
      if (p >= 10 && p < 10.35) c = add(L10, mu([.55, -.6, .1], ez((p - 10) / .35)));
      if (p >= 10.35) { const e = ez((p - 10.35) / 3.2); c = add(mu(add(L10, [.55, -.6, .1]), 1 - e), mu([.35 + .55 * Math.sin(0), .15, .45], e)) }
      const W = add(SH[1], c), [El, Wr] = ik2(SH[1], W, [o * .4, .8, -.6]), fd = nr(sb(Wr, El)), f = nr(add(fd, [0, -.6, 0]));
      return { spec: { W, pole: [o * .4, .8, -.6], f, n: [0, .2, 1], curl: PINCH.map(v => v * pin), spread: .4 * (1 - pin) + .2, pinch: pin > .7 ? 1 : 0, gesture: pin > .5 ? 'None' : 'Open_Palm' }, pin } };
    return t => { const A = feed.aspect, u = .3, cx = .5 + (q === 'grabdragon' ? .14 * Math.sin(t * .45) : .01 * Math.sin(t * .3)), sy = .36, th = .06 * Math.sin(t * .35), hr = .15 * Math.sin(t * .5), nod = .06 * Math.sin(t * .7);
      let arms; if (q === 'summon') arms = [solve(0, rest(0, t)), solve(1, live(1, t, 0))]; else if (q === 'summon2') arms = [solve(0, live(0, t, 2.1)), solve(1, live(1, t, 0))];
      else if (q === 'offer') arms = [solve(0, rest(0, t)), solve(1, offerA(1, t, 0))]; else if (q === 'beam') arms = [solve(0, rest(0, t)), solve(1, beamA(1, t, 0))];
      else if (q === 'sword') { const [A2, B2, w2] = swordSpec(1, t); arms = [solve(0, rest(0, t)), mix(solve(1, A2), solve(1, B2), w2)] }
      else if (q === 'clap') arms = clapSpec(t).map((sp, a) => solve(a, sp));
      else if (q === 'snap') arms = [solve(0, rest(0, t)), solve(1, snapSpec(t))]; else if (q === 'point') arms = [solve(0, rest(0, t)), solve(1, pointSpec(t))];
      else if (q === 'throw') { const [A2, B2, w2] = throwSpec(t); arms = [solve(0, rest(0, t)), mix(solve(1, A2), solve(1, B2), w2)] }
      else if (q === 'pull') { const r = pullSpec(t); arms = r[2] ? [r[0], r[1]] : [solve(0, r[0]), solve(1, r[1])] }
      else if (q === 'prayer') { const r = prayerSpec(t); arms = r.length > 3 ? [0, 1].map(a => mix(solve(a, r[a]), solve(a, r[2][a]), r[3])) : [solve(0, r[0]), solve(1, r[1])] }
      else if (q === 'grabdragon') { const g2 = grabSpec(t); arms = [solve(0, rest(0, t)), solve(1, g2.spec)]; feed.fakeInfo = { mode: q, grab: g2.spec.pinch, phase: +(t % 14).toFixed(2) } } else if (q === 'stop') arms = [solve(0, rest(0, t)), solve(1, stopA(1, t, 0))];
      else if (q === 'summon3') { const p = t / 5, i = Math.floor(p) % 3, w = Math.min(1, (p % 1) * 5 / .8), e = w * w * (3 - 2 * w), j = (i + 2) % 3; // right: KS[i]; left: one step behind
        arms = [[0, 2.1, (i + 2) % 3, (j + 2) % 3], [1, 0, i, j]].map(([a, ph, ci, pi]) => t < 5 ? solve(a, kindArm(KS[ci], a, t, ph)) : mix(solve(a, kindArm(KS[pi], a, t, ph)), solve(a, kindArm(KS[ci], a, t, ph)), e)) }
      else { const p = t / 4, i = Math.floor(p) % SEQ.length, w = Math.min(1, (p % 1) / .15), e = w * w * (3 - 2 * w), cur = POSE(SEQ[i], t), prv = POSE(SEQ[(i + SEQ.length - 1) % SEQ.length], t); arms = [0, 1].map(a => mix(solve(a, prv[a]), solve(a, cur[a]), e)) }
      const J = [], face = (j, x, y, z) => { let a2 = x, b = y + .5, e = z; [b, e] = [b * Math.cos(nod) - e * Math.sin(nod), b * Math.sin(nod) + e * Math.cos(nod)]; [a2, e] = [a2 * Math.cos(hr) + e * Math.sin(hr), -a2 * Math.sin(hr) + e * Math.cos(hr)]; J[j] = [a2, b - .5, e] };
      face(0, 0, -.47, .22); [[1, -.03], [2, -.06], [3, -.09], [4, .03], [5, .06], [6, .09]].forEach(([j, d]) => face(j, d, -.53, .17)); face(7, -.19, -.5, 0); face(8, .19, -.5, 0); face(9, -.05, -.39, .18); face(10, .05, -.39, .18);
      const HP = [];
      for (const a of [0, 1]) { const o = a ? 1 : -1, r = arms[a], hp = snapHand(hand3(r.Wr, r.f, r.n, o, .36, r.curl, r.spread), r.Wr, r.f, r.n, o, .36, r.snap); HP[a] = hp; J[11 + a] = r.Sh; J[13 + a] = r.El; J[15 + a] = r.Wr; J[17 + a] = hp[17]; J[19 + a] = hp[5]; J[21 + a] = hp[2] }
      J[23] = [-.26, 1, 0]; J[24] = [.26, 1, 0]; for (const a of [0, 1]) { const o = a ? 1 : -1; J[25 + a] = [.25 * o, 1.95, 0]; J[27 + a] = [.24 * o, 2.85, -.1]; J[29 + a] = [.23 * o, 2.93, -.18]; J[31 + a] = [.3 * o, 2.97, .08] }
      const c = Math.cos(th), s = Math.sin(th), R = p => [p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c], lm = new Float32Array(99), world = new Float32Array(99), vis = new Float32Array(33);
      J.forEach((p, j) => { const [x, y, z] = R(p); lm[j * 3] = cx + x * u / A; lm[j * 3 + 1] = sy + y * u; lm[j * 3 + 2] = -z * u; world[j * 3] = x * .45; world[j * 3 + 1] = (y - 1) * .45; world[j * 3 + 2] = -z * .45; vis[j] = j >= 25 ? .06 : .97; if (lm[j * 3 + 1] > 1.02) vis[j] = .1 });
      feed.body = { lm, vis, world, t }; feed.head = { yaw: hr + th, pitch: nod, roll: 0, mouth: 0, blinkL: 0, blinkR: 0, conf: .9, t }; feed.hands = [];
      for (const a of [0, 1]) { const hp = HP[a], w = R(hp[0]), h = new Float32Array(63), cu = arms[a].curl; hp.forEach((p, j) => { const [x, y, z] = R(p); h[j * 3] = cx + x * u / A; h[j * 3 + 1] = sy + y * u; h[j * 3 + 2] = -(z - w[2]) * u / A });
        const g = cu[1] > .8 && cu[2] > .8 ? 'Closed_Fist' : cu[1] < .2 && cu[2] > .8 ? 'Pointing_Up' : cu[2] < .25 ? 'Open_Palm' : 'None';
        feed.hands.push({ lm: h, handed: a ? 'Right' : 'Left', gesture: arms[a].gesture || g, score: .9, pinch: arms[a].pinch || 0, arm: a ? 'R' : 'L', held: false }) } } })();
  const gen = () => { const t = performance.now() / 1000; feed.t = t; feed.body = null; feed.head = null;
    if (FASTM.includes(q)) return fast(t);
    if (SUMM.includes(q)) return summon(t);
    let a = 'open', b = 'open', w = 0; if (q === '1' || q === 'twocycle') { const p = t / 3.5, i = Math.floor(p) % seq.length; a = seq[i]; b = seq[(i + 1) % seq.length]; w = Math.min(1, (p % 1) * 3) } else a = b = G[q] ? q : 'open';
    const curl = G[a].map((v, f) => v + (G[b][f] - v) * w), name = NAME[w < .5 ? a : b];
    const hand = (cx, cy, mir, side) => ({ lm: build(cx, cy, .30 + .04 * Math.sin(t * .7), curl, .25 * Math.sin(t * .5) * mir, mir), handed: side, gesture: name, score: .9, pinch: (w < .5 ? a : b) === 'pinch' ? 1 : 0 });
    if (q === 'punch') { // a fist punching at the camera every 2.2 s: it grows to ~2x in 0.22 s and comes back in 0.5 s; the tracker loses it for ~0.13 s mid-punch
      const p = t % 2.2, u = p < .22 ? Math.sin(p / .22 * Math.PI / 2) : p < .72 ? Math.cos((p - .22) / .5 * Math.PI / 2) ** 2 : 0, s = .24 * (1 + 1.05 * u);
      feed.hands = p > .11 && p < .24 ? [] : [{ lm: build(.5 + .03 * Math.sin(t * .8), .6 - .06 * u, s, G.fist, 0, 1), handed: 'Right', gesture: 'Closed_Fist', score: .9, pinch: 0 }]; return }
    if (q === 'sweep') { // an open hand swiping fast left and right across the stage (through the ropes)
      const x = .5 + .38 * Math.sin(t * 2.4), y = .55 + .15 * Math.sin(t * .37); feed.hands = [{ lm: build(x, y, .26, G.open, 0, 1), handed: 'Right', gesture: 'Open_Palm', score: .9, pinch: 0 }]; return }
    if (q === 'grab2') { // TWO-HAND PINCH (grab+sword agent): 10 s cycle: both hands meet on a rope, pinch it (1.6 s), pull apart so it stretches between them (2.2-4.2 s), swing it up and down, let go at 8.2 s
      const p = t % 10, pin = p > 1.6 && p < 8.2, e = Math.min(1, Math.max(0, (p - 2.2) / 2)), sp = .04 + .2 * e * e * (3 - 2 * e), sw = p > 4.5 ? .07 * Math.sin((p - 4.5) * 3.2) : 0;
      const mk = (x, mir, side, dy) => ({ lm: build(x, .55 + dy, .24, pin ? G.pinch : G.open, 0, mir), handed: side, gesture: pin ? 'None' : 'Open_Palm', score: .9, pinch: pin ? 1 : 0 });
      feed.hands = [mk(.5 + sp, 1, 'Right', sw), mk(.5 - sp, -1, 'Left', -sw)]; return }
    if (q === 'grab') { // 12 s cycle: open hand wanders (2 s), pinches and drags slowly in a wide loop (7 s), flicks right fast and lets go
      const p = t % 12, pin = p > 2 && p < 9.4, a = p * .55, flick = p > 9 && p < 9.4 ? (p - 9) / .4 : 0, x = .5 + .3 * Math.cos(a) + .25 * flick, y = .5 + .2 * Math.sin(a * 1.3);
      feed.hands = [{ lm: build(x, y, .27, pin ? G.pinch : G.open, 0, 1), handed: 'Right', gesture: pin ? 'None' : 'Open_Palm', score: .9, pinch: pin ? 1 : 0 }]; return }
    if (q === 'turn' || q === 'side') { // ?fake=turn: a person turning a full circle every 14 s, head turning, nodding, tilting, mouth talking. side: standing side-on, swaying a little. Pose world points + HandFeed.head (contract v2).
      const A = feed.aspect, u = .2, sy = .3, cx = .5, X = d => d * u / A, th = q === 'turn' ? t * Math.PI * 2 / 14 : 1.4 + .25 * Math.sin(t * .5), c = Math.cos(th), s = Math.sin(th);
      const hr = .45 * Math.sin(t * .9), nod = .3 * Math.sin(t * 1.3), rl = .18 * Math.sin(t * .7), sw1 = Math.sin(t * 1.6);
      const J = []; const face = (j, x, y, z) => { let a = x, b = y + .5, e = z; [a, b] = [a * Math.cos(rl) - b * Math.sin(rl), a * Math.sin(rl) + b * Math.cos(rl)]; [b, e] = [b * Math.cos(nod) - e * Math.sin(nod), b * Math.sin(nod) + e * Math.cos(nod)]; [a, e] = [a * Math.cos(hr) + e * Math.sin(hr), -a * Math.sin(hr) + e * Math.cos(hr)]; J[j] = [a, b - .5, e] };
      face(0, 0, -.47, .22); [[1, -.03], [2, -.06], [3, -.09], [4, .03], [5, .06], [6, .09]].forEach(([j, d]) => face(j, d, -.53, .17)); face(7, -.19, -.5, 0); face(8, .19, -.5, 0); face(9, -.05, -.39, .18); face(10, .05, -.39, .18);
      J[11] = [-.42, 0, 0]; J[12] = [.42, 0, 0]; J[13] = [-.55, .45, .1 + .2 * sw1]; J[14] = [.55, .45, .1 - .2 * sw1]; J[15] = [-.52, .85, .3 + .35 * sw1]; J[16] = [.52, .85, .3 - .35 * sw1];
      for (const sd of [0, 1]) { const w = J[15 + sd], o = sd ? 1 : -1; J[17 + sd] = [w[0] + .03 * o, w[1] + .12, w[2]]; J[19 + sd] = [w[0], w[1] + .14, w[2]]; J[21 + sd] = [w[0] - .03 * o, w[1] + .1, w[2] + .03] }
      J[23] = [-.26, 1, 0]; J[24] = [.26, 1, 0]; for (const sd of [0, 1]) { const o = sd ? 1 : -1, k = .25 * Math.sin(t * 1.6 + sd * Math.PI); J[25 + sd] = [.25 * o, 1.95, k * .3]; J[27 + sd] = [.24 * o, 2.85, k * .3 - .1]; J[29 + sd] = [.23 * o, 2.93, k * .3 - .18]; J[31 + sd] = [.3 * o, 2.97, k * .3 + .08] }
      const lm = new Float32Array(99), vis = new Float32Array(33), world = new Float32Array(99);
      J.forEach(([x, y, z], j) => { const wx = x * c + z * s, wz = -x * s + z * c; lm[j * 3] = cx + X(wx); lm[j * 3 + 1] = sy + y * u; lm[j * 3 + 2] = -wz * u; world[j * 3] = wx * .45; world[j * 3 + 1] = (y - 1) * .45; world[j * 3 + 2] = -wz * .45;
        const lat = j >= 11 ? (j % 2 ? -1 : 1) : 0, f = j < 11 ? Math.cos(th + hr) : -lat * s; vis[j] = j < 11 ? (f > 0 ? .97 : .35) : Math.max(.6, Math.min(.99, .8 + .4 * f)) });
      feed.head = Math.cos(th + hr) > .25 ? { yaw: Math.atan2(Math.sin(th + hr), Math.cos(th + hr)), pitch: nod, roll: rl, mouth: Math.max(0, Math.sin(t * 3)) * .8, blinkL: 0, blinkR: 0, conf: .9, t } : null;
      feed.body = { lm, vis, world, t }; feed.hands = [];
      if (c > .35) for (const sd of [0, 1]) { const x = lm[(15 + sd) * 3], y = lm[(15 + sd) * 3 + 1]; feed.hands.push({ lm: build(x, y + .02, .33 * u, G.open, .2 * (sd ? 1 : -1), sd ? 1 : -1), handed: sd ? 'Right' : 'Left', gesture: 'Open_Palm', score: .9, pinch: 0, arm: sd ? 'R' : 'L' }) }
      return }
    if (q.startsWith('body') || q === 'faceWave' || q === 'reach') { // faceWave: the right hand waves right in front of the face (face mostly hidden). reach: the right arm reaches at the camera every 3 s. // ?fake=body: an upper body (legs barely visible), arms waving, hands at the wrists. bodyfull: the whole person. bodycycle: the right hand cycles gestures.
      const full = q === 'bodyfull', u = full ? .25 : .40, sy = full ? .25 : .42, hy = sy + u, A = feed.aspect, cx = .5 + .025 * Math.sin(t * .6), X = d => d * u / A, lm = new Float32Array(99), vis = new Float32Array(33), tl = .05 * Math.sin(t * .6);
      const P = (j, x, y, z = 0, v = .98) => { lm[j * 3] = x; lm[j * 3 + 1] = y; lm[j * 3 + 2] = z * u; vis[j] = v }, lg = full ? .95 : .06;
      const nx = cx + X(.03 * Math.sin(t * .8)), ny = sy - .47 * u; P(0, nx, ny, -.35);
      [[1, -.05], [2, -.08], [3, -.11], [4, .05], [5, .08], [6, .11]].forEach(([j, d]) => P(j, nx + X(d), ny - .06 * u, -.3)); P(7, nx - X(.19), ny - .03 * u, -.1); P(8, nx + X(.19), ny - .03 * u, -.1); P(9, nx - X(.06), ny + .1 * u, -.3); P(10, nx + X(.06), ny + .1 * u, -.3);
      P(11, cx - X(.42), sy + tl * u); P(12, cx + X(.42), sy - tl * u);
      const wr = [[cx - X(.78 + .12 * Math.sin(t * 1.1)), sy + .05 * u - .32 * u * Math.sin(t * 1.1)], [cx + X(.78 + .12 * Math.sin(t * .9 + 1)), sy + .05 * u - .32 * u * Math.sin(t * .9 + 2)]];
      const fw = q === 'faceWave', rc = q === 'reach', ru = rc ? Math.max(0, Math.sin(t * Math.PI * 2 / 3)) : 0; if (fw) wr[1] = [nx + X(.12 * Math.sin(t * 6)), ny + .08 * u]; if (rc) wr[1] = [cx + X(.42 - .28 * ru), sy + .55 * u - .45 * u * ru];
      wr.forEach(([x, y], s) => { const sx = lm[(11 + s) * 3], syy = lm[(11 + s) * 3 + 1], o = s ? 1 : -1, me = s === 1 && (fw || rc), wz = !me ? -.2 : fw ? -1.1 : -.3 - 1.5 * ru, ez = !me ? -.1 : fw ? -.6 : -.2 - .6 * ru; P(13 + s, me && fw ? sx + X(.12) : (sx + x) / 2 + X(.18 * o), me && fw ? syy + .7 * u : (syy + y) / 2 + .32 * u * (me ? 1 - ru * .8 : 1), ez); P(15 + s, x, y, wz); P(17 + s, x + X(.05 * o), y - .12 * u, wz); P(19 + s, x, y - .14 * u, wz); P(21 + s, x - X(.05 * o), y - .1 * u, wz) });
      P(23, cx - X(.26), hy, 0, .9); P(24, cx + X(.26), hy, 0, .9);
      for (const s of [0, 1]) { const o = s ? 1 : -1, sw = .06 * Math.sin(t * .7 + s * 3); P(25 + s, cx + X(.25 * o + sw), hy + .95 * u, 0, lg); P(27 + s, cx + X(.24 * o + sw), hy + 1.85 * u, 0, lg); P(29 + s, cx + X(.23 * o + sw), hy + 1.93 * u, .05, lg); P(31 + s, cx + X(.30 * o + sw), hy + 1.97 * u, -.12, lg) }
      let g = 'open', gb = 'open', w = 0; if (q === 'bodycycle') { const p = t / 3.5, i = Math.floor(p) % seq.length; g = seq[i]; gb = seq[(i + 1) % seq.length]; w = Math.min(1, (p % 1) * 3) } const cr = G[g].map((v, f) => v + (G[gb][f] - v) * w), gn = w < .5 ? g : gb;
      feed.hands = [{ lm: build(wr[0][0], wr[0][1], .33 * u, G.open, .3 + .1 * Math.sin(t), -1), handed: 'Left', gesture: 'Open_Palm', score: .9, pinch: 0 }, { lm: build(wr[1][0], wr[1][1], .33 * u * (q === 'faceWave' ? 1.35 : 1 + .8 * (q === 'reach' ? Math.max(0, Math.sin(t * Math.PI * 2 / 3)) : 0)), cr, .3 + .1 * Math.sin(t * 1.2), 1), handed: 'Right', gesture: NAME[gn], score: .9, pinch: gn === 'pinch' ? 1 : 0 }];
      const world = new Float32Array(99), hx = (lm[69] + lm[72]) / 2, hyy = (lm[70] + lm[73]) / 2; for (let j = 0; j < 33; j++) { world[j * 3] = (lm[j * 3] - hx) * A / u * .45; world[j * 3 + 1] = (lm[j * 3 + 1] - hyy) / u * .45; world[j * 3 + 2] = lm[j * 3 + 2] / u * .45 }
      feed.head = q === 'faceWave' ? null : { yaw: .35 * Math.sin(t * .8), pitch: .2 * Math.sin(t * 1.1), roll: .12 * Math.sin(t * .6), mouth: 0, blinkL: 0, blinkR: 0, conf: .9, t }; feed.body = { lm, vis, world, t }; return }
    if (q === 'touch') { feed.hands = [hand(.39, .62, -1, 'Left'), hand(.61, .62, 1, 'Right')]; return } // thumbs meeting in the middle
    const two = q === 'two' || q === 'twocycle'; feed.hands = [hand(two ? .68 + .06 * Math.sin(t * .4) : .5 + .18 * Math.sin(t * .4), .62 + .08 * Math.sin(t * .6), 1, 'Right')]; if (two) feed.hands.push(hand(.3 + .04 * Math.sin(t * .5), .6, -1, 'Left')) };
  const tick = () => { requestAnimationFrame(tick); gen(); if (!jank) return; const now = feed.t; ring.push({ t: feed.t, hands: feed.hands, body: feed.body, head: feed.head }); while (ring.length > 60) ring.shift();
    if (now < nextT) return; let f = ring[0]; for (const r of ring) if (r.t <= now - lat) f = r; out.t = f.t; out.body = f.body; out.head = f.head; out.hands = Math.random() < .06 ? [] : f.hands; out.aspect = feed.aspect;
    lat = .04 + Math.random() * .03; const r = Math.random(); nextT = now + (r < .08 ? .15 + Math.random() * .11 : r < .16 ? .008 : .03 + Math.random() * .09) };
  tick();
})();
