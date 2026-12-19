// MediaPipe inference worker for track.js (?worker=1, default on; ?worker=0 runs on the main thread as before).
// Runs PoseLandmarker + GestureRecognizer (VIDEO) and the IMAGE-mode crop recognizer off the main thread, so the WebGL
// renderer does not compete with inference. track.js keeps all smoothing / matching / robustness logic.
// Protocol (main -> worker): {type:'init', base, poseModel, poseConf, handTrk, pose, crop, delegate}
//   {type:'frame', ts, bm: ImageBitmap (transferred), runPose}  -> {type:'res', ts, pose, hand, poseMs, handMs}
//   {type:'crop', ts, boxes:[{sx,sy,sz}]}  (on the last frame's bitmap) -> {type:'crop', ts, r:[result|null], ms}
// The last frame's bitmap is kept for crop requests and closed when the next frame arrives.
let V, files, pose = null, rec = null, rec2 = null, last = null, cv = null, g = null, delegate = 'GPU';
const PX = 256;
const plain = r => r && { landmarks: r.landmarks, worldLandmarks: r.worldLandmarks, handedness: r.handedness, gestures: r.gestures };
async function make(Cls, opts, d) {
  try { return await Cls.createFromOptions(files, Object.assign({}, opts, { baseOptions: Object.assign({}, opts.baseOptions, { delegate: d }) })) }
  catch (e) { if (d === 'CPU') throw e; delegate = 'CPU'; return Cls.createFromOptions(files, Object.assign({}, opts, { baseOptions: Object.assign({}, opts.baseOptions, { delegate: 'CPU' }) })) } }
onmessage = e => { handle(e.data).catch(err => postMessage({ type: "err", error: String(err && err.stack || err) })) };
async function handle(m) {
  if (m.type === 'init') { try {
    importScripts(m.base + 'vision_bundle.js'); V = self.Vision; files = await V.FilesetResolver.forVisionTasks(m.base + 'wasm');
    const hopt = (mode, n) => ({ baseOptions: { modelAssetPath: m.base + 'models/gesture_recognizer.task' }, runningMode: mode, numHands: n,
      minHandDetectionConfidence: mode === 'IMAGE' ? 0.4 : 0.5, minHandPresenceConfidence: m.handTrk, minTrackingConfidence: m.handTrk });
    delegate = m.delegate || 'GPU';
    rec = await make(V.GestureRecognizer, hopt('VIDEO', 2), delegate);
    if (m.pose) try { pose = await make(V.PoseLandmarker, { baseOptions: { modelAssetPath: m.base + m.poseModel }, runningMode: 'VIDEO', numPoses: 1,
      minPoseDetectionConfidence: m.poseConf, minPosePresenceConfidence: m.poseConf, minTrackingConfidence: m.poseConf, outputSegmentationMasks: false }, delegate) } catch (err) { console.warn('tracker-worker: no pose', err) }
    if (m.crop) try { rec2 = await make(V.GestureRecognizer, hopt('IMAGE', 1), delegate) } catch (err) { console.warn('tracker-worker: no crop', err) }
    postMessage({ type: 'ready', delegate, pose: !!pose, crop: !!rec2 });
  } catch (err) { postMessage({ type: 'fail', error: String(err && err.message || err) }) } return }
  if (m.type === 'frame') { if (last) last.close(); last = m.bm; let P = null, H = null, poseMs = 0, handMs = 0;
    try { if (pose && m.runPose) { const t0 = performance.now(); const r = pose.detectForVideo(m.bm, m.ts); P = { landmarks: r.landmarks, worldLandmarks: r.worldLandmarks }; poseMs = performance.now() - t0 } } catch (err) { console.error('tracker-worker pose', err) }
    try { const t0 = performance.now(); H = plain(rec.recognizeForVideo(m.bm, m.ts)); handMs = performance.now() - t0 } catch (err) { console.error('tracker-worker hand', err) }
    postMessage({ type: 'res', ts: m.ts, pose: P, hand: H, poseMs, handMs }); return }
  if (m.type === 'crop') { const out = []; const t0 = performance.now();
    if (rec2 && last) { if (!cv) { cv = new OffscreenCanvas(PX, PX); g = cv.getContext('2d') }
      for (const b of m.boxes) { g.fillStyle = '#000'; g.fillRect(0, 0, PX, PX); g.drawImage(last, b.sx, b.sy, b.sz, b.sz, 0, 0, PX, PX);
        try { out.push(plain(rec2.recognize(cv))) } catch (err) { console.error('tracker-worker crop', err); out.push(null) } } }
    postMessage({ type: "crop", ts: m.ts, r: out, ms: (performance.now() - t0) / Math.max(1, m.boxes.length) }) } }
