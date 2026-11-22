// web/src/media.js — microphone + camera helpers for the Android WebView and browsers (N4/N5). No JSX, no React.

const AUDIO_PREFS = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];

/** First recording format this device supports ('' = let the browser choose). The backend decodes webm/ogg/m4a with ffmpeg. */
export function pickAudioMime(MR = (typeof MediaRecorder !== 'undefined' ? MediaRecorder : undefined)) {
  if (!MR || typeof MR.isTypeSupported !== 'function') return '';
  return AUDIO_PREFS.find((m) => MR.isTypeSupported(m)) || '';
}

export function extensionFor(mime = '') {
  if (mime.includes('ogg')) return '.ogg';
  if (mime.includes('mp4')) return '.m4a';
  return '.webm';
}

/**
 * Start recording. Returns { stop(): Promise<{blob, mime, durationSec}>, cancel() }.
 * onLevel(0..1) is called ~30x/s for a live level meter so the user can SEE that the mic is working (a silent
 * recording is the most common reason for "the app doesn't understand me").
 */
export async function startRecording({ onLevel, maxSeconds = 60, noiseSuppression = true } = {}) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression, autoGainControl: true },
  });
  const mime = pickAudioMime();
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  const t0 = Date.now();
  let raf = 0; let ctx = null;
  if (onLevel && (window.AudioContext || window.webkitAudioContext)) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    const an = ctx.createAnalyser(); an.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(an);
    const buf = new Uint8Array(an.fftSize);
    const tick = () => {
      an.getByteTimeDomainData(buf);
      let s = 0; for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; s += v * v; }
      onLevel(Math.min(1, Math.sqrt(s / buf.length) * 4));
      raf = requestAnimationFrame(tick);
    };
    tick();
  }
  const cleanup = () => { cancelAnimationFrame(raf); if (ctx) ctx.close(); stream.getTracks().forEach((t) => t.stop()); };
  const timer = setTimeout(() => { if (rec.state !== 'inactive') rec.stop(); }, maxSeconds * 1000);
  rec.start(250);
  return {
    stop: () => new Promise((resolve) => {
      rec.onstop = () => {
        clearTimeout(timer); cleanup();
        resolve({ blob: new Blob(chunks, { type: rec.mimeType || mime || 'audio/webm' }), mime: rec.mimeType || mime, durationSec: (Date.now() - t0) / 1000 });
      };
      if (rec.state !== 'inactive') rec.stop(); else rec.onstop();
    }),
    cancel: () => { clearTimeout(timer); rec.onstop = null; if (rec.state !== 'inactive') rec.stop(); cleanup(); },
  };
}

/** Attach the camera to a <video>. Returns a function that stops it. Mirror the PREVIEW with CSS only — never the captured image
 *  (mirroring flips left/right, which would flip the head-pose sign the backend computes). */
export async function openCamera(videoEl, facingMode = 'user') {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  videoEl.srcObject = stream; videoEl.muted = true; videoEl.setAttribute('playsinline', '');
  await videoEl.play();
  return () => stream.getTracks().forEach((t) => t.stop());
}

/** JPEG snapshot of the current video frame, downscaled to maxSide (smaller upload, same face detection quality). */
export function captureFrame(videoEl, { maxSide = 960, quality = 0.92 } = {}) {
  const w = videoEl.videoWidth; const h = videoEl.videoHeight;
  if (!w || !h) return Promise.reject(new Error('Camera is not ready yet.'));
  const s = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement('canvas'); c.width = Math.round(w * s); c.height = Math.round(h * s);
  c.getContext('2d').drawImage(videoEl, 0, 0, c.width, c.height);
  return new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error('Could not capture the frame.'))), 'image/jpeg', quality));
}
