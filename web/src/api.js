// web/src/api.js — one fetch wrapper for every page (N1/N3/N4/N5). Friendly errors, timeouts, consent header.
import { API_BASE } from './config';

export class ApiError extends Error {
  constructor(message, status = 0) { super(message); this.name = 'ApiError'; this.status = status; }
}

export async function request(path, { method = 'GET', json, form, consent = false, timeoutMs = 120000 } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const headers = {};
  if (consent) headers['X-MindCare-Consent'] = '1';          // keep uploads only if the user agreed (server MINDCARE_RETENTION=consent)
  let body;
  if (json !== undefined) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(json); }
  if (form) body = form;
  try {
    const res = await fetch(`${API_BASE}${path}`, { method, headers, body, signal: ctrl.signal });
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON error page */ }
    if (!res.ok || !data || data.status === 'error') throw new ApiError((data && (data.error || data.detail)) || `Server error (${res.status}).`, res.status);
    return data;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if (e && e.name === 'AbortError') throw new ApiError('The server took too long to answer. Try a shorter recording.');
    throw new ApiError(`Cannot reach the MindCare server at ${API_BASE}. Is it running, and is this phone on the same network?`);
  } finally { clearTimeout(timer); }
}

export const health = () => request('/health', { timeoutMs: 8000 });
export const analyzeText = (text, opts) => request('/predict', { method: 'POST', json: { text }, ...opts }).then((d) => d.result);
export const chat = (message, sessionId, opts) => request('/chat', { method: 'POST', json: { message, session_id: sessionId }, ...opts });

function fileForm(field, blob, filename, extra = {}) {
  const f = new FormData();
  f.append(field, blob, filename);
  Object.entries(extra).forEach(([k, v]) => f.append(k, v));
  return f;
}
export const analyzeAudio = (blob, filename = 'recording.webm', opts) =>
  request('/audio/analyze', { method: 'POST', form: fileForm('audio', blob, filename), timeoutMs: 300000, ...opts }).then((d) => d.result);
export const analyzeImage = (blob, filename = 'photo.jpg', opts) =>
  request('/image/predict', { method: 'POST', form: fileForm('image', blob, filename), ...opts }).then((d) => d.result);
export const sendFrame = (blob, sessionId, opts) =>
  request('/video/frame', { method: 'POST', form: fileForm('frame', blob, 'frame.jpg', { session_id: sessionId }), ...opts }).then((d) => d.result);
export const deleteAsset = (assetId) => request(`/uploads/${assetId}`, { method: 'DELETE' });

/** ONE call for any mix of text / voice / photo -> fused result (+ safety override). Backend: POST /api/v1/analyze. */
export const analyzeAll = ({ text, audioBlob, audioName, imageBlob, consent } = {}) => {
  const f = new FormData();
  if (text) f.append('text', text);
  if (audioBlob) f.append('audio', audioBlob, audioName || 'recording.webm');
  if (imageBlob) f.append('image', imageBlob, 'photo.jpg');
  return request('/v1/analyze', { method: 'POST', form: f, consent: !!consent, timeoutMs: 300000 }).then((d) => d.result);
};
