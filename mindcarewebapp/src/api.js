export const API_BASE =
  (typeof process !== 'undefined' && process.env && process.env.REACT_APP_API_BASE) ||
  'http://127.0.0.1:5000/api';

export async function apiRequest(path, body, { method } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: method || (body === undefined ? 'GET' : 'POST'),
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error(`Cannot reach the MindCare server at ${API_BASE}. Is the Flask backend running?`);
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    // Error responses should still provide a useful status when the server does not return JSON.
  }
  if (!response.ok || !data || data.status === 'error') {
    throw new Error((data && (data.error || data.detail)) || `Server error (${response.status}).`);
  }
  return data;
}
