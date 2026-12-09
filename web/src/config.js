// web/src/config.js — single place for the backend URL (N1).
// WHY: pages hard-coded http://127.0.0.1:5000, which on an Android phone means "the phone itself", not your laptop.
// Priority: value saved in the app's Settings (localStorage) > build-time env > local default.
const fromEnv =
  (typeof process !== 'undefined' &&
    process.env &&
    (process.env.VITE_API_BASE_URL ||
      process.env.REACT_APP_API_URL ||
      process.env.REACT_APP_API_BASE ||
      process.env.VITE_API_BASE)) ||
  '';
let fromStorage = '';
try { fromStorage = localStorage.getItem('mindcare_api_base') || ''; } catch (e) { /* private mode */ }

const rawBase = (fromStorage || fromEnv || 'http://127.0.0.1:5000/api').replace(/\/+$/, '');
export const API_BASE = rawBase.endsWith('/api') ? rawBase : `${rawBase}/api`;

// Call from a Settings screen:  setApiBase('http://192.168.43.10:5000/api')  then reload.
export function setApiBase(url) {
  try { localStorage.setItem('mindcare_api_base', String(url).replace(/\/+$/, '')); } catch (e) { /* ignore */ }
}
