// Centralized API base resolution so every component uses the same rules.
//
// Priority:
//   1. Explicit user override saved in localStorage (set from the UI endpoint config).
//   2. Build-time env (VITE_API_BASE_URL / VITE_API_BASE / REACT_APP_API_URL).
//   3. http://localhost:5000 fallback (the Flask ML backend).
//
// `fetchFlask` falls back to the same-origin Express server on network errors;
// callers can opt into that fallback for HTTP errors (401/403/404) when they
// share an Express route that does not require Flask's auth guard.

export const DEFAULT_FLASK_API_BASE = 'http://localhost:5000';

const STORAGE_KEY = 'mindcare_flask_api_base';

function normalizeBase(value: string): string {
  return value.trim().replace(/\/$/, '');
}

export function getFlaskApiBase(): string {
  if (typeof window !== 'undefined') {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved && saved.trim()) return normalizeBase(saved);
    } catch {
      // Ignore storage access errors (private mode, etc.)
    }
  }
  const envBase =
    ((import.meta as unknown as { env?: Record<string, string> }).env || {});
  const fromEnv =
    envBase.VITE_API_BASE_URL ||
    envBase.VITE_API_BASE ||
    envBase.REACT_APP_API_URL ||
    '';
  if (fromEnv && fromEnv.trim()) return normalizeBase(fromEnv);
  return DEFAULT_FLASK_API_BASE;
}

export function setFlaskApiBaseOverride(value: string): void {
  if (typeof window === 'undefined') return;
  try {
    const normalized = normalizeBase(value);
    if (normalized) window.localStorage.setItem(STORAGE_KEY, normalized);
    else window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage access errors (private mode, etc.)
  }
}

export function readLocalCache<T>(key: string, fallback: T): T {
  if (typeof window === 'undefined') return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function writeLocalCache<T>(key: string, value: T): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export async function fetchFlask(
  path: string,
  init: RequestInit = {},
  options: { fallbackOnNotFound?: boolean; fallbackOnNetworkError?: boolean } = {}
): Promise<Response> {
  const base = getFlaskApiBase();
  try {
    const response = await fetch(`${base}${path}`, init);
    if (
      options.fallbackOnNotFound &&
      (response.status === 401 || response.status === 403 || response.status === 404)
    ) {
      return fetch(path, init);
    }
    return response;
  } catch (error) {
    if (options.fallbackOnNetworkError === false) throw error;
    return fetch(path, init);
  }
}
