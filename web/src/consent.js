// web/src/consent.js — remembers consent, language and which uploaded assets the server kept (so "Delete my data" works).
const K = { consent: 'mindcare_consent', lang: 'mindcare_lang', assets: 'mindcare_assets' };
const read = (k, d) => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } };
const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode */ } };

export const getConsent = () => read(K.consent, { accepted: false, keepFiles: false });
export const setConsent = (c) => write(K.consent, { accepted: !!c.accepted, keepFiles: !!c.keepFiles, at: new Date().toISOString() });
export const getLang = () => read(K.lang, 'en');
export const setLang = (l) => write(K.lang, l);
export const getAssets = () => read(K.assets, []);
export const rememberAssets = (assets) => {
  const ids = (assets || []).filter((a) => a && a.retained).map((a) => a.asset_id);
  if (ids.length) write(K.assets, Array.from(new Set([...getAssets(), ...ids])));
};
export const clearAssets = () => write(K.assets, []);
