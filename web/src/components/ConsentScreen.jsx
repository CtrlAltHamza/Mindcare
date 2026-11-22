import { useState } from 'react';
import { LANGS, dirOf, t } from '../i18n';

// N2 — onboarding + consent + language toggle. Nothing is analysed before the user agrees.
export default function ConsentScreen({ lang = 'en', onLang, onAccept }) {
  const [keep, setKeep] = useState(false);
  return (
    <div className="glass-card" dir={dirOf(lang)} style={{ padding: 24, maxWidth: 560, margin: '0 auto' }} data-testid="consent">
      <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        {Object.entries(LANGS).map(([code, l]) => (
          <button key={code} type="button" onClick={() => onLang && onLang(code)} aria-pressed={code === lang}
            style={{ padding: '4px 12px', borderRadius: 99, border: '1px solid rgba(255,255,255,0.15)', background: code === lang ? 'rgba(45,212,191,0.2)' : 'transparent', color: '#F1F5F9' }}>
            {l.label}
          </button>
        ))}
      </div>
      <h1 style={{ fontSize: 26, color: '#F1F5F9', margin: '12px 0 4px' }}>{t(lang, 'app_title')}</h1>
      <p style={{ color: '#94A3B8', marginTop: 0 }}>{t(lang, 'tagline')}</p>
      <h2 style={{ fontSize: 18, color: '#F1F5F9' }}>{t(lang, 'consent_title')}</h2>
      <p style={{ color: '#CBD5E1', lineHeight: 1.7, fontSize: 15 }}>{t(lang, 'consent_body')}</p>
      <label style={{ display: 'flex', gap: 10, alignItems: 'flex-start', color: '#CBD5E1', fontSize: 14, margin: '14px 0' }}>
        <input type="checkbox" checked={keep} onChange={(e) => setKeep(e.target.checked)} style={{ marginTop: 4 }} />
        <span>{t(lang, 'consent_keep')}</span>
      </label>
      <button type="button" className="btn-primary" style={{ width: '100%', justifyContent: 'center' }} onClick={() => onAccept && onAccept({ accepted: true, keepFiles: keep })}>
        {t(lang, 'accept')}
      </button>
    </div>
  );
}
