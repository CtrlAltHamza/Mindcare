import { useState } from 'react';
import { deleteAsset } from './api';
import CheckInScreen from './components/CheckInScreen';
import ConsentScreen from './components/ConsentScreen';
import SettingsPanel from './components/SettingsPanel';
import { clearAssets, getAssets, getConsent, getLang, setConsent, setLang } from './consent';
import { dirOf, t } from './i18n';

// Android entry point (N2): consent -> check-in -> result.  Mount it at a route (e.g. /mobile) or as the Capacitor root.
export default function AppShell() {
  const [lang, setLangState] = useState(getLang());
  const [consent, setConsentState] = useState(getConsent());
  const [showSettings, setShowSettings] = useState(false);
  const [notice, setNotice] = useState('');
  const changeLang = (l) => { setLang(l); setLangState(l); };

  const deleteMine = async (ids) => {
    const all = ids && ids.length ? ids : getAssets();
    await Promise.all(all.map((id) => deleteAsset(id).catch(() => null)));
    clearAssets();
    setNotice(t(lang, 'deleted'));
  };

  if (!consent.accepted) {
    return <ConsentScreen lang={lang} onLang={changeLang} onAccept={(c) => { setConsent(c); setConsentState(c); }} />;
  }
  return (
    <div dir={dirOf(lang)} style={{ padding: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <strong style={{ color: '#F1F5F9', fontSize: 18 }}>{t(lang, 'app_title')}</strong>
        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" onClick={() => changeLang(lang === 'en' ? 'ur' : 'en')} style={{ color: '#F1F5F9', background: 'transparent', border: '1px solid rgba(255,255,255,0.15)', borderRadius: 99, padding: '4px 12px' }}>
            {lang === 'en' ? 'اردو' : 'English'}
          </button>
          <button type="button" onClick={() => setShowSettings(!showSettings)} aria-label={t(lang, 'settings')} style={{ color: '#F1F5F9', background: 'transparent', border: 'none', fontSize: 20 }}>⚙</button>
        </div>
      </div>
      {showSettings && (
        <div style={{ marginBottom: 16 }}>
          <SettingsPanel />
          <button type="button" className="btn-secondary" style={{ marginTop: 10 }} onClick={() => deleteMine()}>{t(lang, 'delete_data')}</button>
        </div>
      )}
      {notice && <p style={{ color: '#34D399' }}>{notice}</p>}
      <CheckInScreen lang={lang} keepFiles={consent.keepFiles} onDelete={deleteMine} />
    </div>
  );
}
