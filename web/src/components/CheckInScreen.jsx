import { useEffect, useRef, useState } from 'react';
import { analyzeAll } from '../api';
import { rememberAssets } from '../consent';
import { captureFrame, extensionFor, openCamera, startRecording } from '../media';
import { dirOf, t } from '../i18n';
import ResultCard from './ResultCard';

// N3/N4/N5 — one screen, three ways to check in. Every path ends in the same ResultCard.
export default function CheckInScreen({ lang = 'en', keepFiles = false, onDelete }) {
  const [tab, setTab] = useState('text');
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [level, setLevel] = useState(0);
  const [recording, setRecording] = useState(false);
  const recRef = useRef(null);
  const videoRef = useRef(null);
  const stopCam = useRef(null);

  const run = async (payload) => {
    setBusy(true); setError(''); setResult(null);
    try {
      const r = await analyzeAll({ ...payload, consent: keepFiles });
      rememberAssets(r.assets);
      setResult(r);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  useEffect(() => {
    if (tab !== 'camera') return undefined;
    let cancelled = false;
    (async () => {
      try {
        const stop = await openCamera(videoRef.current);
        if (cancelled) stop(); else stopCam.current = stop;
      } catch (e) { setError(t(lang, 'err_camera')); }
    })();
    return () => { cancelled = true; if (stopCam.current) { stopCam.current(); stopCam.current = null; } };
  }, [tab, lang]);

  const startRec = async () => {
    setError('');
    try { recRef.current = await startRecording({ onLevel: setLevel, maxSeconds: 60 }); setRecording(true); } catch (e) { setError(t(lang, 'err_mic')); }
  };
  const stopRec = async () => {
    const { blob, mime } = await recRef.current.stop();
    setRecording(false); setLevel(0);
    run({ audioBlob: blob, audioName: `recording${extensionFor(mime)}` });
  };
  const snap = async () => {
    try { run({ imageBlob: await captureFrame(videoRef.current) }); } catch (e) { setError(e.message); }
  };

  const tabs = ['text', 'voice', 'camera'];
  return (
    <div dir={dirOf(lang)} style={{ maxWidth: 560, margin: '0 auto' }} data-testid="checkin">
      <div role="tablist" style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
        {tabs.map((k) => (
          <button key={k} role="tab" aria-selected={tab === k} onClick={() => { setTab(k); setResult(null); setError(''); }}
            style={{ flex: 1, padding: '10px 0', borderRadius: 12, border: '1px solid rgba(255,255,255,0.12)', background: tab === k ? 'rgba(45,212,191,0.2)' : 'transparent', color: '#F1F5F9', fontWeight: 700 }}>
            {t(lang, `tab_${k}`)}
          </button>
        ))}
      </div>
      <div className="glass-card" style={{ padding: 18 }}>
        {tab === 'text' && (
          <>
            <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder={t(lang, 'placeholder')} rows={5}
              style={{ width: '100%', borderRadius: 12, padding: 12, background: 'rgba(255,255,255,0.03)', color: '#fff', border: '1px solid rgba(255,255,255,0.12)', fontSize: 16 }} />
            <button className="btn-primary" disabled={!text.trim() || busy} onClick={() => run({ text })} style={{ marginTop: 12, width: '100%', justifyContent: 'center' }}>
              {busy ? t(lang, 'analysing') : t(lang, 'analyze')}
            </button>
          </>
        )}
        {tab === 'voice' && (
          <div style={{ textAlign: 'center' }}>
            <p style={{ color: '#94A3B8', fontSize: 14 }}>{t(lang, 'voice_hint')}</p>
            <div aria-label="level" style={{ height: 10, borderRadius: 99, background: 'rgba(255,255,255,0.08)', overflow: 'hidden', margin: '12px 0' }}>
              <div style={{ height: '100%', width: `${Math.round(level * 100)}%`, background: '#2DD4BF', transition: 'width 80ms' }} />
            </div>
            {!recording
              ? <button className="btn-primary" disabled={busy} onClick={startRec}>{busy ? t(lang, 'analysing') : t(lang, 'record')}</button>
              : <button className="btn-primary" style={{ background: '#EF4444' }} onClick={stopRec}>{t(lang, 'stop')} — {t(lang, 'recording')}</button>}
          </div>
        )}
        {tab === 'camera' && (
          <div style={{ textAlign: 'center' }}>
            {/* mirror the PREVIEW only (CSS). The captured image is NOT mirrored: mirroring flips the head-pose sign. */}
            <video ref={videoRef} playsInline muted style={{ width: '100%', borderRadius: 12, transform: 'scaleX(-1)', background: '#000' }} />
            <button className="btn-primary" disabled={busy} onClick={snap} style={{ marginTop: 12 }}>{busy ? t(lang, 'analysing') : t(lang, 'capture')}</button>
          </div>
        )}
      </div>
      {error && <p role="alert" style={{ color: '#FCA5A5', marginTop: 12, fontSize: 14 }}>{error}</p>}
      <div style={{ marginTop: 16 }}><ResultCard result={result} lang={lang} onDelete={onDelete} /></div>
    </div>
  );
}
