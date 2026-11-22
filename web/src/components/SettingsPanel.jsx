import { useState } from 'react';
import { API_BASE, setApiBase } from '../config';
import { health } from '../api';

// N1/N2 — lets you point the phone app at your laptop (e.g. http://192.168.43.10:5000/api) and test the connection.
export default function SettingsPanel() {
  const [url, setUrl] = useState(API_BASE);
  const [status, setStatus] = useState(null);

  const saveAndTest = async () => {
    setApiBase(url);
    setStatus({ kind: 'busy', text: 'Testing…' });
    try {
      const h = await health();
      setStatus({ kind: 'ok', text: `Connected — server ${h.status}. Retention mode: ${h.retention || 'unknown'}. Reload the app to apply.` });
    } catch (e) {
      setStatus({ kind: 'err', text: e.message });
    }
  };
  const color = status ? { ok: '#34D399', err: '#F87171', busy: '#94A3B8' }[status.kind] : '#94A3B8';
  return (
    <div className="glass-card" style={{ padding: 20, maxWidth: 520 }}>
      <div style={{ fontWeight: 700, color: '#F1F5F9', marginBottom: 8 }}>Server address</div>
      <input value={url} onChange={(e) => setUrl(e.target.value)} inputMode="url" autoCapitalize="off" autoCorrect="off"
        style={{ width: '100%', padding: 12, borderRadius: 10, border: '1px solid rgba(255,255,255,0.12)', background: 'rgba(255,255,255,0.03)', color: '#fff' }} />
      <button className="btn-primary" onClick={saveAndTest} style={{ marginTop: 12 }}>Save &amp; test connection</button>
      {status && <p style={{ color, fontSize: 13, marginTop: 10 }}>{status.text}</p>}
      <p style={{ color: '#64748B', fontSize: 12, marginTop: 10 }}>Use your laptop&apos;s IP on the same Wi-Fi/hotspot, e.g. http://192.168.43.10:5000/api</p>
    </div>
  );
}
